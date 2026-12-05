import { AudioCodec, FrameFlags, type AudioCodec as AudioCodecType } from "@metamorph/shared";

import type { AVSyncEngine } from "../engine.ts";
import { SYNCED_PLAYBACK_WORKLET_SOURCE } from "./audio-worklet-source.ts";

/**
 * Stateful Catmull-Rom cubic streaming resampler that preserves phase and
 * boundary sample history across consecutive WebSocket audio blocks.
 */
export class StreamingResampler {
  readonly fromRate: number;
  readonly toRate: number;
  private readonly ratio: number;
  private h0 = 0;
  private h1 = 0;
  private h2 = 0;
  private pos = 0;
  private initialized = false;

  constructor(fromRate: number, toRate: number) {
    this.fromRate = fromRate;
    this.toRate = toRate;
    this.ratio = fromRate / toRate;
  }

  process(input: Float32Array): Float32Array {
    const n = input.length;
    if (n === 0) {
      return new Float32Array(0);
    }
    if (this.fromRate === this.toRate) {
      return new Float32Array(input);
    }

    if (!this.initialized) {
      const first = input[0] ?? 0;
      this.h0 = first;
      this.h1 = first;
      this.h2 = first;
      this.pos = 3.0;
      this.initialized = true;
    }

    const h0 = this.h0;
    const h1 = this.h1;
    const h2 = this.h2;
    const ratio = this.ratio;
    const limit = n + 1;

    const estOut = Math.max(0, Math.ceil((limit - this.pos) / ratio) + 1);
    const out = new Float32Array(estOut);
    let outIdx = 0;
    let pos = this.pos;

    const getSample = (index: number): number => {
      if (index <= 0) return h0;
      if (index === 1) return h1;
      if (index === 2) return h2;
      return input[index - 3] ?? 0;
    };

    while (pos < limit) {
      const idx = Math.floor(pos);
      const t = pos - idx;
      const y0 = getSample(idx - 1);
      const y1 = getSample(idx);
      const y2 = getSample(idx + 1);
      const y3 = getSample(idx + 2);

      const a0 = -0.5 * y0 + 1.5 * y1 - 1.5 * y2 + 0.5 * y3;
      const a1 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
      const a2 = -0.5 * y0 + 0.5 * y2;
      const a3 = y1;
      const sample = ((a0 * t + a1) * t + a2) * t + a3;

      if (outIdx < out.length) {
        out[outIdx++] = sample;
      }
      pos += ratio;
    }

    this.h0 = getSample(n);
    this.h1 = getSample(n + 1);
    this.h2 = getSample(n + 2);
    this.pos = pos - n;

    return outIdx === out.length ? out : out.slice(0, outIdx);
  }
}

export interface SyncedAudioPlayerOptions {
  readonly syncEngine: AVSyncEngine<unknown>;
  readonly onOutputLevel?: ((rms: number) => void) | undefined;
}

export interface SyncedAudioPlayerStartOptions {
  readonly outputSampleRate: number;
  readonly blockTimeS?: number | undefined;
  readonly speakerDeviceId?: string | undefined;
  readonly monitorMuted?: boolean | undefined;
}

interface WorkletTelemetryMessage {
  readonly type: "telemetry";
  readonly rms: number;
  readonly currentPtsMs: number | null;
  readonly bufferedMs: number;
  readonly priming: boolean;
  readonly underruns: number;
  readonly silenceTrims: number;
  readonly playbackRate: number;
}

interface AudioContextWithSinkId extends AudioContext {
  setSinkId(sinkId: string): Promise<void>;
}

/**
 * Browser WebAudio playback adapter wired to `AVSyncEngine`.
 *
 * Tracks exact AudioWorklet sample playout PTS, compensates `AudioContext.outputLatency`
 * and `baseLatency`, drives smooth worklet rate/resync directives, and routes the
 * recording tap through a matched `DelayNode` so `LiveOutputRecorder` stays aligned.
 */
export class SyncedAudioPlayer {
  private readonly syncEngine: AVSyncEngine<unknown>;
  private readonly onOutputLevel?: ((rms: number) => void) | undefined;

  private playbackCtx: AudioContext | null = null;
  private workletUrl: string | null = null;
  private playbackNode: AudioWorkletNode | null = null;
  private recordDelayNode: DelayNode | null = null;
  private recordDest: MediaStreamAudioDestinationNode | null = null;
  private outputResampler: StreamingResampler | null = null;
  private appliedRecordDelaySec = 0;

  private outputSampleRate = 22050;
  private blockTimeS = 0.4;
  private monitorMuted = true;

  constructor(options: SyncedAudioPlayerOptions) {
    this.syncEngine = options.syncEngine;
    this.onOutputLevel = options.onOutputLevel;
  }

  async start(options: SyncedAudioPlayerStartOptions): Promise<void> {
    this.stop();

    this.outputSampleRate = Math.max(8_000, options.outputSampleRate);
    this.blockTimeS =
      typeof options.blockTimeS === "number" &&
      Number.isFinite(options.blockTimeS) &&
      options.blockTimeS > 0.02
        ? options.blockTimeS
        : 0.4;
    this.monitorMuted = options.monitorMuted ?? true;

    const ctx = new AudioContext();
    this.playbackCtx = ctx;
    if (ctx.state === "suspended") {
      await ctx.resume();
    }

    if (options.speakerDeviceId) {
      await this.applySinkId(ctx, options.speakerDeviceId);
    }

    const blob = new Blob([SYNCED_PLAYBACK_WORKLET_SOURCE], {
      type: "application/javascript",
    });
    this.workletUrl = URL.createObjectURL(blob);
    await ctx.audioWorklet.addModule(this.workletUrl);

    const node = new AudioWorkletNode(ctx, "metamorph-synced-playback-processor", {
      numberOfInputs: 0,
      numberOfOutputs: 2,
      outputChannelCount: [1, 1],
      processorOptions: {
        blockTimeS: this.blockTimeS,
      },
    });
    this.playbackNode = node;

    this.outputResampler = new StreamingResampler(this.outputSampleRate, ctx.sampleRate);
    node.port.postMessage({ type: "mute", muted: this.monitorMuted }, []);
    node.port.addEventListener("message", (ev) => {
      const data = ev.data as WorkletTelemetryMessage | undefined;
      if (!data || data.type !== "telemetry") return;
      this.handleWorkletTelemetry(data);
    });
    node.port.start();

    // Output 0: user speaker monitor
    node.connect(ctx.destination, 0);

    // Output 1: recording tap delayed by hardware output latency only when video is active.
    // Avoids modulating the delay line on raw outputLatency jitter (which causes watery warble).
    const delayNode = ctx.createDelay(1.5);
    const outLatSec = this.readOutputLatencySeconds(ctx);
    this.syncEngine.setAudioOutputLatencyMs(outLatSec * 1_000);
    const initialTel = this.syncEngine.getTelemetry();
    const initialDelaySec = initialTel.videoState === "active" ? outLatSec : 0;
    delayNode.delayTime.value = initialDelaySec;
    this.appliedRecordDelaySec = initialDelaySec;

    const dest = ctx.createMediaStreamDestination();
    node.connect(delayNode, 1);
    delayNode.connect(dest);
    this.recordDelayNode = delayNode;
    this.recordDest = dest;
  }

  enqueue(
    payload: Uint8Array,
    codec: AudioCodecType,
    ptsUs: bigint,
    flags: number = FrameFlags.NONE,
  ): void {
    if (!this.playbackNode || !this.playbackCtx || payload.byteLength === 0) return;

    const nowMs = performance.now();
    let floatSamples: Float32Array;
    if (codec === AudioCodec.PCM_F32LE) {
      const view = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
      const count = Math.floor(payload.byteLength / 4);
      floatSamples = new Float32Array(count);
      for (let i = 0; i < count; i++) {
        floatSamples[i] = view.getFloat32(i * 4, true);
      }
    } else {
      const view = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
      const count = Math.floor(payload.byteLength / 2);
      floatSamples = new Float32Array(count);
      for (let i = 0; i < count; i++) {
        floatSamples[i] = view.getInt16(i * 2, true) / 32768;
      }
    }

    if (floatSamples.length === 0) return;

    const durationMs = (floatSamples.length / this.outputSampleRate) * 1_000;
    const ptsMs = Number(ptsUs) / 1_000;
    this.syncEngine.noteAudioArrival({
      ptsUs,
      durationMs,
      flags,
      arrivedAtMs: nowMs,
    });

    const targetRate = this.playbackCtx.sampleRate;
    if (
      !this.outputResampler ||
      this.outputResampler.fromRate !== this.outputSampleRate ||
      this.outputResampler.toRate !== targetRate
    ) {
      this.outputResampler = new StreamingResampler(this.outputSampleRate, targetRate);
    }

    const resampled = this.outputResampler.process(floatSamples);
    if (resampled.length === 0) return;

    const isSilence = (flags & FrameFlags.SILENCE) !== 0;
    this.playbackNode.port.postMessage(
      {
        type: "samples",
        samples: resampled,
        ptsMs,
        durationMs,
        isSilence,
      },
      [resampled.buffer],
    );
  }

  setMonitorMuted(muted: boolean): void {
    this.monitorMuted = muted;
    this.playbackNode?.port.postMessage({ type: "mute", muted }, []);
  }

  setBlockTimeS(blockTimeS: number): void {
    if (!Number.isFinite(blockTimeS) || blockTimeS <= 0.02) return;
    this.blockTimeS = blockTimeS;
    this.playbackNode?.port.postMessage({ type: "configure", blockTimeS }, []);
  }

  async setSpeakerDevice(deviceId: string): Promise<void> {
    if (!this.playbackCtx) return;
    await this.applySinkId(this.playbackCtx, deviceId, true);
    const outLatSec = this.readOutputLatencySeconds(this.playbackCtx);
    this.syncEngine.setAudioOutputLatencyMs(outLatSec * 1_000);
    const tel = this.syncEngine.getTelemetry();
    const targetDelaySec = tel.videoState === "active" ? tel.audioOutputLatencyMs / 1_000 : 0;
    this.updateRecordDelay(targetDelaySec, true);
  }

  clear(): void {
    this.playbackNode?.port.postMessage({ type: "clear" }, []);
    this.outputResampler = this.playbackCtx
      ? new StreamingResampler(this.outputSampleRate, this.playbackCtx.sampleRate)
      : null;
  }

  getOutputMediaStream(): MediaStream | null {
    return this.recordDest?.stream ?? null;
  }

  stop(): void {
    if (this.playbackNode) {
      this.playbackNode.disconnect();
      this.playbackNode = null;
    }
    if (this.recordDelayNode) {
      this.recordDelayNode.disconnect();
      this.recordDelayNode = null;
    }
    if (this.recordDest) {
      this.recordDest.disconnect();
      this.recordDest = null;
    }
    if (this.playbackCtx) {
      void this.playbackCtx.close().catch(() => {});
      this.playbackCtx = null;
    }
    if (this.workletUrl) {
      URL.revokeObjectURL(this.workletUrl);
      this.workletUrl = null;
    }
    this.outputResampler = null;
    this.appliedRecordDelaySec = 0;
  }

  private handleWorkletTelemetry(msg: WorkletTelemetryMessage): void {
    const nowMs = performance.now();
    if (this.playbackCtx) {
      const outLatSec = this.readOutputLatencySeconds(this.playbackCtx);
      this.syncEngine.setAudioOutputLatencyMs(outLatSec * 1_000);
    }

    this.syncEngine.updateAudioCursor({
      currentPtsMs: msg.currentPtsMs,
      bufferedMs: msg.bufferedMs,
      priming: msg.priming,
      underruns: msg.underruns,
      silenceTrims: msg.silenceTrims,
      playbackRate: msg.playbackRate,
      reportedAtMs: nowMs,
    });

    const { audioDirective, telemetry } = this.syncEngine.tick(nowMs);
    const targetRecordDelaySec =
      telemetry.videoState === "active" ? telemetry.audioOutputLatencyMs / 1_000 : 0;
    this.updateRecordDelay(targetRecordDelaySec, false);
    if (this.playbackNode) {
      this.playbackNode.port.postMessage(
        {
          type: "control",
          playbackRate: audioDirective.playbackRate,
          desiredWorkletPtsMs: audioDirective.desiredWorkletPtsMs,
        },
        [],
      );
      if (audioDirective.resyncTargetPtsMs !== null) {
        this.playbackNode.port.postMessage(
          { type: "resync", targetPtsMs: audioDirective.resyncTargetPtsMs },
          [],
        );
      } else if (audioDirective.silenceTrimMs > 0) {
        this.playbackNode.port.postMessage(
          { type: "silenceTrim", trimMs: audioDirective.silenceTrimMs },
          [],
        );
      }
    }

    if (typeof msg.rms === "number") {
      this.onOutputLevel?.(Math.min(1, msg.rms * 4));
    }
  }

  private updateRecordDelay(targetDelaySec: number, force: boolean): void {
    if (!this.recordDelayNode || !this.playbackCtx) return;
    const clamped = Math.max(0, Math.min(1.0, targetDelaySec));
    // Only ramp when the smoothed output latency shifts materially (>= 25ms) or on device switch;
    // updating DelayNode.delayTime on every 21ms telemetry tick introduces Doppler pitch warble.
    if (!force && Math.abs(clamped - this.appliedRecordDelaySec) < 0.025) {
      return;
    }
    this.appliedRecordDelaySec = clamped;
    this.recordDelayNode.delayTime.setTargetAtTime(clamped, this.playbackCtx.currentTime, 0.25);
  }

  private readOutputLatencySeconds(ctx: AudioContext): number {
    const rawOutput = (ctx as AudioContext & { outputLatency?: number }).outputLatency;
    const rawBase = (ctx as AudioContext & { baseLatency?: number }).baseLatency;
    const out = typeof rawOutput === "number" && Number.isFinite(rawOutput) ? rawOutput : 0;
    const base = typeof rawBase === "number" && Number.isFinite(rawBase) ? rawBase : 0;
    return Math.max(0, Math.min(1.0, out + base));
  }

  private async applySinkId(ctx: AudioContext, deviceId: string, rethrow = false): Promise<void> {
    if ("setSinkId" in ctx && typeof (ctx as AudioContextWithSinkId).setSinkId === "function") {
      try {
        await (ctx as AudioContextWithSinkId).setSinkId(deviceId);
      } catch (err) {
        if (rethrow) throw err;
      }
    }
  }
}
