import { AudioCodec, FrameFlags, type AudioCodec as AudioCodecType } from "@metamorph/shared";

import type { AVSyncEngine } from "../engine.ts";
import { SYNCED_PLAYBACK_WORKLET_SOURCE } from "./audio-worklet-source.ts";

interface BiquadState {
  readonly b0: number;
  readonly b1: number;
  readonly b2: number;
  readonly a1: number;
  readonly a2: number;
  z1: number;
  z2: number;
}

function designButter4Biquads(cutoffHz: number, sampleRate: number): ReadonlyArray<BiquadState> {
  const nyquist = 0.5 * sampleRate;
  const wn = Math.min(Math.max(cutoffHz / nyquist, 1e-4), 0.99);
  const w0 = Math.PI * wn;
  const cosW0 = Math.cos(w0);
  const sinW0 = Math.sin(w0);
  const qFactors = [
    1.0 / (2.0 * Math.cos(Math.PI / 8.0)),
    1.0 / (2.0 * Math.cos((3.0 * Math.PI) / 8.0)),
  ];

  return qFactors.map((q) => {
    const alpha = sinW0 / (2.0 * q);
    const a0 = 1.0 + alpha;
    const b0 = ((1.0 - cosW0) * 0.5) / a0;
    const b1 = (1.0 - cosW0) / a0;
    return {
      b0,
      b1,
      b2: b0,
      a1: (-2.0 * cosW0) / a0,
      a2: (1.0 - alpha) / a0,
      z1: 0,
      z2: 0,
    };
  });
}

function applyBiquadChain(samples: Float32Array, stages: ReadonlyArray<BiquadState>): Float32Array {
  let current = samples;
  for (const stage of stages) {
    const out = new Float32Array(current.length);
    let { z1, z2 } = stage;
    const { b0, b1, b2, a1, a2 } = stage;
    for (let i = 0; i < current.length; i++) {
      const x = current[i] ?? 0;
      const y = b0 * x + z1;
      z1 = b1 * x - a1 * y + z2;
      z2 = b2 * x - a2 * y;
      out[i] = y;
    }
    stage.z1 = z1;
    stage.z2 = z2;
    current = out;
  }
  return current;
}

/**
 * Stateful Catmull-Rom cubic streaming resampler with 4th-order Butterworth
 * anti-aliasing / anti-imaging low-pass filtering across consecutive chunks.
 */
export class StreamingResampler {
  readonly fromRate: number;
  readonly toRate: number;
  private readonly ratio: number;
  private readonly filterPre: boolean;
  private readonly lpfStages: ReadonlyArray<BiquadState>;
  private h0 = 0;
  private h1 = 0;
  private h2 = 0;
  private pos = 0;
  private initialized = false;

  constructor(fromRate: number, toRate: number) {
    this.fromRate = fromRate;
    this.toRate = toRate;
    this.ratio = fromRate / toRate;
    this.filterPre = fromRate > toRate;
    if (fromRate !== toRate) {
      const filterRate = this.filterPre ? fromRate : toRate;
      const cutoffHz = 0.45 * Math.min(fromRate, toRate);
      this.lpfStages = designButter4Biquads(cutoffHz, filterRate);
    } else {
      this.lpfStages = [];
    }
  }

  process(input: Float32Array): Float32Array {
    const n = input.length;
    if (n === 0) {
      return new Float32Array(0);
    }
    if (this.fromRate === this.toRate) {
      return new Float32Array(input);
    }

    const src = this.filterPre ? applyBiquadChain(input, this.lpfStages) : input;

    if (!this.initialized) {
      const first = src[0] ?? 0;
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
      return src[index - 3] ?? 0;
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

    const trimmed = outIdx === out.length ? out : out.slice(0, outIdx);
    const result =
      !this.filterPre && this.lpfStages.length > 0
        ? applyBiquadChain(trimmed, this.lpfStages)
        : trimmed;
    for (let i = 0; i < result.length; i++) {
      const s = result[i] ?? 0;
      if (s > 1) result[i] = 1;
      else if (s < -1) result[i] = -1;
    }
    return result;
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

    // Output 1: recording tap delayed by hardware output latency to align with canvas capture
    const delayNode = ctx.createDelay(1.5);
    const outLatSec = this.readOutputLatencySeconds(ctx);
    delayNode.delayTime.value = outLatSec;
    this.syncEngine.setAudioOutputLatencyMs(outLatSec * 1_000);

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
    if (this.recordDelayNode) {
      this.recordDelayNode.delayTime.setTargetAtTime(outLatSec, this.playbackCtx.currentTime, 0.05);
    }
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
  }

  private handleWorkletTelemetry(msg: WorkletTelemetryMessage): void {
    const nowMs = performance.now();
    if (this.playbackCtx) {
      const outLatSec = this.readOutputLatencySeconds(this.playbackCtx);
      this.syncEngine.setAudioOutputLatencyMs(outLatSec * 1_000);
      if (this.recordDelayNode) {
        this.recordDelayNode.delayTime.setTargetAtTime(
          outLatSec,
          this.playbackCtx.currentTime,
          0.05,
        );
      }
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

    const { audioDirective } = this.syncEngine.tick(nowMs);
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
