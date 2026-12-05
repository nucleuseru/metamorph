import { makeAVSyncEngine, type AVSyncEngine } from "@metamorph/av-sync";
import { AudioCaptureClock, SyncedAudioPlayer } from "@metamorph/av-sync/web";
import { AudioCodec, FrameFlags, type AudioCodec as AudioCodecType } from "@metamorph/shared";

const CAPTURE_WORKLET_SOURCE = `
class MetamorphCaptureProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = options.processorOptions || {};
    this.targetSampleRate = opts.targetSampleRate || 22050;
    this.chunkSamples = opts.chunkSamples || Math.round(this.targetSampleRate * 0.04);
    this.useF32 = Boolean(opts.useF32);
    this.buffer = new Float32Array(this.chunkSamples);
    this.writeIndex = 0;
    this.capturedSamples = 0;
    this.resamplePos = 0;
    this.prevSample = 0;
    this.filtered = new Float32Array(128);

    // 2nd-order Butterworth low-pass anti-aliasing filter when downsampling
    this.useLpf = sampleRate > this.targetSampleRate * 1.01;
    this.z1 = 0;
    this.z2 = 0;
    if (this.useLpf) {
      const fc = Math.min(this.targetSampleRate * 0.45, sampleRate * 0.45);
      const w0 = (2 * Math.PI * fc) / sampleRate;
      const cosW0 = Math.cos(w0);
      const sinW0 = Math.sin(w0);
      const alpha = sinW0 / Math.SQRT2;
      const a0 = 1 + alpha;
      this.b0 = ((1 - cosW0) * 0.5) / a0;
      this.b1 = (1 - cosW0) / a0;
      this.b2 = ((1 - cosW0) * 0.5) / a0;
      this.a1 = (-2 * cosW0) / a0;
      this.a2 = (1 - alpha) / a0;
    }
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0] || input[0].length === 0) return true;
    const channel = input[0];
    const len = channel.length;
    const ratio = sampleRate / this.targetSampleRate;

    if (this.filtered.length < len) {
      this.filtered = new Float32Array(len);
    }

    if (this.useLpf) {
      let z1 = this.z1;
      let z2 = this.z2;
      const b0 = this.b0;
      const b1 = this.b1;
      const b2 = this.b2;
      const a1 = this.a1;
      const a2 = this.a2;
      for (let i = 0; i < len; i++) {
        const x = channel[i];
        const y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        this.filtered[i] = y;
      }
      this.z1 = z1;
      this.z2 = z2;
    } else {
      this.filtered.set(channel);
    }

    while (this.resamplePos < len - 1) {
      const idx = Math.floor(this.resamplePos);
      const frac = this.resamplePos - idx;
      const s0 = idx < 0 ? this.prevSample : this.filtered[idx];
      const s1 = this.filtered[idx + 1];
      const sample = s0 + (s1 - s0) * frac;

      this.buffer[this.writeIndex++] = sample;
      if (this.writeIndex >= this.chunkSamples) {
        let sumSq = 0;
        let pcmBuffer;
        if (this.useF32) {
          pcmBuffer = new ArrayBuffer(this.chunkSamples * 4);
          const view = new DataView(pcmBuffer);
          for (let i = 0; i < this.chunkSamples; i++) {
            const s = Math.max(-1, Math.min(1, this.buffer[i]));
            sumSq += s * s;
            view.setFloat32(i * 4, s, true);
          }
        } else {
          const pcm = new Int16Array(this.chunkSamples);
          for (let i = 0; i < this.chunkSamples; i++) {
            const s = Math.max(-1, Math.min(1, this.buffer[i]));
            sumSq += s * s;
            pcm[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
          }
          pcmBuffer = pcm.buffer;
        }
        const rms = Math.sqrt(sumSq / this.chunkSamples);
        const chunkStartSample = this.capturedSamples;
        this.capturedSamples += this.chunkSamples;
        this.port.postMessage({ pcmBuffer, rms, chunkStartSample }, [pcmBuffer]);
        this.writeIndex = 0;
      }
      this.resamplePos += ratio;
    }
    this.prevSample = this.filtered[len - 1];
    this.resamplePos -= len;
    return true;
  }
}
registerProcessor("metamorph-capture-processor", MetamorphCaptureProcessor);
`;

const MUTE_FLUSH_TAIL_CHUNKS = 5; // ~200ms at 40ms/chunk
const CHUNK_DURATION_S = 0.04;

export interface AudioPipelineCallbacks {
  syncEngine?: AVSyncEngine<Uint8Array>;
  onCapturedChunk: (pcmBytes: Uint8Array, ptsUs: bigint, rms: number, isSilence: boolean) => void;
  onInputLevel?: (rms: number) => void;
  onOutputLevel?: (rms: number) => void;
}

export class AudioPipeline {
  private captureCtx: AudioContext | null = null;
  private captureWorkletUrl: string | null = null;
  private captureNode: AudioWorkletNode | null = null;
  private captureSource: MediaStreamAudioSourceNode | null = null;
  private captureClock: AudioCaptureClock | null = null;
  private player: SyncedAudioPlayer | null = null;
  private micStream: MediaStream | null = null;
  private micMuted = false;
  private muteFlushRemaining = 0;
  private monitorMuted = true;
  private inputSampleRate = 22050;
  private outputSampleRate = 22050;
  private inputCodec: AudioCodecType = AudioCodec.PCM_F32LE;
  private blockTimeS = 0.4;
  private chunkSamples = 882;
  private readonly syncEngine: AVSyncEngine<Uint8Array>;
  private readonly callbacks: AudioPipelineCallbacks;

  constructor(callbacks: AudioPipelineCallbacks) {
    this.callbacks = callbacks;
    this.syncEngine = callbacks.syncEngine ?? makeAVSyncEngine<Uint8Array>();
  }

  async start(options: {
    inputSampleRate: number;
    outputSampleRate: number;
    inputCodec?: AudioCodecType;
    blockTimeS?: number;
    micDeviceId?: string;
    speakerDeviceId?: string;
    micMuted?: boolean;
    monitorMuted?: boolean;
  }): Promise<void> {
    this.inputSampleRate = options.inputSampleRate;
    this.outputSampleRate = options.outputSampleRate;
    this.inputCodec = options.inputCodec ?? AudioCodec.PCM_F32LE;
    this.blockTimeS =
      typeof options.blockTimeS === "number" &&
      Number.isFinite(options.blockTimeS) &&
      options.blockTimeS > 0.02
        ? options.blockTimeS
        : 0.4;
    this.chunkSamples = Math.round(this.inputSampleRate * CHUNK_DURATION_S);
    this.micMuted = options.micMuted ?? false;
    this.muteFlushRemaining = 0;
    this.monitorMuted = options.monitorMuted ?? true;

    this.player = new SyncedAudioPlayer({
      syncEngine: this.syncEngine as AVSyncEngine<unknown>,
      onOutputLevel: this.callbacks.onOutputLevel,
    });

    await Promise.all([
      this.startCapture(options.micDeviceId),
      this.player.start({
        outputSampleRate: this.outputSampleRate,
        blockTimeS: this.blockTimeS,
        speakerDeviceId: options.speakerDeviceId,
        monitorMuted: this.monitorMuted,
      }),
    ]);
  }

  private async startCapture(micDeviceId?: string): Promise<void> {
    const audioConstraint: MediaTrackConstraints | boolean = micDeviceId
      ? {
          deviceId: { exact: micDeviceId },
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        }
      : {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        };

    this.micStream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraint });
    this.captureCtx = new AudioContext();
    if (this.captureCtx.state === "suspended") {
      await this.captureCtx.resume();
    }

    const baseLatencyMs =
      typeof this.captureCtx.baseLatency === "number" &&
      Number.isFinite(this.captureCtx.baseLatency)
        ? this.captureCtx.baseLatency * 1_000
        : 0;
    this.captureClock = new AudioCaptureClock({
      targetSampleRate: this.inputSampleRate,
      chunkSamples: this.chunkSamples,
      baseLatencyMs,
    });

    const blob = new Blob([CAPTURE_WORKLET_SOURCE], { type: "application/javascript" });
    this.captureWorkletUrl = URL.createObjectURL(blob);
    await this.captureCtx.audioWorklet.addModule(this.captureWorkletUrl);

    this.captureSource = this.captureCtx.createMediaStreamSource(this.micStream);
    this.captureNode = new AudioWorkletNode(this.captureCtx, "metamorph-capture-processor", {
      processorOptions: {
        targetSampleRate: this.inputSampleRate,
        chunkSamples: this.chunkSamples,
        useF32: this.inputCodec === AudioCodec.PCM_F32LE,
      },
    });

    this.captureNode.port.addEventListener("message", (ev) => {
      const { pcmBuffer, rms, chunkStartSample } = ev.data as {
        pcmBuffer: ArrayBuffer;
        rms: number;
        chunkStartSample?: number;
      };
      const ptsUs =
        this.captureClock?.nextChunkPtsUs(chunkStartSample) ??
        BigInt(Math.max(0, Math.round(performance.now() * 1_000)));

      if (this.micMuted) {
        this.callbacks.onInputLevel?.(0);
        if (this.muteFlushRemaining > 0) {
          this.muteFlushRemaining--;
          const bytesPerSample = this.inputCodec === AudioCodec.PCM_F32LE ? 4 : 2;
          const silenceBytes = new Uint8Array(this.chunkSamples * bytesPerSample);
          this.callbacks.onCapturedChunk(silenceBytes, ptsUs, 0, true);
        }
        return;
      }

      const normalizedRms = Math.min(1, rms * 4);
      this.callbacks.onInputLevel?.(normalizedRms);
      this.callbacks.onCapturedChunk(new Uint8Array(pcmBuffer), ptsUs, normalizedRms, false);
    });
    this.captureNode.port.start();

    this.captureSource.connect(this.captureNode);
  }

  enqueueOutput(
    payload: Uint8Array,
    codec: AudioCodecType,
    ptsUs: bigint,
    flags: number = FrameFlags.NONE,
  ): void {
    this.player?.enqueue(payload, codec, ptsUs, flags);
  }

  setBlockTimeS(blockTimeS: number): void {
    if (!Number.isFinite(blockTimeS) || blockTimeS <= 0.02) return;
    this.blockTimeS = blockTimeS;
    this.player?.setBlockTimeS(blockTimeS);
  }

  getOutputMediaStream(): MediaStream | null {
    return this.player?.getOutputMediaStream() ?? null;
  }

  setMicMuted(muted: boolean): void {
    if (muted && !this.micMuted) {
      this.muteFlushRemaining = MUTE_FLUSH_TAIL_CHUNKS;
    } else if (!muted) {
      this.muteFlushRemaining = 0;
    }
    this.micMuted = muted;
  }

  setMonitorMuted(muted: boolean): void {
    this.monitorMuted = muted;
    this.player?.setMonitorMuted(muted);
  }

  async setMicDevice(micDeviceId?: string): Promise<void> {
    if (!this.captureCtx || !this.captureNode) return;
    const audioConstraint: MediaTrackConstraints | boolean = micDeviceId
      ? {
          deviceId: { exact: micDeviceId },
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        }
      : {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        };

    const nextStream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraint });
    if (this.captureSource) {
      this.captureSource.disconnect();
      this.captureSource = null;
    }
    if (this.micStream) {
      for (const t of this.micStream.getTracks()) t.stop();
    }
    this.micStream = nextStream;
    this.captureClock?.reset(false);
    if (typeof this.captureCtx.baseLatency === "number") {
      this.captureClock?.setBaseLatencyMs(this.captureCtx.baseLatency * 1_000);
    }
    this.captureSource = this.captureCtx.createMediaStreamSource(nextStream);
    this.captureSource.connect(this.captureNode);
  }

  async setSpeakerDevice(deviceId: string): Promise<void> {
    await this.player?.setSpeakerDevice(deviceId);
  }

  stop(): void {
    if (this.captureSource) {
      this.captureSource.disconnect();
      this.captureSource = null;
    }
    if (this.captureNode) {
      this.captureNode.disconnect();
      this.captureNode = null;
    }
    if (this.captureCtx) {
      void this.captureCtx.close().catch(() => {});
      this.captureCtx = null;
    }
    if (this.micStream) {
      for (const t of this.micStream.getTracks()) t.stop();
      this.micStream = null;
    }
    if (this.captureWorkletUrl) {
      URL.revokeObjectURL(this.captureWorkletUrl);
      this.captureWorkletUrl = null;
    }
    this.captureClock?.reset(true);
    this.captureClock = null;
    this.player?.stop();
    this.player = null;
  }
}
