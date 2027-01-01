type MeterTimerHandle = ReturnType<typeof setTimeout>;

function computeRms(buf: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < buf.length; i++) {
    const s = buf[i] ?? 0;
    sum += s * s;
  }
  return Math.min(1, Math.sqrt(sum / Math.max(1, buf.length)) * 4);
}

interface AudioLevelMetersDeps {
  readonly createAudioContext: () => AudioContext | null;
  readonly setIntervalFn: (fn: () => void, ms: number) => MeterTimerHandle;
  readonly clearIntervalFn: (handle: MeterTimerHandle) => void;
  readonly isMicMuted: () => boolean;
  readonly onInputLevel?: (rms: number) => void;
  readonly onOutputLevel?: (rms: number) => void;
}

/** Samples WebAudio AnalyserNode RMS levels for local mic input and remote transformed output. */
export class AudioLevelMeters {
  private readonly deps: AudioLevelMetersDeps;
  private ctx: AudioContext | null = null;
  private inputSource: MediaStreamAudioSourceNode | null = null;
  private outputSource: MediaStreamAudioSourceNode | null = null;
  private inputAnalyser: AnalyserNode | null = null;
  private outputAnalyser: AnalyserNode | null = null;
  private timer: MeterTimerHandle | null = null;

  constructor(deps: AudioLevelMetersDeps) {
    this.deps = deps;
  }

  private ensureContext(): AudioContext | null {
    if (!this.ctx) {
      this.ctx = this.deps.createAudioContext();
    }
    if (this.ctx && this.ctx.state === "suspended") {
      void this.ctx.resume?.().catch(() => {});
    }
    return this.ctx;
  }

  private ensureLoop(): void {
    if (this.timer !== null) return;
    let inBuf: Float32Array<ArrayBuffer> | null = null;
    let outBuf: Float32Array<ArrayBuffer> | null = null;
    this.timer = this.deps.setIntervalFn(() => {
      if (this.inputAnalyser) {
        if (!inBuf || inBuf.length !== this.inputAnalyser.fftSize) {
          inBuf = new Float32Array(new ArrayBuffer(this.inputAnalyser.fftSize * 4));
        }
        this.inputAnalyser.getFloatTimeDomainData(inBuf);
        this.deps.onInputLevel?.(this.deps.isMicMuted() ? 0 : computeRms(inBuf));
      }
      if (this.outputAnalyser) {
        if (!outBuf || outBuf.length !== this.outputAnalyser.fftSize) {
          outBuf = new Float32Array(new ArrayBuffer(this.outputAnalyser.fftSize * 4));
        }
        this.outputAnalyser.getFloatTimeDomainData(outBuf);
        this.deps.onOutputLevel?.(computeRms(outBuf));
      }
    }, 50);
  }

  attachInput(stream: MediaStream): void {
    const ctx = this.ensureContext();
    if (!ctx) return;
    try {
      this.inputSource?.disconnect();
      const source = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 256;
      source.connect(analyser);
      this.inputSource = source;
      this.inputAnalyser = analyser;
      this.ensureLoop();
    } catch {
      // Non-fatal in headless/test environments
    }
  }

  attachOutput(stream: MediaStream): void {
    const ctx = this.ensureContext();
    if (!ctx) return;
    try {
      this.outputSource?.disconnect();
      const source = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 256;
      source.connect(analyser);
      this.outputSource = source;
      this.outputAnalyser = analyser;
      this.ensureLoop();
    } catch {
      // Non-fatal in headless/test environments
    }
  }

  teardown(): void {
    if (this.timer !== null) {
      this.deps.clearIntervalFn(this.timer);
      this.timer = null;
    }
    try {
      this.inputSource?.disconnect();
    } catch {
      // ignore
    }
    try {
      this.outputSource?.disconnect();
    } catch {
      // ignore
    }
    this.inputSource = null;
    this.outputSource = null;
    this.inputAnalyser = null;
    this.outputAnalyser = null;
    if (this.ctx) {
      void this.ctx.close?.().catch(() => {});
      this.ctx = null;
    }
  }
}
