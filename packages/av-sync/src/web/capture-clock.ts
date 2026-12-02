export interface AudioCaptureClockOptions {
  readonly targetSampleRate: number;
  readonly chunkSamples: number;
  readonly baseLatencyMs?: number | undefined;
  readonly discontinuityThresholdMs?: number | undefined;
  readonly warmupChunks?: number | undefined;
  readonly clock?: (() => number) | undefined;
}

const DEFAULT_CLOCK = (): number => performance.now();

/**
 * Sample-clock anchored audio capture PTS generator.
 *
 * Uses a minimum-delay filter to reject main-thread `AudioWorklet` postMessage
 * delivery jitter while compensating `AudioContext.baseLatency` and tracking slow
 * hardware clock drift. Guarantees strictly monotonic microsecond PTS values.
 */
export class AudioCaptureClock {
  private targetSampleRate: number;
  private chunkSamples: number;
  private baseLatencyMs: number;
  private readonly discontinuityThresholdMs: number;
  private readonly warmupChunks: number;
  private readonly clock: () => number;

  private originMs: number | null = null;
  private chunkCount = 0;
  private fallbackSampleCount = 0;
  private lastPtsUs = -1n;

  constructor(options: AudioCaptureClockOptions) {
    this.targetSampleRate = Math.max(1, options.targetSampleRate);
    this.chunkSamples = Math.max(1, options.chunkSamples);
    this.baseLatencyMs = clampLatency(options.baseLatencyMs ?? 0);
    this.discontinuityThresholdMs = options.discontinuityThresholdMs ?? 250;
    this.warmupChunks = Math.max(1, options.warmupChunks ?? 10);
    this.clock = options.clock ?? DEFAULT_CLOCK;
  }

  setBaseLatencyMs(latencyMs: number): void {
    if (Number.isFinite(latencyMs)) {
      this.baseLatencyMs = clampLatency(latencyMs);
    }
  }

  configure(targetSampleRate: number, chunkSamples: number): void {
    if (Number.isFinite(targetSampleRate) && targetSampleRate > 0) {
      this.targetSampleRate = targetSampleRate;
    }
    if (Number.isFinite(chunkSamples) && chunkSamples > 0) {
      this.chunkSamples = chunkSamples;
    }
    this.reset(false);
  }

  reset(resetMonotonicPts = false): void {
    this.originMs = null;
    this.chunkCount = 0;
    this.fallbackSampleCount = 0;
    if (resetMonotonicPts) {
      this.lastPtsUs = -1n;
    }
  }

  nextChunkPtsUs(chunkStartSample?: number, nowMsInput?: number): bigint {
    const nowMs = nowMsInput ?? this.clock();
    let sampleOffset: number;
    if (
      typeof chunkStartSample === "number" &&
      Number.isFinite(chunkStartSample) &&
      chunkStartSample >= 0
    ) {
      sampleOffset = chunkStartSample;
    } else {
      sampleOffset = this.fallbackSampleCount;
      this.fallbackSampleCount += this.chunkSamples;
    }

    const sampleMediaMs = (sampleOffset / this.targetSampleRate) * 1_000;
    const chunkDurationMs = (this.chunkSamples / this.targetSampleRate) * 1_000;
    const observedStartWallMs = nowMs - chunkDurationMs - this.baseLatencyMs;
    const observedOriginMs = observedStartWallMs - sampleMediaMs;

    if (
      this.originMs === null ||
      Math.abs(observedOriginMs - this.originMs) > this.discontinuityThresholdMs
    ) {
      this.originMs = observedOriginMs;
      this.chunkCount = 1;
    } else if (this.chunkCount < this.warmupChunks) {
      this.originMs = Math.min(this.originMs, observedOriginMs);
      this.chunkCount++;
    } else if (observedOriginMs < this.originMs) {
      this.originMs = 0.75 * this.originMs + 0.25 * observedOriginMs;
    } else {
      this.originMs = 0.998 * this.originMs + 0.002 * observedOriginMs;
    }

    const rawPtsUs = BigInt(Math.max(0, Math.round((this.originMs + sampleMediaMs) * 1_000)));
    const nextPtsUs = rawPtsUs > this.lastPtsUs ? rawPtsUs : this.lastPtsUs + 1n;
    this.lastPtsUs = nextPtsUs;
    return nextPtsUs;
  }
}

function clampLatency(ms: number): number {
  if (!Number.isFinite(ms)) return 0;
  return Math.max(0, Math.min(500, ms));
}

interface VideoFrameCallbackMetadataLike {
  readonly presentationTime?: number;
}

interface VideoElementWithRVFC {
  requestVideoFrameCallback?: (
    callback: (now: number, metadata: VideoFrameCallbackMetadataLike) => void,
  ) => number;
  cancelVideoFrameCallback?: (handle: number) => void;
}

export interface VideoCaptureClockOptions {
  readonly clock?: (() => number) | undefined;
}

/**
 * Monotonic video capture PTS generator using `requestVideoFrameCallback`
 * presentation timestamps when supported, with safe `performance.now()` fallback.
 */
export class VideoCaptureClock {
  private readonly clock: () => number;
  private videoEl: VideoElementWithRVFC | null = null;
  private callbackHandle: number | null = null;
  private latestFrameTimeMs: number | null = null;
  private latestCallbackAtMs: number | null = null;
  private lastPtsUs = -1n;

  constructor(options: VideoCaptureClockOptions = {}) {
    this.clock = options.clock ?? DEFAULT_CLOCK;
  }

  attach(videoEl: HTMLVideoElement | null): void {
    this.detach();
    if (!videoEl) return;

    const candidate = videoEl as unknown as VideoElementWithRVFC;
    if (typeof candidate.requestVideoFrameCallback !== "function") {
      return;
    }

    this.videoEl = candidate;
    const onFrame = (now: number, metadata: VideoFrameCallbackMetadataLike): void => {
      if (this.videoEl !== candidate) return;
      const nowFallback = Number.isFinite(now) && now > 0 ? now : this.clock();
      const presTime = metadata?.presentationTime;
      const validPres =
        typeof presTime === "number" &&
        Number.isFinite(presTime) &&
        presTime > 0 &&
        Math.abs(nowFallback - presTime) <= 250;
      this.latestFrameTimeMs = validPres ? presTime : nowFallback;
      this.latestCallbackAtMs = this.clock();
      this.callbackHandle = candidate.requestVideoFrameCallback?.(onFrame) ?? null;
    };

    this.callbackHandle = candidate.requestVideoFrameCallback(onFrame);
  }

  detach(): void {
    if (
      this.videoEl &&
      this.callbackHandle !== null &&
      typeof this.videoEl.cancelVideoFrameCallback === "function"
    ) {
      try {
        this.videoEl.cancelVideoFrameCallback(this.callbackHandle);
      } catch {
        // ignore detached media element errors
      }
    }
    this.videoEl = null;
    this.callbackHandle = null;
    this.latestFrameTimeMs = null;
    this.latestCallbackAtMs = null;
  }

  reset(resetMonotonicPts = false): void {
    this.latestFrameTimeMs = null;
    this.latestCallbackAtMs = null;
    if (resetMonotonicPts) {
      this.lastPtsUs = -1n;
    }
  }

  samplePtsUs(nowMsInput?: number): bigint {
    const nowMs = nowMsInput ?? this.clock();
    let chosenMs = nowMs;

    if (
      this.latestFrameTimeMs !== null &&
      this.latestCallbackAtMs !== null &&
      nowMs - this.latestCallbackAtMs <= 120 &&
      this.latestFrameTimeMs >= nowMs - 120 &&
      this.latestFrameTimeMs <= nowMs
    ) {
      chosenMs = this.latestFrameTimeMs;
    }

    const rawPtsUs = BigInt(Math.max(0, Math.round(chosenMs * 1_000)));
    const nextPtsUs = rawPtsUs > this.lastPtsUs ? rawPtsUs : this.lastPtsUs + 1n;
    this.lastPtsUs = nextPtsUs;
    return nextPtsUs;
  }
}
