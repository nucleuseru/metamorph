export interface TrackLatencyEstimatorOptions {
  readonly alphaUp?: number | undefined;
  readonly alphaDown?: number | undefined;
  readonly jitterAlphaUp?: number | undefined;
  readonly jitterAlphaDown?: number | undefined;
  readonly maxSampleMs?: number | undefined;
}

/**
 * Asymmetric EWMA latency and jitter estimator.
 *
 * Uses fast upward adaptation and slow downward decay so bursty video chunks
 * and transient stalls establish a stable playout safety envelope without
 * oscillating down between frames.
 */
export class TrackLatencyEstimator {
  private readonly alphaUp: number;
  private readonly alphaDown: number;
  private readonly jitterAlphaUp: number;
  private readonly jitterAlphaDown: number;
  private maxSampleMs: number;

  private latencyMsValue = 0;
  private jitterMsValue = 0;
  private lastArrivalMsValue: number | null = null;
  private hasSampleValue = false;

  constructor(options: TrackLatencyEstimatorOptions = {}) {
    this.alphaUp = options.alphaUp ?? 0.35;
    this.alphaDown = options.alphaDown ?? 0.04;
    this.jitterAlphaUp = options.jitterAlphaUp ?? 0.25;
    this.jitterAlphaDown = options.jitterAlphaDown ?? 0.03;
    this.maxSampleMs = options.maxSampleMs ?? 6000;
  }

  get latencyMs(): number {
    return this.latencyMsValue;
  }

  get jitterMs(): number {
    return this.jitterMsValue;
  }

  get lastArrivalMs(): number | null {
    return this.lastArrivalMsValue;
  }

  get hasSample(): boolean {
    return this.hasSampleValue;
  }

  setMaxSampleMs(maxSampleMs: number): void {
    if (Number.isFinite(maxSampleMs) && maxSampleMs > 0) {
      this.maxSampleMs = maxSampleMs;
    }
  }

  observe(sampleLatencyMs: number, nowMs: number): void {
    if (!Number.isFinite(sampleLatencyMs) || !Number.isFinite(nowMs)) {
      return;
    }
    const clamped = Math.max(0, Math.min(this.maxSampleMs, sampleLatencyMs));
    this.lastArrivalMsValue = nowMs;

    if (!this.hasSampleValue) {
      this.latencyMsValue = clamped;
      this.jitterMsValue = 0;
      this.hasSampleValue = true;
      return;
    }

    const upwardDev = Math.max(0, clamped - this.latencyMsValue);
    const latAlpha = clamped > this.latencyMsValue ? this.alphaUp : this.alphaDown;
    this.latencyMsValue = (1 - latAlpha) * this.latencyMsValue + latAlpha * clamped;

    const jitterAlpha = upwardDev > this.jitterMsValue ? this.jitterAlphaUp : this.jitterAlphaDown;
    this.jitterMsValue = (1 - jitterAlpha) * this.jitterMsValue + jitterAlpha * upwardDev;
  }

  effectiveLatencyMs(jitterMultiplier: number): number {
    if (!this.hasSampleValue) {
      return 0;
    }
    return this.latencyMsValue + Math.max(0, jitterMultiplier) * this.jitterMsValue;
  }

  reset(): void {
    this.latencyMsValue = 0;
    this.jitterMsValue = 0;
    this.lastArrivalMsValue = null;
    this.hasSampleValue = false;
  }
}
