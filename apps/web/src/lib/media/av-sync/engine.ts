import { Track, type Track as TrackType } from "@metamorph/shared";

import { TrackLatencyEstimator } from "./latency-estimator.ts";
import {
  DEFAULT_AV_SYNC_CONFIG,
  type AVSyncConfig,
  type AVSyncTelemetry,
  type AudioPlayoutDirective,
  type AudioWorkletTelemetry,
  type SyncMode,
  type TrackState,
} from "./types.ts";
import { VideoFrameQueue, type QueuedVideoFrame } from "./video-queue.ts";

export interface ConfigureTracksInput {
  readonly videoEnabled: boolean;
  readonly audioEnabled: boolean;
}

export interface PushVideoFrameInput<TPayload> {
  readonly ptsUs: bigint | number;
  readonly seq: number;
  readonly isKeyframe: boolean;
  readonly payload: TPayload;
  readonly arrivedAtMs?: number | undefined;
  readonly onDrop?: (() => void) | undefined;
}

export interface NoteAudioArrivalInput {
  readonly ptsUs: bigint | number;
  readonly arrivedAtMs?: number | undefined;
}

export interface SyncTickResult {
  readonly audioDirective: AudioPlayoutDirective;
  readonly videoTargetPtsMs: number;
  readonly masterPtsMs: number;
  readonly telemetry: AVSyncTelemetry;
}

const DEFAULT_CLOCK = (): number => performance.now();
const RESYNC_COOLDOWN_MS = 400;
const SILENCE_TRIM_COOLDOWN_MS = 120;
const WORKLET_TELEMETRY_STALE_MS = 500;
const VIDEO_FLIP_STALE_MS = 120;

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function ptsUsToMs(ptsUs: bigint | number): number {
  const numericUs = typeof ptsUs === "bigint" ? Number(ptsUs) : ptsUs;
  if (!Number.isFinite(numericUs) || numericUs < 0) {
    return 0;
  }
  return numericUs / 1_000;
}

function assertRange(name: keyof AVSyncConfig, value: number, min: number, max: number): void {
  if (!Number.isFinite(value) || value < min || value > max) {
    throw new RangeError(`Invalid ${name}=${String(value)} (expected [${min}, ${max}])`);
  }
}

function normalizeSyncConfig(partial?: Partial<AVSyncConfig>): AVSyncConfig {
  const cfg = { ...DEFAULT_AV_SYNC_CONFIG, ...partial };

  assertRange("minPlayoutDelayMs", cfg.minPlayoutDelayMs, 0, 5_000);
  assertRange("maxPlayoutDelayMs", cfg.maxPlayoutDelayMs, 50, 10_000);
  assertRange("safetyMarginMs", cfg.safetyMarginMs, 0, 1_000);
  assertRange("jitterMultiplier", cfg.jitterMultiplier, 0, 10);
  assertRange("staleTrackTimeoutMs", cfg.staleTrackTimeoutMs, 100, 30_000);
  assertRange("targetSlewRateUpMsPerSec", cfg.targetSlewRateUpMsPerSec, 10, 5_000);
  assertRange("targetSlewRateDownMsPerSec", cfg.targetSlewRateDownMsPerSec, 1, 2_000);
  assertRange("bypassSlewRateDownMsPerSec", cfg.bypassSlewRateDownMsPerSec, 1, 5_000);
  assertRange("driftDeadbandMs", cfg.driftDeadbandMs, 0, 200);
  assertRange("maxPlaybackRateDelta", cfg.maxPlaybackRateDelta, 0, 0.1);
  assertRange("hardResyncThresholdMs", cfg.hardResyncThresholdMs, 50, 5_000);
  assertRange("manualOffsetMs", cfg.manualOffsetMs, -500, 500);
  if (
    !Number.isInteger(cfg.maxQueuedVideoFrames) ||
    cfg.maxQueuedVideoFrames < 4 ||
    cfg.maxQueuedVideoFrames > 1_000
  ) {
    throw new RangeError(`Invalid maxQueuedVideoFrames=${String(cfg.maxQueuedVideoFrames)}`);
  }
  if (cfg.maxPlayoutDelayMs < cfg.minPlayoutDelayMs) {
    throw new RangeError("maxPlayoutDelayMs must be greater than or equal to minPlayoutDelayMs");
  }
  return cfg;
}

interface SyncSnapshot {
  readonly videoState: TrackState;
  readonly audioState: TrackState;
  readonly rawTargetDelayMs: number;
  readonly desiredPresentPtsMs: number;
  readonly audioEarPtsMs: number | null;
  readonly dualSync: boolean;
  readonly dualHealthy: boolean;
  readonly audioDriftMs: number;
  readonly audioHoldMs: number;
  readonly mode: SyncMode;
}

/**
 * Core, runtime-agnostic A/V synchronization state machine.
 *
 * Aligns independently arriving voice and video streams using client capture PTS,
 * adaptive asymmetric jitter envelopes, audio playout cursor tracking (with speaker
 * outputLatency compensation), smooth playback-rate slewing, and virtual-clock fallback.
 */
export class AVSyncEngine<TVideoPayload = Uint8Array> {
  private readonly config: AVSyncConfig;
  private readonly clock: () => number;

  private readonly videoEstimator: TrackLatencyEstimator;
  private readonly audioEstimator: TrackLatencyEstimator;
  private readonly videoQueue: VideoFrameQueue<TVideoPayload>;

  private videoEnabled = false;
  private audioEnabled = false;
  private videoPaused = false;
  private audioPaused = false;
  private manualOffsetMs: number;
  private audioOutputLatencyMsValue = 0;
  private hasAudioOutputLatency = false;

  private streamStartedAtMs: number | null = null;
  private targetDelayMs: number;
  private rawTargetDelayMs = 0;
  private hasInitializedDelay = false;

  private virtualPtsMs: number | null = null;
  private lastTickMs: number | null = null;
  private audioCursor: AudioWorkletTelemetry | null = null;
  private lastAudioArrivalMs: number | null = null;

  private videoPresentedPtsMs: number | null = null;
  private videoPresentedAtMs: number | null = null;
  private lastAvOffsetMs = 0;

  private lastResyncIssuedAtMs = -Infinity;
  private lastSilenceTrimAtMs = -Infinity;
  private lastPlaybackRate = 1.0;

  private droppedVideoFramesCount = 0;
  private audioUnderrunsCount = 0;
  private audioHardResyncsCount = 0;

  constructor(config?: Partial<AVSyncConfig>, clock: () => number = DEFAULT_CLOCK) {
    this.config = config ? normalizeSyncConfig(config) : DEFAULT_AV_SYNC_CONFIG;
    this.clock = clock;
    this.manualOffsetMs = this.config.manualOffsetMs;
    this.targetDelayMs = this.config.minPlayoutDelayMs;

    const maxSampleMs = this.config.maxPlayoutDelayMs * 3;
    this.videoEstimator = new TrackLatencyEstimator({ maxSampleMs });
    this.audioEstimator = new TrackLatencyEstimator({ maxSampleMs });
    this.videoQueue = new VideoFrameQueue<TVideoPayload>(this.config.maxQueuedVideoFrames);
  }

  configureTracks(input: ConfigureTracksInput): void {
    const prevVideo = this.videoEnabled;
    const prevAudio = this.audioEnabled;

    this.videoEnabled = input.videoEnabled;
    this.audioEnabled = input.audioEnabled;

    if (!this.videoEnabled && prevVideo) {
      this.resetTrack(Track.VIDEO);
    }
    if (!this.audioEnabled && prevAudio) {
      this.resetTrack(Track.AUDIO);
    }

    if ((this.videoEnabled || this.audioEnabled) && this.streamStartedAtMs === null) {
      this.streamStartedAtMs = this.clock();
    }
    if (!this.videoEnabled && !this.audioEnabled) {
      this.streamStartedAtMs = null;
    }
  }

  setTrackPaused(track: TrackType, paused: boolean): void {
    if (track === Track.VIDEO) {
      if (this.videoPaused === paused) return;
      this.videoPaused = paused;
      if (!paused) {
        this.videoEstimator.reset();
        this.videoQueue.clear();
        this.streamStartedAtMs = this.clock();
      }
    } else {
      if (this.audioPaused === paused) return;
      this.audioPaused = paused;
      if (!paused) {
        this.audioEstimator.reset();
        this.streamStartedAtMs = this.clock();
      }
    }
  }

  setManualOffsetMs(offsetMs: number): void {
    if (!Number.isFinite(offsetMs)) return;
    this.manualOffsetMs = clamp(offsetMs, -500, 500);
  }

  setAudioOutputLatencyMs(latencyMs: number): void {
    if (!Number.isFinite(latencyMs)) return;
    const clamped = clamp(latencyMs, 0, 1_000);
    if (!this.hasAudioOutputLatency) {
      this.audioOutputLatencyMsValue = clamped;
      this.hasAudioOutputLatency = true;
      return;
    }
    const alpha = Math.abs(clamped - this.audioOutputLatencyMsValue) > 50 ? 0.3 : 0.1;
    this.audioOutputLatencyMsValue = (1 - alpha) * this.audioOutputLatencyMsValue + alpha * clamped;
  }

  resetTrack(track: TrackType): void {
    if (track === Track.VIDEO) {
      this.videoEstimator.reset();
      this.videoQueue.clear();
      this.videoPresentedPtsMs = null;
      this.videoPresentedAtMs = null;
      this.lastAvOffsetMs = 0;
    } else {
      this.audioEstimator.reset();
      this.audioCursor = null;
      this.lastAudioArrivalMs = null;
      this.lastResyncIssuedAtMs = -Infinity;
      this.lastSilenceTrimAtMs = -Infinity;
      this.lastPlaybackRate = 1.0;
    }
  }

  reset(): void {
    this.resetTrack(Track.VIDEO);
    this.resetTrack(Track.AUDIO);
    this.videoPaused = false;
    this.audioPaused = false;
    this.streamStartedAtMs = null;
    this.targetDelayMs = this.config.minPlayoutDelayMs;
    this.rawTargetDelayMs = 0;
    this.hasInitializedDelay = false;
    this.virtualPtsMs = null;
    this.lastTickMs = null;
    this.hasAudioOutputLatency = false;
    this.audioOutputLatencyMsValue = 0;
    this.droppedVideoFramesCount = 0;
    this.audioUnderrunsCount = 0;
    this.audioHardResyncsCount = 0;
  }

  pushVideoFrame(input: PushVideoFrameInput<TVideoPayload>): number {
    if (!this.videoEnabled) {
      input.onDrop?.();
      return 0;
    }

    const nowMs = input.arrivedAtMs ?? this.clock();
    const ptsUs =
      typeof input.ptsUs === "bigint" ? input.ptsUs : BigInt(Math.max(0, Math.round(input.ptsUs)));
    const ptsMs = ptsUsToMs(ptsUs);
    const hadSample = this.videoEstimator.hasSample;

    if (this.streamStartedAtMs === null) {
      this.streamStartedAtMs = nowMs;
    }

    this.videoEstimator.observe(Math.max(0, nowMs - ptsMs), nowMs);

    if (!hadSample && this.isAudioPrimingOrUnstarted()) {
      const target = this.computeRawTargetDelayMs(nowMs);
      this.targetDelayMs = Math.max(this.targetDelayMs, target);
      this.hasInitializedDelay = true;
    }

    const dropped = this.videoQueue.enqueue({
      ptsUs,
      ptsMs,
      seq: input.seq,
      isKeyframe: input.isKeyframe,
      arrivedAtMs: nowMs,
      payload: input.payload,
      onDrop: input.onDrop,
    });

    this.droppedVideoFramesCount += dropped;
    return dropped;
  }

  noteAudioArrival(input: NoteAudioArrivalInput): void {
    if (!this.audioEnabled) return;

    const nowMs = input.arrivedAtMs ?? this.clock();
    const ptsMs = ptsUsToMs(input.ptsUs);
    const hadSample = this.audioEstimator.hasSample;

    if (this.streamStartedAtMs === null) {
      this.streamStartedAtMs = nowMs;
    }

    this.lastAudioArrivalMs = nowMs;
    this.audioEstimator.observe(Math.max(0, nowMs - ptsMs), nowMs);

    if (!hadSample && !this.hasInitializedDelay) {
      this.targetDelayMs = this.computeRawTargetDelayMs(nowMs);
      this.hasInitializedDelay = true;
    }
  }

  updateAudioCursor(telemetry: AudioWorkletTelemetry): void {
    this.audioCursor = telemetry;
    if (telemetry.underruns > this.audioUnderrunsCount) {
      this.audioUnderrunsCount = telemetry.underruns;
    }
  }

  tick(nowMsInput?: number): SyncTickResult {
    return this.advanceClock(nowMsInput, true);
  }

  peekVideoTargetPtsMs(nowMsInput?: number): number {
    return this.advanceClock(nowMsInput, false).videoTargetPtsMs;
  }

  drainEncodedVideoFrames(maxPtsMs: number): Array<QueuedVideoFrame<TVideoPayload>> {
    return this.videoQueue.drainUpTo(maxPtsMs);
  }

  peekVideoQueueHead(): QueuedVideoFrame<TVideoPayload> | null {
    return this.videoQueue.peekHead();
  }

  discardLeadingVideoDeltas(): number {
    const dropped = this.videoQueue.discardLeadingDeltas();
    this.droppedVideoFramesCount += dropped;
    return dropped;
  }

  consumeNeedsKeyframeRecovery(): boolean {
    return this.videoQueue.consumeNeedsKeyframeRecovery();
  }

  recordVideoDropped(count = 1): void {
    if (count > 0) {
      this.droppedVideoFramesCount += count;
    }
  }

  recordVideoPresentation(presentedPtsMs: number, nowMsInput?: number, droppedCount = 0): void {
    const nowMs = nowMsInput ?? this.clock();
    if (droppedCount > 0) {
      this.droppedVideoFramesCount += droppedCount;
    }
    this.videoPresentedPtsMs = presentedPtsMs;
    this.videoPresentedAtMs = nowMs;

    const audioEar = this.computeAudioEarPtsMs(nowMs);
    if (audioEar !== null) {
      this.lastAvOffsetMs = presentedPtsMs - (audioEar - this.manualOffsetMs);
    }
  }

  getTelemetry(nowMsInput?: number): AVSyncTelemetry {
    const nowMs = nowMsInput ?? this.clock();
    const snap = this.computeSnapshot(nowMs);
    const masterPtsMs =
      this.config.enabled && snap.audioEarPtsMs !== null
        ? snap.audioEarPtsMs
        : (this.virtualPtsMs ?? snap.desiredPresentPtsMs);
    return this.buildTelemetry(nowMs, snap, masterPtsMs, this.lastPlaybackRate);
  }

  private advanceClock(nowMsInput?: number, emitOneShotAudioActions = true): SyncTickResult {
    const nowMs = nowMsInput ?? this.clock();
    const dtMs = this.lastTickMs === null ? 0 : Math.max(0, Math.min(250, nowMs - this.lastTickMs));
    const dtSec = dtMs / 1_000;
    this.lastTickMs = nowMs;

    const initialSnap = this.computeSnapshot(nowMs);
    this.rawTargetDelayMs = initialSnap.rawTargetDelayMs;

    if (
      !this.hasInitializedDelay &&
      (this.videoEstimator.hasSample || this.audioEstimator.hasSample)
    ) {
      this.targetDelayMs = initialSnap.rawTargetDelayMs;
      this.hasInitializedDelay = true;
    } else if (dtSec > 0) {
      if (initialSnap.rawTargetDelayMs > this.targetDelayMs) {
        this.targetDelayMs = Math.min(
          initialSnap.rawTargetDelayMs,
          this.targetDelayMs + this.config.targetSlewRateUpMsPerSec * dtSec,
        );
      } else if (initialSnap.rawTargetDelayMs < this.targetDelayMs) {
        const downRate = initialSnap.dualSync
          ? this.config.targetSlewRateDownMsPerSec
          : this.config.bypassSlewRateDownMsPerSec;
        this.targetDelayMs = Math.max(
          initialSnap.rawTargetDelayMs,
          this.targetDelayMs - downRate * dtSec,
        );
      }
    }

    const snap = this.computeSnapshot(nowMs);

    let playbackRate = 1.0;
    let resyncTargetPtsMs: number | null = null;
    let silenceTrimMs = 0;

    const desiredWorkletPtsMs =
      snap.dualSync && this.audioEnabled && !this.audioPaused
        ? snap.desiredPresentPtsMs + this.audioOutputLatencyMsValue
        : null;

    if (snap.audioEarPtsMs !== null && snap.dualSync) {
      const absDrift = Math.abs(snap.audioDriftMs);

      if (absDrift >= this.config.hardResyncThresholdMs) {
        if (emitOneShotAudioActions && nowMs - this.lastResyncIssuedAtMs >= RESYNC_COOLDOWN_MS) {
          resyncTargetPtsMs = snap.desiredPresentPtsMs + this.audioOutputLatencyMsValue;
          this.lastResyncIssuedAtMs = nowMs;
          this.audioHardResyncsCount++;
        }
        playbackRate = 1.0;
      } else if (absDrift > this.config.driftDeadbandMs) {
        const excess = absDrift - this.config.driftDeadbandMs;
        const norm = Math.min(1, excess / 150);
        const delta = norm * this.config.maxPlaybackRateDelta;
        playbackRate = snap.audioDriftMs > 0 ? 1 - delta : 1 + delta;

        if (
          emitOneShotAudioActions &&
          snap.audioDriftMs < -this.config.driftDeadbandMs &&
          nowMs - this.lastSilenceTrimAtMs >= SILENCE_TRIM_COOLDOWN_MS
        ) {
          silenceTrimMs = Math.min(absDrift, 200);
          this.lastSilenceTrimAtMs = nowMs;
        }
      }
    }

    const audioDirective: AudioPlayoutDirective = {
      playbackRate,
      desiredWorkletPtsMs,
      resyncTargetPtsMs,
      silenceTrimMs,
    };
    if (emitOneShotAudioActions) {
      this.lastPlaybackRate = playbackRate;
    }

    let masterPtsMs: number;
    if (this.config.enabled && snap.audioEarPtsMs !== null) {
      masterPtsMs = snap.audioEarPtsMs;
      this.virtualPtsMs = snap.audioEarPtsMs;
    } else {
      if (this.virtualPtsMs === null) {
        this.virtualPtsMs = snap.desiredPresentPtsMs;
      } else {
        this.virtualPtsMs += dtMs;
        const err = snap.desiredPresentPtsMs - this.virtualPtsMs;
        if (Math.abs(err) >= this.config.hardResyncThresholdMs) {
          this.virtualPtsMs = snap.desiredPresentPtsMs;
        } else if (dtMs > 0) {
          const maxStep = dtMs * 0.25;
          this.virtualPtsMs += clamp(err, -maxStep, maxStep);
        }
      }
      masterPtsMs = this.virtualPtsMs;
    }

    const videoTargetPtsMs = masterPtsMs - this.manualOffsetMs;
    const telemetry = this.buildTelemetry(nowMs, snap, masterPtsMs, playbackRate);

    return {
      audioDirective,
      videoTargetPtsMs,
      masterPtsMs,
      telemetry,
    };
  }

  private computeSnapshot(nowMs: number): SyncSnapshot {
    const videoState = this.resolveTrackState(
      this.videoEnabled,
      this.videoPaused,
      this.videoEstimator.lastArrivalMs,
      nowMs,
    );
    const audioState = this.resolveTrackState(
      this.audioEnabled,
      this.audioPaused,
      this.lastAudioArrivalMs,
      nowMs,
    );

    const rawTargetDelayMs = this.computeRawTargetDelayMs(nowMs, videoState, audioState);
    const audioEarPtsMs = audioState === "active" ? this.computeAudioEarPtsMs(nowMs) : null;
    const desiredPresentPtsMs = nowMs - this.targetDelayMs;
    const dualSync = this.config.enabled && videoState === "active" && audioState === "active";
    const dualHealthy = dualSync && this.videoEstimator.hasSample && this.audioEstimator.hasSample;
    const audioDriftMs =
      audioEarPtsMs !== null && dualSync ? audioEarPtsMs - desiredPresentPtsMs : 0;

    let mode: SyncMode;
    if (this.config.enabled && audioEarPtsMs !== null) {
      mode =
        videoState === "active" ? (dualHealthy ? "locked" : "audio_master") : "bypass_audio_only";
    } else if (videoState === "active") {
      mode = this.audioEnabled && !this.audioPaused ? "virtual_clock" : "bypass_video_only";
    } else if (audioState === "active") {
      mode = "bypass_audio_only";
    } else {
      mode = "idle";
    }

    const audioHoldMs =
      audioState === "active" && this.audioEstimator.hasSample
        ? Math.max(
            0,
            this.targetDelayMs - (this.audioEstimator.latencyMs + this.audioOutputLatencyMsValue),
          )
        : 0;

    return {
      videoState,
      audioState,
      rawTargetDelayMs,
      desiredPresentPtsMs,
      audioEarPtsMs,
      dualSync,
      dualHealthy,
      audioDriftMs,
      audioHoldMs,
      mode,
    };
  }

  private isAudioPrimingOrUnstarted(): boolean {
    if (!this.audioEnabled || this.audioPaused) return true;
    if (this.audioCursor === null) return true;
    return this.audioCursor.priming;
  }

  private resolveTrackState(
    enabled: boolean,
    paused: boolean,
    lastArrivalMs: number | null,
    nowMs: number,
  ): TrackState {
    if (!enabled) return "inactive";
    if (paused) return "paused";
    if (lastArrivalMs !== null) {
      return nowMs - lastArrivalMs <= this.config.staleTrackTimeoutMs ? "active" : "stale";
    }
    if (
      this.streamStartedAtMs !== null &&
      nowMs - this.streamStartedAtMs > this.config.staleTrackTimeoutMs
    ) {
      return "stale";
    }
    return "active";
  }

  private computeRawTargetDelayMs(
    nowMs: number,
    videoStateArg?: TrackState,
    audioStateArg?: TrackState,
  ): number {
    const videoState =
      videoStateArg ??
      this.resolveTrackState(
        this.videoEnabled,
        this.videoPaused,
        this.videoEstimator.lastArrivalMs,
        nowMs,
      );
    const audioState =
      audioStateArg ??
      this.resolveTrackState(this.audioEnabled, this.audioPaused, this.lastAudioArrivalMs, nowMs);

    const videoActive = videoState === "active" && this.videoEstimator.hasSample;
    const audioActive = audioState === "active" && this.audioEstimator.hasSample;

    const videoReq = videoActive
      ? this.videoEstimator.effectiveLatencyMs(this.config.jitterMultiplier) +
        Math.max(0, -this.manualOffsetMs)
      : 0;
    const audioReq = audioActive
      ? this.audioEstimator.effectiveLatencyMs(this.config.jitterMultiplier) +
        this.audioOutputLatencyMsValue
      : 0;

    let desired = this.config.minPlayoutDelayMs;
    if (this.config.enabled && videoActive && audioActive) {
      desired = Math.max(videoReq, audioReq) + this.config.safetyMarginMs;
    } else if (videoActive) {
      desired = videoReq + this.config.safetyMarginMs;
    } else if (audioActive) {
      desired = audioReq + this.config.safetyMarginMs;
    }

    return clamp(desired, this.config.minPlayoutDelayMs, this.config.maxPlayoutDelayMs);
  }

  private computeAudioEarPtsMs(nowMs: number): number | null {
    if (
      !this.audioEnabled ||
      this.audioPaused ||
      this.audioCursor === null ||
      this.audioCursor.priming ||
      this.audioCursor.currentPtsMs === null
    ) {
      return null;
    }
    const elapsedMs = nowMs - this.audioCursor.reportedAtMs;
    if (elapsedMs < -50 || elapsedMs > WORKLET_TELEMETRY_STALE_MS) {
      return null;
    }
    const safeElapsedMs = Math.max(0, elapsedMs);
    const rate = this.audioCursor.playbackRate > 0 ? this.audioCursor.playbackRate : 1.0;
    return this.audioCursor.currentPtsMs + safeElapsedMs * rate - this.audioOutputLatencyMsValue;
  }

  private buildTelemetry(
    nowMs: number,
    snap: SyncSnapshot,
    _masterPtsMs: number,
    playbackRate: number,
  ): AVSyncTelemetry {
    const videoHoldMs =
      snap.videoState === "active" && this.videoEstimator.hasSample
        ? Math.max(0, this.targetDelayMs - this.manualOffsetMs - this.videoEstimator.latencyMs)
        : 0;

    let avOffsetMs = 0;
    if (snap.dualHealthy && snap.audioEarPtsMs !== null && this.videoPresentedPtsMs !== null) {
      const flipAgeMs =
        this.videoPresentedAtMs === null ? Infinity : nowMs - this.videoPresentedAtMs;
      avOffsetMs =
        flipAgeMs <= VIDEO_FLIP_STALE_MS
          ? this.lastAvOffsetMs
          : this.videoPresentedPtsMs - (snap.audioEarPtsMs - this.manualOffsetMs);
    }

    return {
      mode: snap.mode,
      syncActive: snap.dualHealthy,
      videoState: snap.videoState,
      audioState: snap.audioState,
      videoLatencyMs: Number(this.videoEstimator.latencyMs.toFixed(2)),
      audioLatencyMs: Number(this.audioEstimator.latencyMs.toFixed(2)),
      videoJitterMs: Number(this.videoEstimator.jitterMs.toFixed(2)),
      audioJitterMs: Number(this.audioEstimator.jitterMs.toFixed(2)),
      targetDelayMs: Number(this.targetDelayMs.toFixed(2)),
      rawTargetDelayMs: Number(snap.rawTargetDelayMs.toFixed(2)),
      avOffsetMs: Number(avOffsetMs.toFixed(2)),
      audioDriftMs: Number(snap.audioDriftMs.toFixed(2)),
      audioPlaybackRate: Number(playbackRate.toFixed(5)),
      audioOutputLatencyMs: Number(this.audioOutputLatencyMsValue.toFixed(2)),
      manualOffsetMs: Number(this.manualOffsetMs.toFixed(2)),
      videoHoldMs: Number(videoHoldMs.toFixed(2)),
      audioHoldMs: Number(snap.audioHoldMs.toFixed(2)),
      videoQueueLength: this.videoQueue.length,
      audioBufferedMs: Number((this.audioCursor?.bufferedMs ?? 0).toFixed(2)),
      droppedVideoFrames: this.droppedVideoFramesCount,
      audioUnderruns: this.audioUnderrunsCount,
      audioHardResyncs: this.audioHardResyncsCount,
    };
  }
}
