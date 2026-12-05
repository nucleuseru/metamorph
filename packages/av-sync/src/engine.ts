import {
  FrameFlags,
  Track,
  type Track as TrackType,
  type VideoCodec as VideoCodecType,
} from "@metamorph/shared";
import { Effect, Schema } from "effect";

import { InvalidSyncConfigError } from "./errors.ts";
import { TrackLatencyEstimator } from "./latency-estimator.ts";
import {
  DEFAULT_AV_SYNC_CONFIG,
  AVSyncConfigSchema,
  type AVSyncConfig,
  type AVSyncTelemetry,
  type AudioPlayoutDirective,
  type AudioWorkletTelemetry,
  type SyncMode,
  type TrackState,
} from "./schema.ts";
import { VideoFrameQueue, type QueuedVideoFrame } from "./video-queue.ts";

export interface ConfigureTracksInput {
  readonly videoEnabled: boolean;
  readonly audioEnabled: boolean;
  readonly audioBlockTimeMs?: number | undefined;
}

export interface PushVideoFrameInput<TPayload> {
  readonly ptsUs: bigint | number;
  readonly seq: number;
  readonly codec: VideoCodecType;
  readonly flags: FrameFlags;
  readonly payload: TPayload;
  readonly isKeyframe?: boolean | undefined;
  readonly arrivedAtMs?: number | undefined;
  readonly onDrop?: (() => void) | undefined;
}

export interface NoteAudioArrivalInput {
  readonly ptsUs: bigint | number;
  readonly durationMs?: number | undefined;
  readonly flags?: FrameFlags | undefined;
  readonly arrivedAtMs?: number | undefined;
}

export interface SyncTickResult {
  readonly audioDirective: AudioPlayoutDirective;
  readonly videoTargetPtsMs: number;
  readonly masterPtsMs: number;
  readonly telemetry: AVSyncTelemetry;
}

export interface PollVideoFrameResult<TPayload> {
  readonly frame: QueuedVideoFrame<TPayload> | null;
  readonly droppedCount: number;
  readonly videoTargetPtsMs: number;
  readonly audioDirective: AudioPlayoutDirective;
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
  private audioBlockTimeMs: number;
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
  private lastAudioArrivalPtsMs: number | null = null;

  private videoPresentedPtsMs: number | null = null;
  private videoPresentedAtMs: number | null = null;
  private lastAvOffsetMs = 0;

  private lastResyncIssuedAtMs = -Infinity;
  private lastSilenceTrimAtMs = -Infinity;
  private lastDirective: AudioPlayoutDirective = {
    playbackRate: 1.0,
    desiredWorkletPtsMs: null,
    resyncTargetPtsMs: null,
    silenceTrimMs: 0,
    targetHoldMs: 0,
  };

  private droppedVideoFramesCount = 0;
  private repeatedVideoFramesCount = 0;
  private audioUnderrunsCount = 0;
  private audioHardResyncsCount = 0;
  private audioSilenceTrimsCount = 0;

  constructor(config: AVSyncConfig = DEFAULT_AV_SYNC_CONFIG, clock: () => number = DEFAULT_CLOCK) {
    this.config = config;
    this.clock = clock;
    this.audioBlockTimeMs = config.audioBlockTimeMs;
    this.manualOffsetMs = config.manualOffsetMs;
    this.targetDelayMs = config.minPlayoutDelayMs;

    const maxSampleMs = config.maxPlayoutDelayMs * 3;
    this.videoEstimator = new TrackLatencyEstimator({ maxSampleMs });
    this.audioEstimator = new TrackLatencyEstimator({ maxSampleMs });
    this.videoQueue = new VideoFrameQueue<TVideoPayload>(config.maxQueuedVideoFrames);
  }

  configureTracks(input: ConfigureTracksInput): void {
    const prevVideo = this.videoEnabled;
    const prevAudio = this.audioEnabled;

    this.videoEnabled = input.videoEnabled;
    this.audioEnabled = input.audioEnabled;

    if (typeof input.audioBlockTimeMs === "number" && Number.isFinite(input.audioBlockTimeMs)) {
      this.audioBlockTimeMs = clamp(input.audioBlockTimeMs, 20, 2_000);
    }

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
      this.lastAudioArrivalPtsMs = null;
      this.lastResyncIssuedAtMs = -Infinity;
      this.lastSilenceTrimAtMs = -Infinity;
      this.lastDirective = {
        playbackRate: 1.0,
        desiredWorkletPtsMs: null,
        resyncTargetPtsMs: null,
        silenceTrimMs: 0,
        targetHoldMs: 0,
      };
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
    this.repeatedVideoFramesCount = 0;
    this.audioUnderrunsCount = 0;
    this.audioHardResyncsCount = 0;
    this.audioSilenceTrimsCount = 0;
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

    const sampleLatencyMs = Math.max(0, nowMs - ptsMs);
    this.videoEstimator.observe(sampleLatencyMs, nowMs);

    if (!hadSample && this.isAudioPrimingOrUnstarted()) {
      const target = this.computeRawTargetDelayMs(nowMs);
      this.targetDelayMs = Math.max(this.targetDelayMs, target);
      this.hasInitializedDelay = true;
    }

    const isKeyframe = input.isKeyframe ?? (input.flags & FrameFlags.KEYFRAME) !== 0;

    const dropped = this.videoQueue.enqueue({
      ptsUs,
      ptsMs,
      seq: input.seq,
      codec: input.codec,
      flags: input.flags,
      isKeyframe,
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
    this.lastAudioArrivalPtsMs = ptsMs;

    const sampleLatencyMs = Math.max(0, nowMs - ptsMs);
    this.audioEstimator.observe(sampleLatencyMs, nowMs);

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
    if (
      typeof telemetry.silenceTrims === "number" &&
      telemetry.silenceTrims > this.audioSilenceTrimsCount
    ) {
      this.audioSilenceTrimsCount = telemetry.silenceTrims;
    }
  }

  tick(nowMsInput?: number): SyncTickResult {
    return this.advanceClock(nowMsInput, true);
  }

  pollVideoFrame(nowMsInput?: number): PollVideoFrameResult<TVideoPayload> {
    const nowMs = nowMsInput ?? this.clock();
    const tickResult = this.advanceClock(nowMs, false);
    const selected = this.videoQueue.selectDueFrame(tickResult.videoTargetPtsMs);

    if (selected.frame !== null) {
      this.recordVideoPresentation(selected.frame.ptsMs, nowMs, selected.droppedCount);
    } else if (this.videoPresentedPtsMs !== null) {
      this.repeatedVideoFramesCount++;
    }

    return {
      frame: selected.frame,
      droppedCount: selected.droppedCount,
      videoTargetPtsMs: tickResult.videoTargetPtsMs,
      audioDirective: tickResult.audioDirective,
    };
  }

  peekVideoTargetPtsMs(nowMsInput?: number): number {
    return this.advanceClock(nowMsInput, false).videoTargetPtsMs;
  }

  private advanceClock(nowMsInput?: number, emitOneShotAudioActions = true): SyncTickResult {
    const nowMs = nowMsInput ?? this.clock();
    const dtMs = this.lastTickMs === null ? 0 : Math.max(0, Math.min(250, nowMs - this.lastTickMs));
    const dtSec = dtMs / 1_000;
    this.lastTickMs = nowMs;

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

    const rawTarget = this.computeRawTargetDelayMs(nowMs, videoState, audioState);
    this.rawTargetDelayMs = rawTarget;

    if (
      !this.hasInitializedDelay &&
      (this.videoEstimator.hasSample || this.audioEstimator.hasSample)
    ) {
      this.targetDelayMs = rawTarget;
      this.hasInitializedDelay = true;
    } else if (dtSec > 0) {
      const dualSync = this.config.enabled && videoState === "active" && audioState === "active";
      if (rawTarget > this.targetDelayMs) {
        this.targetDelayMs = Math.min(
          rawTarget,
          this.targetDelayMs + this.config.targetSlewRateUpMsPerSec * dtSec,
        );
      } else if (rawTarget < this.targetDelayMs) {
        const downRate = dualSync
          ? this.config.targetSlewRateDownMsPerSec
          : this.config.bypassSlewRateDownMsPerSec;
        this.targetDelayMs = Math.max(rawTarget, this.targetDelayMs - downRate * dtSec);
      }
    }

    const desiredPresentPtsMs = nowMs - this.targetDelayMs;
    const audioEarPtsMs = audioState === "active" ? this.computeAudioEarPtsMs(nowMs) : null;

    let playbackRate = 1.0;
    let resyncTargetPtsMs: number | null = null;
    let silenceTrimMs = 0;
    let audioDriftMs = 0;

    const dualSync = this.config.enabled && videoState === "active" && audioState === "active";
    const desiredWorkletPtsMs =
      dualSync && this.audioEnabled && !this.audioPaused
        ? desiredPresentPtsMs + this.audioOutputLatencyMsValue
        : null;

    if (audioEarPtsMs !== null && dualSync) {
      audioDriftMs = audioEarPtsMs - desiredPresentPtsMs;
      const absDrift = Math.abs(audioDriftMs);

      if (absDrift >= this.config.hardResyncThresholdMs) {
        if (emitOneShotAudioActions && nowMs - this.lastResyncIssuedAtMs >= RESYNC_COOLDOWN_MS) {
          resyncTargetPtsMs = desiredPresentPtsMs + this.audioOutputLatencyMsValue;
          this.lastResyncIssuedAtMs = nowMs;
          this.audioHardResyncsCount++;
        }
        playbackRate = 1.0;
      } else if (absDrift > this.config.driftDeadbandMs) {
        const excess = absDrift - this.config.driftDeadbandMs;
        const norm = Math.min(1, excess / 150);
        const delta = norm * this.config.maxPlaybackRateDelta;
        playbackRate = audioDriftMs > 0 ? 1 - delta : 1 + delta;

        if (
          emitOneShotAudioActions &&
          audioDriftMs < -this.config.driftDeadbandMs &&
          nowMs - this.lastSilenceTrimAtMs >= SILENCE_TRIM_COOLDOWN_MS
        ) {
          silenceTrimMs = Math.min(absDrift, 200);
          this.lastSilenceTrimAtMs = nowMs;
          if (this.audioCursor?.silenceTrims === undefined) {
            this.audioSilenceTrimsCount++;
          }
        }
      }
    }

    const audioHoldMs =
      audioState === "active" && this.audioEstimator.hasSample
        ? Math.max(
            0,
            this.targetDelayMs - (this.audioEstimator.latencyMs + this.audioOutputLatencyMsValue),
          )
        : 0;

    const audioDirective: AudioPlayoutDirective = {
      playbackRate,
      desiredWorkletPtsMs,
      resyncTargetPtsMs,
      silenceTrimMs,
      targetHoldMs: audioHoldMs,
    };
    if (emitOneShotAudioActions) {
      this.lastDirective = audioDirective;
    }

    let masterPtsMs: number;
    let mode: SyncMode;

    const dualHealthy =
      this.config.enabled &&
      videoState === "active" &&
      audioState === "active" &&
      this.videoEstimator.hasSample &&
      this.audioEstimator.hasSample;

    if (this.config.enabled && audioEarPtsMs !== null) {
      masterPtsMs = audioEarPtsMs;
      this.virtualPtsMs = audioEarPtsMs;
      mode =
        videoState === "active" ? (dualHealthy ? "locked" : "audio_master") : "bypass_audio_only";
    } else {
      if (this.virtualPtsMs === null) {
        this.virtualPtsMs = desiredPresentPtsMs;
      } else {
        this.virtualPtsMs += dtMs;
        const err = desiredPresentPtsMs - this.virtualPtsMs;
        if (Math.abs(err) >= this.config.hardResyncThresholdMs) {
          this.virtualPtsMs = desiredPresentPtsMs;
        } else if (dtMs > 0) {
          const maxStep = dtMs * 0.25;
          this.virtualPtsMs += clamp(err, -maxStep, maxStep);
        }
      }
      masterPtsMs = this.virtualPtsMs;

      if (videoState === "active") {
        mode = this.audioEnabled && !this.audioPaused ? "virtual_clock" : "bypass_video_only";
      } else if (audioState === "active") {
        mode = "bypass_audio_only";
      } else {
        mode = "idle";
      }
    }

    const videoTargetPtsMs = masterPtsMs - this.manualOffsetMs;
    const telemetry = this.buildTelemetry({
      nowMs,
      mode,
      syncActive: dualHealthy,
      videoState,
      audioState,
      masterPtsMs,
      audioEarPtsMs,
      audioDriftMs,
      playbackRate,
      audioHoldMs,
    });

    return {
      audioDirective,
      videoTargetPtsMs,
      masterPtsMs,
      telemetry,
    };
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

  recordVideoRepeated(): void {
    this.repeatedVideoFramesCount++;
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

    const rawTarget = this.computeRawTargetDelayMs(nowMs, videoState, audioState);
    const audioEarPtsMs = audioState === "active" ? this.computeAudioEarPtsMs(nowMs) : null;
    const desiredPresentPtsMs = nowMs - this.targetDelayMs;
    const dualSync = this.config.enabled && videoState === "active" && audioState === "active";
    const audioDriftMs =
      audioEarPtsMs !== null && dualSync ? audioEarPtsMs - desiredPresentPtsMs : 0;

    const dualHealthy =
      this.config.enabled &&
      videoState === "active" &&
      audioState === "active" &&
      this.videoEstimator.hasSample &&
      this.audioEstimator.hasSample;

    const masterPtsMs =
      this.config.enabled && audioEarPtsMs !== null
        ? audioEarPtsMs
        : (this.virtualPtsMs ?? desiredPresentPtsMs);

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

    return this.buildTelemetry({
      nowMs,
      mode,
      syncActive: dualHealthy,
      videoState,
      audioState,
      masterPtsMs,
      audioEarPtsMs,
      audioDriftMs,
      playbackRate: this.lastDirective.playbackRate,
      audioHoldMs,
      rawTargetOverride: rawTarget,
    });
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

  private buildTelemetry(args: {
    readonly nowMs: number;
    readonly mode: SyncMode;
    readonly syncActive: boolean;
    readonly videoState: TrackState;
    readonly audioState: TrackState;
    readonly masterPtsMs: number;
    readonly audioEarPtsMs: number | null;
    readonly audioDriftMs: number;
    readonly playbackRate: number;
    readonly audioHoldMs: number;
    readonly rawTargetOverride?: number | undefined;
  }): AVSyncTelemetry {
    const rawTargetDelayMs = args.rawTargetOverride ?? this.rawTargetDelayMs;
    const videoHoldMs =
      args.videoState === "active" && this.videoEstimator.hasSample
        ? Math.max(0, this.targetDelayMs - this.manualOffsetMs - this.videoEstimator.latencyMs)
        : 0;

    let avOffsetMs = 0;
    if (args.syncActive && args.audioEarPtsMs !== null && this.videoPresentedPtsMs !== null) {
      const flipAgeMs =
        this.videoPresentedAtMs === null ? Infinity : args.nowMs - this.videoPresentedAtMs;
      if (flipAgeMs <= VIDEO_FLIP_STALE_MS) {
        avOffsetMs = this.lastAvOffsetMs;
      } else {
        avOffsetMs = this.videoPresentedPtsMs - (args.audioEarPtsMs - this.manualOffsetMs);
      }
    }

    return {
      mode: args.mode,
      syncActive: args.syncActive,
      videoState: args.videoState,
      audioState: args.audioState,
      videoLatencyMs: Number(this.videoEstimator.latencyMs.toFixed(2)),
      audioLatencyMs: Number(this.audioEstimator.latencyMs.toFixed(2)),
      videoJitterMs: Number(this.videoEstimator.jitterMs.toFixed(2)),
      audioJitterMs: Number(this.audioEstimator.jitterMs.toFixed(2)),
      targetDelayMs: Number(this.targetDelayMs.toFixed(2)),
      rawTargetDelayMs: Number(rawTargetDelayMs.toFixed(2)),
      playoutPtsMs: Number(args.masterPtsMs.toFixed(2)),
      audioPlayoutPtsMs: args.audioEarPtsMs === null ? null : Number(args.audioEarPtsMs.toFixed(2)),
      videoPresentedPtsMs:
        this.videoPresentedPtsMs === null ? null : Number(this.videoPresentedPtsMs.toFixed(2)),
      avOffsetMs: Number(avOffsetMs.toFixed(2)),
      audioDriftMs: Number(args.audioDriftMs.toFixed(2)),
      audioPlaybackRate: Number(args.playbackRate.toFixed(5)),
      audioOutputLatencyMs: Number(this.audioOutputLatencyMsValue.toFixed(2)),
      manualOffsetMs: Number(this.manualOffsetMs.toFixed(2)),
      videoHoldMs: Number(videoHoldMs.toFixed(2)),
      audioHoldMs: Number(args.audioHoldMs.toFixed(2)),
      videoQueueLength: this.videoQueue.length,
      audioBufferedMs: Number((this.audioCursor?.bufferedMs ?? 0).toFixed(2)),
      droppedVideoFrames: this.droppedVideoFramesCount,
      repeatedVideoFrames: this.repeatedVideoFramesCount,
      audioUnderruns: this.audioUnderrunsCount,
      audioHardResyncs: this.audioHardResyncsCount,
      audioSilenceTrims: this.audioSilenceTrimsCount,
    };
  }
}

function validateSyncConfig(partial?: Partial<AVSyncConfig>): AVSyncConfig {
  const merged = {
    ...DEFAULT_AV_SYNC_CONFIG,
    ...partial,
  };
  try {
    return Schema.decodeSync(AVSyncConfigSchema)(merged);
  } catch (cause) {
    throw new InvalidSyncConfigError({
      message: cause instanceof Error ? cause.message : "Invalid A/V sync configuration.",
      cause,
    });
  }
}

export function makeAVSyncEngine<TVideoPayload = Uint8Array>(
  config?: Partial<AVSyncConfig>,
  clock?: () => number,
): AVSyncEngine<TVideoPayload> {
  const validated = validateSyncConfig(config);
  return new AVSyncEngine<TVideoPayload>(validated, clock);
}

export const makeAVSyncEngineEffect = <TVideoPayload = Uint8Array>(
  config?: Partial<AVSyncConfig>,
  clock?: () => number,
): Effect.Effect<AVSyncEngine<TVideoPayload>, InvalidSyncConfigError> => {
  const merged = {
    ...DEFAULT_AV_SYNC_CONFIG,
    ...config,
  };
  return Schema.decodeEffect(AVSyncConfigSchema)(merged).pipe(
    Effect.mapError(
      (cause) =>
        new InvalidSyncConfigError({
          message: cause.message,
          cause,
        }),
    ),
    Effect.map((validated) => new AVSyncEngine<TVideoPayload>(validated, clock)),
  );
};
