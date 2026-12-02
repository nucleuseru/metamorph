import type { SyncTelemetry } from "@metamorph/shared";
import { Schema } from "effect";

export const SyncMode = Schema.Literals([
  "locked",
  "audio_master",
  "virtual_clock",
  "bypass_video_only",
  "bypass_audio_only",
  "idle",
]);
export type SyncMode = typeof SyncMode.Type;

export const TrackState = Schema.Literals(["inactive", "active", "paused", "stale"]);
export type TrackState = typeof TrackState.Type;

export const AVSyncConfigSchema = Schema.Struct({
  enabled: Schema.Boolean,
  minPlayoutDelayMs: Schema.Finite.pipe(
    Schema.check(Schema.isBetween({ minimum: 0, maximum: 5_000 })),
  ),
  maxPlayoutDelayMs: Schema.Finite.pipe(
    Schema.check(Schema.isBetween({ minimum: 50, maximum: 10_000 })),
  ),
  safetyMarginMs: Schema.Finite.pipe(
    Schema.check(Schema.isBetween({ minimum: 0, maximum: 1_000 })),
  ),
  jitterMultiplier: Schema.Finite.pipe(Schema.check(Schema.isBetween({ minimum: 0, maximum: 10 }))),
  staleTrackTimeoutMs: Schema.Finite.pipe(
    Schema.check(Schema.isBetween({ minimum: 100, maximum: 30_000 })),
  ),
  targetSlewRateUpMsPerSec: Schema.Finite.pipe(
    Schema.check(Schema.isBetween({ minimum: 10, maximum: 5_000 })),
  ),
  targetSlewRateDownMsPerSec: Schema.Finite.pipe(
    Schema.check(Schema.isBetween({ minimum: 1, maximum: 2_000 })),
  ),
  bypassSlewRateDownMsPerSec: Schema.Finite.pipe(
    Schema.check(Schema.isBetween({ minimum: 1, maximum: 5_000 })),
  ),
  driftDeadbandMs: Schema.Finite.pipe(Schema.check(Schema.isBetween({ minimum: 0, maximum: 200 }))),
  maxPlaybackRateDelta: Schema.Finite.pipe(
    Schema.check(Schema.isBetween({ minimum: 0, maximum: 0.1 })),
  ),
  hardResyncThresholdMs: Schema.Finite.pipe(
    Schema.check(Schema.isBetween({ minimum: 50, maximum: 5_000 })),
  ),
  videoLateDropThresholdMs: Schema.Finite.pipe(
    Schema.check(Schema.isBetween({ minimum: 0, maximum: 1_000 })),
  ),
  maxQueuedVideoFrames: Schema.Int.pipe(
    Schema.check(Schema.isBetween({ minimum: 4, maximum: 1_000 })),
  ),
  maxQueuedAudioChunks: Schema.Int.pipe(
    Schema.check(Schema.isBetween({ minimum: 4, maximum: 1_000 })),
  ),
  manualOffsetMs: Schema.Finite.pipe(
    Schema.check(Schema.isBetween({ minimum: -500, maximum: 500 })),
  ),
  audioBlockTimeMs: Schema.Finite.pipe(
    Schema.check(Schema.isBetween({ minimum: 20, maximum: 2_000 })),
  ),
}).pipe(
  Schema.check(
    Schema.makeFilter((cfg) =>
      cfg.maxPlayoutDelayMs >= cfg.minPlayoutDelayMs
        ? undefined
        : "maxPlayoutDelayMs must be greater than or equal to minPlayoutDelayMs",
    ),
  ),
);
export type AVSyncConfig = typeof AVSyncConfigSchema.Type;

export const DEFAULT_AV_SYNC_CONFIG: AVSyncConfig = {
  enabled: true,
  minPlayoutDelayMs: 80,
  maxPlayoutDelayMs: 2_000,
  safetyMarginMs: 40,
  jitterMultiplier: 2.0,
  staleTrackTimeoutMs: 2_000,
  targetSlewRateUpMsPerSec: 600,
  targetSlewRateDownMsPerSec: 45,
  bypassSlewRateDownMsPerSec: 180,
  driftDeadbandMs: 15,
  maxPlaybackRateDelta: 0.025,
  hardResyncThresholdMs: 280,
  videoLateDropThresholdMs: 80,
  maxQueuedVideoFrames: 96,
  maxQueuedAudioChunks: 48,
  manualOffsetMs: 0,
  audioBlockTimeMs: 400,
};

export const AVSyncTelemetrySchema = Schema.Struct({
  mode: SyncMode,
  syncActive: Schema.Boolean,
  videoState: TrackState,
  audioState: TrackState,
  videoLatencyMs: Schema.Finite,
  audioLatencyMs: Schema.Finite,
  videoJitterMs: Schema.Finite,
  audioJitterMs: Schema.Finite,
  targetDelayMs: Schema.Finite,
  rawTargetDelayMs: Schema.Finite,
  playoutPtsMs: Schema.NullOr(Schema.Finite),
  audioPlayoutPtsMs: Schema.NullOr(Schema.Finite),
  videoPresentedPtsMs: Schema.NullOr(Schema.Finite),
  avOffsetMs: Schema.Finite,
  audioDriftMs: Schema.Finite,
  audioPlaybackRate: Schema.Finite,
  audioOutputLatencyMs: Schema.Finite,
  manualOffsetMs: Schema.Finite,
  videoHoldMs: Schema.Finite,
  audioHoldMs: Schema.Finite,
  videoQueueLength: Schema.Int,
  audioBufferedMs: Schema.Finite,
  droppedVideoFrames: Schema.Int,
  repeatedVideoFrames: Schema.Int,
  audioUnderruns: Schema.Int,
  audioHardResyncs: Schema.Int,
  audioSilenceTrims: Schema.Int,
});
export type AVSyncTelemetry = typeof AVSyncTelemetrySchema.Type;

export interface AudioWorkletTelemetry {
  readonly currentPtsMs: number | null;
  readonly bufferedMs: number;
  readonly priming: boolean;
  readonly underruns: number;
  readonly playbackRate: number;
  readonly reportedAtMs: number;
  readonly silenceTrims?: number | undefined;
}

export interface AudioPlayoutDirective {
  readonly playbackRate: number;
  readonly desiredWorkletPtsMs: number | null;
  readonly resyncTargetPtsMs: number | null;
  readonly silenceTrimMs: number;
  readonly targetHoldMs: number;
}

/**
 * Map rich client sync telemetry into `@metamorph/shared`'s wire `SyncTelemetry` shape.
 */
export function toSharedSyncTelemetry(telemetry: AVSyncTelemetry): SyncTelemetry {
  return {
    sync_active: telemetry.syncActive,
    video_latency_ms: telemetry.videoLatencyMs,
    audio_latency_ms: telemetry.audioLatencyMs,
    target_latency_ms: telemetry.targetDelayMs,
    offset_ms: telemetry.avOffsetMs,
    audio_hold_ms: telemetry.audioHoldMs,
    video_hold_ms: telemetry.videoHoldMs,
  };
}
