export { InvalidFrameError, InvalidSyncConfigError } from "./errors.ts";
export { TrackLatencyEstimator, type TrackLatencyEstimatorOptions } from "./latency-estimator.ts";
export {
  AVSyncConfigSchema,
  AVSyncTelemetrySchema,
  DEFAULT_AV_SYNC_CONFIG,
  SyncMode,
  TrackState,
  toSharedSyncTelemetry,
  type AVSyncConfig,
  type AVSyncTelemetry,
  type AudioPlayoutDirective,
  type AudioWorkletTelemetry,
} from "./schema.ts";
export {
  VideoFrameQueue,
  type QueuedVideoFrame,
  type SelectDueFrameResult,
} from "./video-queue.ts";
export {
  AVSyncEngine,
  makeAVSyncEngine,
  makeAVSyncEngineEffect,
  type ConfigureTracksInput,
  type NoteAudioArrivalInput,
  type PollVideoFrameResult,
  type PushVideoFrameInput,
  type SyncTickResult,
} from "./engine.ts";
export { AVSyncService, type AVSyncServiceShape } from "./service.ts";
