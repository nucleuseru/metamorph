export type SyncMode =
  | "locked"
  | "audio_master"
  | "virtual_clock"
  | "bypass_video_only"
  | "bypass_audio_only"
  | "idle";

export type TrackState = "inactive" | "active" | "paused" | "stale";

export interface AVSyncConfig {
  readonly enabled: boolean;
  readonly minPlayoutDelayMs: number;
  readonly maxPlayoutDelayMs: number;
  readonly safetyMarginMs: number;
  readonly jitterMultiplier: number;
  readonly staleTrackTimeoutMs: number;
  readonly targetSlewRateUpMsPerSec: number;
  readonly targetSlewRateDownMsPerSec: number;
  readonly bypassSlewRateDownMsPerSec: number;
  readonly driftDeadbandMs: number;
  readonly maxPlaybackRateDelta: number;
  readonly hardResyncThresholdMs: number;
  readonly maxQueuedVideoFrames: number;
  readonly manualOffsetMs: number;
}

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
  maxQueuedVideoFrames: 96,
  manualOffsetMs: 0,
};

export interface AVSyncTelemetry {
  readonly mode: SyncMode;
  readonly syncActive: boolean;
  readonly videoState: TrackState;
  readonly audioState: TrackState;
  readonly videoLatencyMs: number;
  readonly audioLatencyMs: number;
  readonly videoJitterMs: number;
  readonly audioJitterMs: number;
  readonly targetDelayMs: number;
  readonly rawTargetDelayMs: number;
  readonly avOffsetMs: number;
  readonly audioDriftMs: number;
  readonly audioPlaybackRate: number;
  readonly audioOutputLatencyMs: number;
  readonly manualOffsetMs: number;
  readonly videoHoldMs: number;
  readonly audioHoldMs: number;
  readonly videoQueueLength: number;
  readonly audioBufferedMs: number;
  readonly droppedVideoFrames: number;
  readonly audioUnderruns: number;
  readonly audioHardResyncs: number;
}

export interface AudioWorkletTelemetry {
  readonly currentPtsMs: number | null;
  readonly bufferedMs: number;
  readonly priming: boolean;
  readonly underruns: number;
  readonly playbackRate: number;
  readonly reportedAtMs: number;
}

export interface AudioPlayoutDirective {
  readonly playbackRate: number;
  readonly desiredWorkletPtsMs: number | null;
  readonly resyncTargetPtsMs: number | null;
  readonly silenceTrimMs: number;
}
