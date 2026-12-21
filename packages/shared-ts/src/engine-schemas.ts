import { Schema } from "effect";

export const Modality = Schema.Literals(["voice", "video"]);
export type Modality = typeof Modality.Type;

export const EngineLifecycleState = Schema.Literals([
  "booting",
  "ready_idle",
  "active",
  "disconnect_grace",
  "shutting_down",
]);
export type EngineLifecycleState = typeof EngineLifecycleState.Type;

export const VideoStartConfig = Schema.Struct({
  enabled: Schema.optionalKey(Schema.Boolean),
  width: Schema.optionalKey(Schema.NullOr(Schema.Int)),
  height: Schema.optionalKey(Schema.NullOr(Schema.Int)),
  fps: Schema.optionalKey(Schema.NullOr(Schema.Int)),
  num_inference_steps: Schema.optionalKey(Schema.NullOr(Schema.Int)),
  seed: Schema.optionalKey(Schema.NullOr(Schema.Int)),
  output_quality: Schema.optionalKey(Schema.NullOr(Schema.Int)),
  freeze_kv_on_static: Schema.optionalKey(Schema.NullOr(Schema.Boolean)),
  static_diff_thresh: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
});
export type VideoStartConfig = typeof VideoStartConfig.Type;

export const AudioStartConfig = Schema.Struct({
  enabled: Schema.optionalKey(Schema.Boolean),
  input_sample_rate: Schema.optionalKey(Schema.Int),
  output_sample_rate: Schema.optionalKey(Schema.Int),
  diffusion_steps: Schema.optionalKey(Schema.NullOr(Schema.Int)),
  cfg_rate: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  block_time_s: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  vad_threshold: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  passthrough: Schema.optionalKey(Schema.Boolean),
});
export type AudioStartConfig = typeof AudioStartConfig.Type;

export const SessionConfigPatch = Schema.Struct({
  prompt: Schema.optionalKey(Schema.NullOr(Schema.String)),
  ref_image_url: Schema.optionalKey(Schema.NullOr(Schema.String)),
  ref_image_base64: Schema.optionalKey(Schema.NullOr(Schema.String)),
  clear_ref_image: Schema.optionalKey(Schema.Boolean),
  ref_audio_url: Schema.optionalKey(Schema.NullOr(Schema.String)),
  ref_audio_base64: Schema.optionalKey(Schema.NullOr(Schema.String)),
  video: Schema.optionalKey(Schema.NullOr(VideoStartConfig)),
  audio: Schema.optionalKey(Schema.NullOr(AudioStartConfig)),
});
export type SessionConfigPatch = typeof SessionConfigPatch.Type;

export const BootstrapStatus = Schema.Struct({
  has_prompt: Schema.Boolean,
  prompt_preview: Schema.optionalKey(Schema.NullOr(Schema.String)),
  has_ref_image: Schema.Boolean,
  has_ref_audio: Schema.Boolean,
  voice_ready: Schema.Boolean,
  video_ready: Schema.Boolean,
});
export type BootstrapStatus = typeof BootstrapStatus.Type;

export const SyncTelemetry = Schema.Struct({
  video_latency_ms: Schema.Finite,
  audio_latency_ms: Schema.Finite,
  av_hold_video_ms: Schema.optionalKey(Schema.Finite),
  av_hold_audio_ms: Schema.optionalKey(Schema.Finite),
});
export type SyncTelemetry = typeof SyncTelemetry.Type;

export const IceServerConfig = Schema.Struct({
  urls: Schema.Array(Schema.String),
  username: Schema.optionalKey(Schema.String),
  credential: Schema.optionalKey(Schema.String),
});
export type IceServerConfig = typeof IceServerConfig.Type;

export const WebRtcOfferRequest = Schema.Struct({
  sdp: Schema.String,
  type: Schema.Literal("offer"),
  ice_servers: Schema.optionalKey(Schema.Array(IceServerConfig)),
  config: Schema.optionalKey(Schema.NullOr(SessionConfigPatch)),
});
export type WebRtcOfferRequest = typeof WebRtcOfferRequest.Type;

export const WebRtcVideoConfig = Schema.Struct({
  width: Schema.Int,
  height: Schema.Int,
  output_width: Schema.Int,
  output_height: Schema.Int,
  fps: Schema.Int,
});
export type WebRtcVideoConfig = typeof WebRtcVideoConfig.Type;

export const WebRtcAudioConfig = Schema.Struct({
  sample_rate: Schema.Int,
  block_time_s: Schema.Finite,
});
export type WebRtcAudioConfig = typeof WebRtcAudioConfig.Type;

export const WebRtcAnswerResponse = Schema.Struct({
  peer_id: Schema.String,
  sdp: Schema.String,
  type: Schema.Literal("answer"),
  voice_active: Schema.Boolean,
  video_active: Schema.Boolean,
  video_config: Schema.NullOr(WebRtcVideoConfig),
  audio_config: Schema.NullOr(WebRtcAudioConfig),
  assets: BootstrapStatus,
});
export type WebRtcAnswerResponse = typeof WebRtcAnswerResponse.Type;

export const WebRtcIceCandidateRequest = Schema.Struct({
  peer_id: Schema.String,
  candidate: Schema.String,
  sdp_mline_index: Schema.Int,
  sdp_mid: Schema.optionalKey(Schema.NullOr(Schema.String)),
});
export type WebRtcIceCandidateRequest = typeof WebRtcIceCandidateRequest.Type;

export const WebRtcIceRestartRequest = Schema.Struct({
  peer_id: Schema.String,
  sdp: Schema.String,
  type: Schema.Literal("offer"),
  ice_servers: Schema.optionalKey(Schema.Array(IceServerConfig)),
});
export type WebRtcIceRestartRequest = typeof WebRtcIceRestartRequest.Type;

export const WebRtcIceRestartResponse = Schema.Struct({
  peer_id: Schema.String,
  sdp: Schema.String,
  type: Schema.Literal("answer"),
});
export type WebRtcIceRestartResponse = typeof WebRtcIceRestartResponse.Type;

export const WebRtcOkResponse = Schema.Struct({
  ok: Schema.Boolean,
});
export type WebRtcOkResponse = typeof WebRtcOkResponse.Type;

export const EngineHealthResponse = Schema.Struct({
  status: Schema.Literal("ok"),
  instance_id: Schema.String,
  backend: Schema.Literals(["gpu", "mock"]),
  enabled_modalities: Schema.Array(Modality),
});
export type EngineHealthResponse = typeof EngineHealthResponse.Type;

export const EngineReadyResponse = Schema.Struct({
  status: Schema.Literals(["warming", "ready", "shutting_down"]),
  lifecycle_state: Schema.String,
  instance_id: Schema.String,
  enabled_modalities: Schema.Array(Modality),
  reason: Schema.optionalKey(Schema.NullOr(Schema.String)),
});
export type EngineReadyResponse = typeof EngineReadyResponse.Type;

export const EngineSessionStatusResponse = Schema.Struct({
  instance_id: Schema.String,
  user_id: Schema.optionalKey(Schema.NullOr(Schema.String)),
  lifecycle_state: Schema.String,
  enabled_modalities: Schema.Array(Modality),
  connected: Schema.Boolean,
  active_session_id: Schema.optionalKey(Schema.NullOr(Schema.String)),
  disconnect_countdown_s: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  idle_countdown_s: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  assets: BootstrapStatus,
  sync: SyncTelemetry,
});
export type EngineSessionStatusResponse = typeof EngineSessionStatusResponse.Type;

export const EngineConfigUpdateResponse = Schema.Struct({
  ok: Schema.Boolean,
  hot_swapped: Schema.Boolean,
  assets: BootstrapStatus,
});
export type EngineConfigUpdateResponse = typeof EngineConfigUpdateResponse.Type;

export const EngineShutdownResponse = Schema.Struct({
  status: Schema.Literal("shutting_down"),
  reason: Schema.String,
});
export type EngineShutdownResponse = typeof EngineShutdownResponse.Type;

export const EngineControlClientAuthRefreshMessage = Schema.Struct({
  type: Schema.Literal("auth_refresh"),
  token: Schema.String,
});

export const EngineControlClientUpdateConfigMessage = Schema.Struct({
  type: Schema.Literal("update_config"),
  prompt: Schema.optionalKey(Schema.NullOr(Schema.String)),
  ref_image_url: Schema.optionalKey(Schema.NullOr(Schema.String)),
  ref_image_base64: Schema.optionalKey(Schema.NullOr(Schema.String)),
  clear_ref_image: Schema.optionalKey(Schema.Boolean),
  ref_audio_url: Schema.optionalKey(Schema.NullOr(Schema.String)),
  ref_audio_base64: Schema.optionalKey(Schema.NullOr(Schema.String)),
  video: Schema.optionalKey(Schema.NullOr(VideoStartConfig)),
  audio: Schema.optionalKey(Schema.NullOr(AudioStartConfig)),
});

export const EngineControlClientTrackStateMessage = Schema.Struct({
  type: Schema.Literal("track_state"),
  video_paused: Schema.optionalKey(Schema.Boolean),
  audio_muted: Schema.optionalKey(Schema.Boolean),
});

export const EngineControlClientNetworkStatsMessage = Schema.Struct({
  type: Schema.Literal("network_stats"),
  rx_loss_fraction: Schema.optionalKey(Schema.Finite),
  rtt_ms: Schema.optionalKey(Schema.Finite),
  jitter_ms: Schema.optionalKey(Schema.Finite),
  available_downlink_bps: Schema.optionalKey(Schema.Finite),
  audio_jitter_buffer_ms: Schema.optionalKey(Schema.Finite),
  video_jitter_buffer_ms: Schema.optionalKey(Schema.Finite),
});

export const EngineControlClientPingMessage = Schema.Struct({
  type: Schema.Literal("ping"),
  t: Schema.optionalKey(Schema.Unknown),
});

export const EngineControlClientStopMessage = Schema.Struct({
  type: Schema.Literal("stop"),
});

export const EngineControlClientMessage = Schema.Union([
  EngineControlClientAuthRefreshMessage,
  EngineControlClientUpdateConfigMessage,
  EngineControlClientTrackStateMessage,
  EngineControlClientNetworkStatsMessage,
  EngineControlClientPingMessage,
  EngineControlClientStopMessage,
]);
export type EngineControlClientMessage = typeof EngineControlClientMessage.Type;

export const EngineControlServerReadyMessage = Schema.Struct({
  type: Schema.Literal("ready"),
  peer_id: Schema.String,
  user_id: Schema.String,
  instance_id: Schema.String,
  authorized_modalities: Schema.Array(Modality),
  enabled_modalities: Schema.Array(Modality),
  assets: BootstrapStatus,
});

export const EngineControlServerAuthOkMessage = Schema.Struct({
  type: Schema.Literal("auth_ok"),
  user_id: Schema.String,
  instance_id: Schema.String,
  authorized_modalities: Schema.Array(Modality),
  enabled_modalities: Schema.Array(Modality),
  assets: BootstrapStatus,
});

export const EngineControlServerConfigUpdatedMessage = Schema.Struct({
  type: Schema.Literal("config_updated"),
  ok: Schema.Boolean,
  hot_swapped: Schema.Boolean,
  assets: BootstrapStatus,
});

export const EngineControlServerPongMessage = Schema.Struct({
  type: Schema.Literal("pong"),
  t: Schema.optionalKey(Schema.Unknown),
  ts: Schema.Finite,
});

export const EngineControlServerSyncStatsMessage = Schema.Struct({
  type: Schema.Literal("sync_stats"),
  frames_in_video: Schema.Int,
  frames_in_audio: Schema.Int,
  frames_out_video: Schema.Int,
  frames_out_audio: Schema.Int,
  video_latency_ms: Schema.Finite,
  audio_latency_ms: Schema.Finite,
  av_hold_video_ms: Schema.optionalKey(Schema.Finite),
  av_hold_audio_ms: Schema.optionalKey(Schema.Finite),
});

export const EngineControlServerSpeechActiveMessage = Schema.Struct({
  type: Schema.Literal("speech_active"),
  active: Schema.Boolean,
});

export const EngineControlServerDroppedMessage = Schema.Struct({
  type: Schema.Literal("dropped"),
  reason: Schema.optionalKey(Schema.NullOr(Schema.String)),
});

export const EngineControlServerSessionSupersededMessage = Schema.Struct({
  type: Schema.Literal("session_superseded"),
  message: Schema.String,
});

export const EngineControlServerStoppedMessage = Schema.Struct({
  type: Schema.Literal("stopped"),
});

export const EngineControlServerErrorMessage = Schema.Struct({
  type: Schema.Literal("error"),
  code: Schema.optionalKey(Schema.String),
  message: Schema.String,
});

export const EngineControlServerMessage = Schema.Union([
  EngineControlServerReadyMessage,
  EngineControlServerAuthOkMessage,
  EngineControlServerConfigUpdatedMessage,
  EngineControlServerPongMessage,
  EngineControlServerSyncStatsMessage,
  EngineControlServerSpeechActiveMessage,
  EngineControlServerDroppedMessage,
  EngineControlServerSessionSupersededMessage,
  EngineControlServerStoppedMessage,
  EngineControlServerErrorMessage,
]);
export type EngineControlServerMessage = typeof EngineControlServerMessage.Type;

export const EngineWebhookReadyEvent = Schema.Struct({
  event: Schema.Literal("ready"),
  instance_id: Schema.String,
  timestamp: Schema.Finite,
  enabled_modalities: Schema.optionalKey(Schema.Array(Modality)),
});

export const EngineWebhookConnectedEvent = Schema.Struct({
  event: Schema.Literal("connected"),
  instance_id: Schema.String,
  timestamp: Schema.Finite,
  user_id: Schema.optionalKey(Schema.NullOr(Schema.String)),
});

export const EngineWebhookDisconnectedEvent = Schema.Struct({
  event: Schema.Literal("disconnected"),
  instance_id: Schema.String,
  timestamp: Schema.Finite,
  user_id: Schema.optionalKey(Schema.NullOr(Schema.String)),
  reason: Schema.optionalKey(Schema.String),
  disconnect_timeout_s: Schema.optionalKey(Schema.Finite),
});

export const EngineWebhookShuttingDownEvent = Schema.Struct({
  event: Schema.Literal("shutting_down"),
  instance_id: Schema.String,
  timestamp: Schema.Finite,
  user_id: Schema.optionalKey(Schema.NullOr(Schema.String)),
  reason: Schema.optionalKey(Schema.String),
});

export const EngineWebhookEvent = Schema.Union([
  EngineWebhookReadyEvent,
  EngineWebhookConnectedEvent,
  EngineWebhookDisconnectedEvent,
  EngineWebhookShuttingDownEvent,
]);
export type EngineWebhookEvent = typeof EngineWebhookEvent.Type;

export const EngineLogStream = Schema.Literals(["stdout", "stderr"]);
export type EngineLogStream = typeof EngineLogStream.Type;

export const EngineLogEntry = Schema.Struct({
  stream: EngineLogStream,
  line: Schema.String,
  timestamp: Schema.optionalKey(Schema.Finite),
});
export type EngineLogEntry = typeof EngineLogEntry.Type;

export const EngineLogBatch = Schema.Struct({
  instance_id: Schema.String,
  modalities: Schema.optionalKey(Schema.Array(Modality)),
  entries: Schema.Array(EngineLogEntry),
});
export type EngineLogBatch = typeof EngineLogBatch.Type;
