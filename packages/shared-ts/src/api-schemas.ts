import { Schema } from "effect";

import {
  AssetKind,
  OfflineJobMode,
  OfflineJobStage,
  OfflineJobStatus,
  OrchestratedSessionStatus,
  ProviderName,
  SessionConnectionMode,
  VideoOrientation,
} from "./domain.ts";
import { AudioStartConfig, IceServerConfig, Modality, VideoStartConfig } from "./engine-schemas.ts";

// ---------------------------------------------------------------------------
// Media Assets
// ---------------------------------------------------------------------------

export const MediaAssetResponse = Schema.Struct({
  id: Schema.String,
  kind: AssetKind,
  name: Schema.String,
  mimeType: Schema.String,
  byteSize: Schema.Int,
  sha256: Schema.String,
  downloadUrl: Schema.String,
  createdAt: Schema.String,
  updatedAt: Schema.String,
});
export type MediaAssetResponse = typeof MediaAssetResponse.Type;

export const AssetListResponse = Schema.Struct({
  assets: Schema.Array(MediaAssetResponse),
});
export type AssetListResponse = typeof AssetListResponse.Type;

// ---------------------------------------------------------------------------
// Personas
// ---------------------------------------------------------------------------

export const CreatePersonaRequest = Schema.Struct({
  name: Schema.NonEmptyString,
  description: Schema.optionalKey(Schema.NullOr(Schema.String)),
  modalities: Schema.NonEmptyArray(Modality),
  prompt: Schema.optionalKey(Schema.NullOr(Schema.String)),
  refImageAssetId: Schema.optionalKey(Schema.NullOr(Schema.String)),
  refAudioAssetId: Schema.optionalKey(Schema.NullOr(Schema.String)),
});
export type CreatePersonaRequest = typeof CreatePersonaRequest.Type;

export const UpdatePersonaRequest = Schema.Struct({
  name: Schema.optionalKey(Schema.NonEmptyString),
  description: Schema.optionalKey(Schema.NullOr(Schema.String)),
  modalities: Schema.optionalKey(Schema.NonEmptyArray(Modality)),
  prompt: Schema.optionalKey(Schema.NullOr(Schema.String)),
  refImageAssetId: Schema.optionalKey(Schema.NullOr(Schema.String)),
  refAudioAssetId: Schema.optionalKey(Schema.NullOr(Schema.String)),
});
export type UpdatePersonaRequest = typeof UpdatePersonaRequest.Type;

export const PersonaResponse = Schema.Struct({
  id: Schema.String,
  name: Schema.String,
  description: Schema.NullOr(Schema.String),
  modalities: Schema.Array(Modality),
  prompt: Schema.NullOr(Schema.String),
  refImageAssetId: Schema.NullOr(Schema.String),
  refImageUrl: Schema.NullOr(Schema.String),
  refAudioAssetId: Schema.NullOr(Schema.String),
  refAudioUrl: Schema.NullOr(Schema.String),
  createdAt: Schema.String,
  updatedAt: Schema.String,
});
export type PersonaResponse = typeof PersonaResponse.Type;

export const PersonaListResponse = Schema.Struct({
  personas: Schema.Array(PersonaResponse),
});
export type PersonaListResponse = typeof PersonaListResponse.Type;

// ---------------------------------------------------------------------------
// Sessions
// ---------------------------------------------------------------------------

export const CreateSessionRequest = Schema.Struct({
  modalities: Schema.optionalKey(Schema.NonEmptyArray(Modality)),
  orientation: Schema.optionalKey(VideoOrientation),
  personaId: Schema.optionalKey(Schema.String),
  prompt: Schema.optionalKey(Schema.String),
  refImageAssetId: Schema.optionalKey(Schema.String),
  refAudioAssetId: Schema.optionalKey(Schema.String),
  refImageUrl: Schema.optionalKey(Schema.String),
  refAudioUrl: Schema.optionalKey(Schema.String),
  video: Schema.optionalKey(VideoStartConfig),
  audio: Schema.optionalKey(AudioStartConfig),
  providerOverride: Schema.optionalKey(ProviderName),
  preferredRegions: Schema.optionalKey(Schema.Array(Schema.String)),
});
export type CreateSessionRequest = typeof CreateSessionRequest.Type;

export const SessionConnectionInfo = Schema.Struct({
  mode: SessionConnectionMode,
  signalingUrl: Schema.String,
  httpUrl: Schema.NullOr(Schema.String),
  iceServers: Schema.Array(IceServerConfig),
  iceServersExpiresAt: Schema.NullOr(Schema.String),
  token: Schema.NullOr(Schema.String),
  tokenExpiresAt: Schema.NullOr(Schema.String),
});
export type SessionConnectionInfo = typeof SessionConnectionInfo.Type;

export const SessionInitialConfig = Schema.Struct({
  prompt: Schema.NullOr(Schema.String),
  refImageUrl: Schema.NullOr(Schema.String),
  refAudioUrl: Schema.NullOr(Schema.String),
  video: Schema.NullOr(VideoStartConfig),
  audio: Schema.NullOr(AudioStartConfig),
});
export type SessionInitialConfig = typeof SessionInitialConfig.Type;

export const SessionDetailResponse = Schema.Struct({
  id: Schema.String,
  userId: Schema.String,
  personaId: Schema.NullOr(Schema.String),
  status: OrchestratedSessionStatus,
  modalities: Schema.Array(Modality),
  provider: ProviderName,
  gpuType: Schema.String,
  image: Schema.String,
  hourlyRateUsd: Schema.NullOr(Schema.Finite),
  idleTimeoutS: Schema.Int,
  disconnectTimeoutS: Schema.Int,
  maxDurationS: Schema.Int,
  failureReason: Schema.NullOr(Schema.String),
  activeSeconds: Schema.Int,
  estimatedCostUsd: Schema.Finite,
  readyAt: Schema.NullOr(Schema.String),
  connectedAt: Schema.NullOr(Schema.String),
  disconnectedAt: Schema.NullOr(Schema.String),
  endedAt: Schema.NullOr(Schema.String),
  createdAt: Schema.String,
  updatedAt: Schema.String,
  connection: SessionConnectionInfo,
  initialConfig: SessionInitialConfig,
});
export type SessionDetailResponse = typeof SessionDetailResponse.Type;

export const SessionListResponse = Schema.Struct({
  sessions: Schema.Array(SessionDetailResponse),
});
export type SessionListResponse = typeof SessionListResponse.Type;

export const SessionTokenRequest = Schema.Struct({
  modalities: Schema.optionalKey(Schema.NonEmptyArray(Modality)),
  ttlSeconds: Schema.optionalKey(Schema.Int),
});
export type SessionTokenRequest = typeof SessionTokenRequest.Type;

export const SessionTokenResponse = Schema.Struct({
  token: Schema.String,
  expiresAt: Schema.String,
  instanceId: Schema.String,
  modalities: Schema.Array(Modality),
});
export type SessionTokenResponse = typeof SessionTokenResponse.Type;

export const HotSwapConfigRequest = Schema.Struct({
  personaId: Schema.optionalKey(Schema.String),
  prompt: Schema.optionalKey(Schema.NullOr(Schema.String)),
  refImageAssetId: Schema.optionalKey(Schema.String),
  refAudioAssetId: Schema.optionalKey(Schema.String),
  refImageUrl: Schema.optionalKey(Schema.NullOr(Schema.String)),
  refImageBase64: Schema.optionalKey(Schema.NullOr(Schema.String)),
  clearRefImage: Schema.optionalKey(Schema.Boolean),
  refAudioUrl: Schema.optionalKey(Schema.NullOr(Schema.String)),
  refAudioBase64: Schema.optionalKey(Schema.NullOr(Schema.String)),
  video: Schema.optionalKey(Schema.NullOr(VideoStartConfig)),
  audio: Schema.optionalKey(Schema.NullOr(AudioStartConfig)),
});
export type HotSwapConfigRequest = typeof HotSwapConfigRequest.Type;

export const SessionWebRtcOfferRequest = Schema.Struct({
  sdp: Schema.String,
  type: Schema.optionalKey(Schema.Literal("offer")),
  config: Schema.optionalKey(HotSwapConfigRequest),
});
export type SessionWebRtcOfferRequest = typeof SessionWebRtcOfferRequest.Type;

export const SessionWebRtcIceRestartRequest = Schema.Struct({
  peer_id: Schema.String,
  sdp: Schema.String,
  type: Schema.optionalKey(Schema.Literal("offer")),
});
export type SessionWebRtcIceRestartRequest = typeof SessionWebRtcIceRestartRequest.Type;

export const SessionIceServersResponse = Schema.Struct({
  iceServers: Schema.Array(IceServerConfig),
  expiresAt: Schema.String,
});
export type SessionIceServersResponse = typeof SessionIceServersResponse.Type;

// ---------------------------------------------------------------------------
// Usage
// ---------------------------------------------------------------------------

export const UsageBucket = Schema.Struct({
  sessions: Schema.Int,
  activeSeconds: Schema.Int,
  estimatedCostUsd: Schema.Finite,
});
export type UsageBucket = typeof UsageBucket.Type;

export const UsageSummaryResponse = Schema.Struct({
  totalSessions: Schema.Int,
  activeSessionCount: Schema.Int,
  totalActiveSeconds: Schema.Int,
  totalEstimatedCostUsd: Schema.Finite,
  byProvider: Schema.Record(Schema.String, UsageBucket),
  byModality: Schema.Record(Schema.String, UsageBucket),
});
export type UsageSummaryResponse = typeof UsageSummaryResponse.Type;

// ---------------------------------------------------------------------------
// Offline Video/Voice Inference Jobs
// ---------------------------------------------------------------------------

export const CreateOfflineJobRequest = Schema.Struct({
  mode: OfflineJobMode,
  personaId: Schema.optionalKey(Schema.NullOr(Schema.String)),
  prompt: Schema.optionalKey(Schema.NullOr(Schema.String)),
  sourceFilename: Schema.NonEmptyString,
  sourceMimeType: Schema.NonEmptyString,
  sourceByteSize: Schema.optionalKey(Schema.NullOr(Schema.Int)),
});
export type CreateOfflineJobRequest = typeof CreateOfflineJobRequest.Type;

export const OfflineJobResponse = Schema.Struct({
  id: Schema.String,
  userId: Schema.String,
  personaId: Schema.NullOr(Schema.String),
  personaName: Schema.NullOr(Schema.String),
  mode: OfflineJobMode,
  status: OfflineJobStatus,
  stage: OfflineJobStage,
  prompt: Schema.NullOr(Schema.String),
  orientation: Schema.NullOr(VideoOrientation),
  sourceFilename: Schema.String,
  sourceMimeType: Schema.String,
  sourceByteSize: Schema.NullOr(Schema.Int),
  sourceUrl: Schema.NullOr(Schema.String),
  outputUrl: Schema.NullOr(Schema.String),
  outputByteSize: Schema.NullOr(Schema.Int),
  durationS: Schema.NullOr(Schema.Finite),
  progressPct: Schema.Int,
  completedChunks: Schema.Int,
  totalChunks: Schema.Int,
  errorMessage: Schema.NullOr(Schema.String),
  workerId: Schema.NullOr(Schema.String),
  startedAt: Schema.NullOr(Schema.String),
  completedAt: Schema.NullOr(Schema.String),
  createdAt: Schema.String,
  updatedAt: Schema.String,
});
export type OfflineJobResponse = typeof OfflineJobResponse.Type;

export const CreateOfflineJobResponse = Schema.Struct({
  job: OfflineJobResponse,
  uploadUrl: Schema.String,
  uploadHeaders: Schema.Record(Schema.String, Schema.String),
});
export type CreateOfflineJobResponse = typeof CreateOfflineJobResponse.Type;

export const OfflineWorkerSummary = Schema.Struct({
  enabled: Schema.Boolean,
  status: Schema.Literals(["idle", "starting", "running", "stopping"]),
  accelerator: Schema.String,
  idleTimeoutS: Schema.Int,
  lastError: Schema.NullOr(Schema.String),
});
export type OfflineWorkerSummary = typeof OfflineWorkerSummary.Type;

export const OfflineJobListResponse = Schema.Struct({
  jobs: Schema.Array(OfflineJobResponse),
  worker: Schema.optionalKey(OfflineWorkerSummary),
});
export type OfflineJobListResponse = typeof OfflineJobListResponse.Type;
