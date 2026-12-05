import type { Modality, QualityTier } from "@metamorph/shared";

import type { OrchestratorConfigShape } from "./config.ts";

export interface HardwareSpec {
  readonly imageTarget: "voice" | "video";
  readonly image: string;
  readonly minVramGb: number;
  readonly minCudaVersion: string;
  readonly diskGb: number;
  readonly gpuName?: string | undefined;
  readonly videoWidth: number;
  readonly videoHeight: number;
  readonly videoFps: number;
  readonly enableVoice: boolean;
  readonly enableVideo: boolean;
}

export interface ResolveHardwareInput {
  readonly modality: Modality;
  readonly quality: QualityTier;
  readonly config: OrchestratorConfigShape;
  readonly gpuTypeOverride?: string | undefined;
  readonly imageOverride?: string | undefined;
}

/** Maps a single-modality request and quality tier to container target, GPU requirements, and defaults. */
export function resolveHardwareProfile(input: ResolveHardwareInput): HardwareSpec {
  const enableVoice = input.modality === "voice";
  const enableVideo = input.modality === "video";

  const isHigh = input.quality === "high";
  const videoWidth = isHigh ? 1248 : 840;
  const videoHeight = isHigh ? 720 : 480;
  const videoFps = 24;

  let imageTarget: "voice" | "video" = "video";
  let minVramGb = 32;
  let diskGb = 60;
  let gpuName: string | undefined = "RTX 5090";

  if (enableVoice) {
    imageTarget = "voice";
    minVramGb = 8;
    diskGb = 15;
    gpuName = undefined;
  } else {
    imageTarget = "video";
    minVramGb = isHigh ? 48 : 32;
    diskGb = 60;
  }

  if (input.gpuTypeOverride) {
    gpuName = input.gpuTypeOverride;
  }

  const tag = imageTarget === "voice" ? input.config.imageTagVoice : input.config.imageTagVideo;
  const image = input.imageOverride ?? `${input.config.imageRepo}:${tag}`;

  return {
    imageTarget,
    image,
    minVramGb,
    minCudaVersion: "12.8",
    diskGb,
    gpuName,
    videoWidth,
    videoHeight,
    videoFps,
    enableVoice,
    enableVideo,
  };
}

export interface BuildEngineEnvInput {
  readonly instanceId: string;
  readonly userId: string;
  readonly hardware: HardwareSpec;
  readonly webhookUrl?: string | undefined;
  readonly webhookSecret?: string | undefined;
  readonly config: OrchestratorConfigShape;
  readonly idleTimeoutS: number;
  readonly disconnectTimeoutS: number;
  readonly initialPrompt?: string | undefined;
  readonly initialRefImageUrl?: string | undefined;
  readonly initialRefAudioUrl?: string | undefined;
  readonly compileCacheUrl?: string | undefined;
}

/** Builds the `ENGINE_*` environment variables required by Python inference engines. */
export function buildEngineEnv(input: BuildEngineEnvInput): Record<string, string> {
  const env: Record<string, string> = {
    ENGINE_HOST: "0.0.0.0",
    ENGINE_PORT: "8000",
    ENGINE_INSTANCE_ID: input.instanceId,
    ENGINE_USER_ID: input.userId,
    ENGINE_JWT_AUDIENCE: input.instanceId,
    ENGINE_STARTUP_IDLE_TIMEOUT_S: String(input.idleTimeoutS),
    ENGINE_DISCONNECT_TIMEOUT_S: String(input.disconnectTimeoutS),
  };

  if (input.hardware.enableVideo) {
    env["ENGINE_VIDEO_WIDTH"] = String(input.hardware.videoWidth);
    env["ENGINE_VIDEO_HEIGHT"] = String(input.hardware.videoHeight);
    env["ENGINE_VIDEO_FPS"] = String(input.hardware.videoFps);
  }

  if (input.config.jwtIssuer) {
    env["ENGINE_JWT_ISSUER"] = input.config.jwtIssuer;
  }
  if (input.config.jwtJwksUrl) {
    env["ENGINE_JWT_JWKS_URL"] = input.config.jwtJwksUrl;
  }
  if (input.webhookUrl) {
    env["ENGINE_LIFECYCLE_WEBHOOK_URL"] = input.webhookUrl;
  }
  if (input.webhookSecret) {
    env["ENGINE_LIFECYCLE_WEBHOOK_SECRET"] = input.webhookSecret;
  }
  if (input.config.allowedAssetHosts) {
    env["ENGINE_ALLOWED_ASSET_HOSTS"] = input.config.allowedAssetHosts;
  }
  if (input.config.hfToken && input.hardware.enableVideo) {
    env["HF_TOKEN"] = input.config.hfToken;
  }
  if (input.config.videoCompileMode && input.hardware.enableVideo) {
    env["ENGINE_VIDEO_COMPILE_MODE"] = input.config.videoCompileMode;
  }
  if (input.compileCacheUrl && input.hardware.enableVideo) {
    env["ENGINE_VIDEO_COMPILE_CACHE_URL"] = input.compileCacheUrl;
  } else if (
    input.hardware.enableVideo &&
    input.config.webhookBaseUrl &&
    input.config.prewarmSecret
  ) {
    env["ENGINE_PREWARM_API_URL"] = input.config.webhookBaseUrl;
    env["ENGINE_PREWARM_SECRET"] = input.config.prewarmSecret;
  }
  if (input.initialPrompt && input.hardware.enableVideo) {
    env["ENGINE_INITIAL_PROMPT"] = input.initialPrompt;
  }
  if (input.initialRefImageUrl && input.hardware.enableVideo) {
    env["ENGINE_INITIAL_REF_IMAGE_URL"] = input.initialRefImageUrl;
  }
  if (input.initialRefAudioUrl && input.hardware.enableVoice) {
    env["ENGINE_INITIAL_REF_AUDIO_URL"] = input.initialRefAudioUrl;
  }

  return env;
}
