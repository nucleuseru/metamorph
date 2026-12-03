import type { Modality, QualityTier } from "@metamorph/shared";

import type { OrchestratorConfigShape } from "./config.ts";

export const DEFAULT_VOICE_SUPPORTED_GPUS: ReadonlyArray<string> = [
  "RTX 3060",
  "RTX 3060 Ti",
  "RTX 3070",
  "RTX 3080",
  "RTX 3090",
  "RTX 4060",
  "RTX 4060 Ti",
  "RTX 4070",
  "RTX 4070 SUPER",
  "RTX 4070 Ti",
  "RTX 4080",
  "RTX 4080 SUPER",
  "RTX 4090",
  "RTX 5070",
  "RTX 5080",
  "RTX 5090",
  "L4",
  "A10",
];

export interface HardwareSpec {
  readonly imageTarget: "voice" | "full";
  readonly image: string;
  readonly minVramGb: number;
  readonly minCudaVersion: string;
  readonly diskGb: number;
  readonly gpuName?: string | undefined;
  readonly allowedGpuNames?: ReadonlyArray<string> | undefined;
  readonly videoWidth: number;
  readonly videoHeight: number;
  readonly videoFps: number;
  readonly enableVoice: boolean;
  readonly enableVideo: boolean;
}

export interface ResolveHardwareInput {
  readonly modalities: ReadonlyArray<Modality>;
  readonly quality: QualityTier;
  readonly config: OrchestratorConfigShape;
  readonly gpuTypeOverride?: string | undefined;
  readonly imageOverride?: string | undefined;
}

/** Maps requested modalities and quality tier to container target, GPU requirements, and defaults. */
export function resolveHardwareProfile(input: ResolveHardwareInput): HardwareSpec {
  const enableVoice = input.modalities.includes("voice");
  const enableVideo = input.modalities.includes("video");

  if (!enableVoice && !enableVideo) {
    throw new Error("At least one modality ('voice' or 'video') must be requested.");
  }

  const isHigh = input.quality === "high";
  const videoWidth = isHigh ? 1248 : 840;
  const videoHeight = isHigh ? 720 : 480;
  const videoFps = 24;

  let imageTarget: "voice" | "full" = "full";
  let minVramGb = 32;
  let diskGb = 60;
  let gpuName: string | undefined = "RTX 5090";
  let allowedGpuNames: ReadonlyArray<string> | undefined = undefined;

  if (enableVoice && !enableVideo) {
    imageTarget = "voice";
    minVramGb = 8;
    diskGb = 6;
    gpuName = undefined;
    allowedGpuNames = DEFAULT_VOICE_SUPPORTED_GPUS;
  } else if (enableVideo && !enableVoice) {
    imageTarget = "full";
    minVramGb = 32;
    diskGb = 60;
  } else {
    // Dual modality: voice + video
    imageTarget = "full";
    minVramGb = 32;
    diskGb = 60;
  }

  if (input.gpuTypeOverride) {
    gpuName = input.gpuTypeOverride;
    allowedGpuNames = undefined;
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
    allowedGpuNames,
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
    ENGINE_VIDEO_WIDTH: String(input.hardware.videoWidth),
    ENGINE_VIDEO_HEIGHT: String(input.hardware.videoHeight),
    ENGINE_VIDEO_FPS: String(input.hardware.videoFps),
  };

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
  }
  if (input.initialPrompt) {
    env["ENGINE_INITIAL_PROMPT"] = input.initialPrompt;
  }
  if (input.initialRefImageUrl) {
    env["ENGINE_INITIAL_REF_IMAGE_URL"] = input.initialRefImageUrl;
  }
  if (input.initialRefAudioUrl) {
    env["ENGINE_INITIAL_REF_AUDIO_URL"] = input.initialRefAudioUrl;
  }

  return env;
}
