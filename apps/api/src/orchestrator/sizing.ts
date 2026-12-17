import type { Modality, QualityTier, VideoOrientation } from "@metamorph/shared";

import type { OrchestratorConfigShape } from "./config.ts";

export interface HardwareSpec {
  readonly imageTarget: "voice" | "full";
  readonly image: string;
  readonly minVramGb: number;
  readonly maxVramGb?: number | undefined;
  readonly minComputeCap: number;
  readonly minCudaVersion: string;
  readonly diskGb: number;
  readonly gpuName?: string | undefined;
  readonly videoWidth: number;
  readonly videoHeight: number;
  readonly videoOutputWidth: number;
  readonly videoOutputHeight: number;
  readonly videoFps: number;
  readonly enableVoice: boolean;
  readonly enableVideo: boolean;
}

export interface ResolveHardwareInput {
  readonly modalities: ReadonlyArray<Modality>;
  readonly quality: QualityTier;
  readonly orientation?: VideoOrientation | undefined;
  readonly config: OrchestratorConfigShape;
  readonly gpuTypeOverride?: string | undefined;
  readonly imageOverride?: string | undefined;
}

/** Maps requested modalities and quality tier to container target, GPU requirements, and defaults. */
export function resolveHardwareProfile(input: ResolveHardwareInput): HardwareSpec {
  const enableVoice = input.modalities.includes("voice");
  const enableVideo = input.modalities.includes("video");

  const isHigh = input.quality === "high";
  const isPortrait = input.orientation === "portrait";
  const baseW = isHigh ? 1248 : 840;
  const baseH = isHigh ? 720 : 480;
  const videoWidth = isPortrait ? baseH : baseW;
  const videoHeight = isPortrait ? baseW : baseH;
  const videoOutputWidth = isPortrait ? 720 : 1280;
  const videoOutputHeight = isPortrait ? 1280 : 720;
  const videoFps = 24;

  let imageTarget: "voice" | "full" = "full";
  let minVramGb = 32;
  let maxVramGb: number | undefined;
  let minComputeCap = 890;
  let diskGb = 60;
  let gpuName: string | undefined;

  if (!enableVideo) {
    imageTarget = "voice";
    minVramGb = 4;
    maxVramGb = input.gpuTypeOverride ? undefined : 24;
    minComputeCap = 800;
    diskGb = 15;
  } else {
    imageTarget = "full";
    minVramGb = 32;
    minComputeCap = 890;
    diskGb = 70;
    gpuName = "RTX 5090";
  }

  if (input.gpuTypeOverride) {
    gpuName = input.gpuTypeOverride;
  }

  const tag = imageTarget === "voice" ? input.config.imageTagVoice : input.config.imageTagFull;
  const image = input.imageOverride ?? `${input.config.imageRepo}:${tag}`;

  return {
    imageTarget,
    image,
    minVramGb,
    maxVramGb,
    minComputeCap,
    minCudaVersion: "12.8",
    diskGb,
    gpuName,
    videoWidth,
    videoHeight,
    videoOutputWidth,
    videoOutputHeight,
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
  /**
   * When true, omits user-specific env vars (`ENGINE_USER_ID`, `ENGINE_INITIAL_*`) so the
   * container can be stopped and safely reused by a subsequent session without leaking prior
   * user identity or reference assets.
   */
  readonly poolable?: boolean | undefined;
}

/** Builds the `ENGINE_*` environment variables required by Python inference engines. */
export function buildEngineEnv(input: BuildEngineEnvInput): Record<string, string> {
  const poolable = input.poolable === true;
  const env: Record<string, string> = {
    ENGINE_HOST: "0.0.0.0",
    ENGINE_PORT: "8000",
    ENGINE_INSTANCE_ID: input.instanceId,
    ENGINE_JWT_AUDIENCE: input.instanceId,
    ENGINE_ENABLE_VOICE: String(input.hardware.enableVoice),
    ENGINE_ENABLE_VIDEO: String(input.hardware.enableVideo),
    ENGINE_STARTUP_IDLE_TIMEOUT_S: String(input.idleTimeoutS),
    ENGINE_DISCONNECT_TIMEOUT_S: String(input.disconnectTimeoutS),
  };

  if (!poolable) {
    env["ENGINE_USER_ID"] = input.userId;
  }

  if (input.hardware.enableVideo) {
    env["ENGINE_VIDEO_WIDTH"] = String(input.hardware.videoWidth);
    env["ENGINE_VIDEO_HEIGHT"] = String(input.hardware.videoHeight);
    env["ENGINE_VIDEO_OUTPUT_WIDTH"] = String(input.hardware.videoOutputWidth);
    env["ENGINE_VIDEO_OUTPUT_HEIGHT"] = String(input.hardware.videoOutputHeight);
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
  if (!poolable && input.initialPrompt && input.hardware.enableVideo) {
    env["ENGINE_INITIAL_PROMPT"] = input.initialPrompt;
  }
  if (!poolable && input.initialRefImageUrl && input.hardware.enableVideo) {
    env["ENGINE_INITIAL_REF_IMAGE_URL"] = input.initialRefImageUrl;
  }
  if (!poolable && input.initialRefAudioUrl && input.hardware.enableVoice) {
    env["ENGINE_INITIAL_REF_AUDIO_URL"] = input.initialRefAudioUrl;
  }

  return env;
}
