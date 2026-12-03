import assert from "node:assert/strict";
import { describe, test } from "node:test";

import { defaultOrchestratorConfig } from "../src/config.ts";
import {
  DEFAULT_VOICE_SUPPORTED_GPUS,
  buildEngineEnv,
  resolveHardwareProfile,
} from "../src/sizing.ts";

describe("Hardware sizing and engine env generation", () => {
  test("selects :voice target, >=8GB VRAM, 6GB disk, and supported GPU allowlist for voice-only profile", () => {
    const hw = resolveHardwareProfile({
      modalities: ["voice"],
      quality: "standard",
      config: defaultOrchestratorConfig,
    });
    assert.equal(hw.imageTarget, "voice");
    assert.equal(hw.image, "metamorph-engine:voice");
    assert.equal(hw.minVramGb, 8);
    assert.equal(hw.diskGb, 6);
    assert.equal(hw.minCudaVersion, "12.8");
    assert.equal(hw.enableVoice, true);
    assert.equal(hw.enableVideo, false);
    assert.equal(hw.gpuName, undefined);
    assert.deepEqual(hw.allowedGpuNames, DEFAULT_VOICE_SUPPORTED_GPUS);

    const overridden = resolveHardwareProfile({
      modalities: ["voice"],
      quality: "standard",
      config: defaultOrchestratorConfig,
      gpuTypeOverride: "RTX 4090",
    });
    assert.equal(overridden.gpuName, "RTX 4090");
    assert.equal(overridden.allowedGpuNames, undefined);
  });

  test("selects :full target, RTX 5090, 32GB min VRAM, and 60GB disk for video and dual-modality profiles", () => {
    const videoStd = resolveHardwareProfile({
      modalities: ["video"],
      quality: "standard",
      config: defaultOrchestratorConfig,
    });
    assert.equal(videoStd.imageTarget, "full");
    assert.equal(videoStd.minVramGb, 32);
    assert.equal(videoStd.diskGb, 60);
    assert.equal(videoStd.gpuName, "RTX 5090");
    assert.equal(videoStd.allowedGpuNames, undefined);
    assert.equal(videoStd.videoWidth, 840);
    assert.equal(videoStd.videoHeight, 480);

    const videoHigh = resolveHardwareProfile({
      modalities: ["video"],
      quality: "high",
      config: defaultOrchestratorConfig,
    });
    assert.equal(videoHigh.minVramGb, 32);
    assert.equal(videoHigh.diskGb, 60);
    assert.equal(videoHigh.gpuName, "RTX 5090");
    assert.equal(videoHigh.allowedGpuNames, undefined);
    assert.equal(videoHigh.videoWidth, 1248);
    assert.equal(videoHigh.videoHeight, 720);

    const dualStd = resolveHardwareProfile({
      modalities: ["voice", "video"],
      quality: "standard",
      config: defaultOrchestratorConfig,
    });
    assert.equal(dualStd.imageTarget, "full");
    assert.equal(dualStd.minVramGb, 32);
    assert.equal(dualStd.diskGb, 60);
    assert.equal(dualStd.gpuName, "RTX 5090");
    assert.equal(dualStd.allowedGpuNames, undefined);
    assert.equal(dualStd.enableVoice, true);
    assert.equal(dualStd.enableVideo, true);
  });

  test("populates JWKS-only ENGINE_* environment variables and compile cache URL", () => {
    const hw = resolveHardwareProfile({
      modalities: ["voice", "video"],
      quality: "high",
      config: {
        ...defaultOrchestratorConfig,
        jwtIssuer: "https://api.example.com",
        jwtJwksUrl: "https://api.example.com/.well-known/engine-jwks.json",
      },
    });

    const env = buildEngineEnv({
      instanceId: "inst-123",
      userId: "user-456",
      hardware: hw,
      webhookUrl: "https://api.example.com/internal/webhooks/engine/inst-123",
      webhookSecret: "sec-789",
      config: {
        ...defaultOrchestratorConfig,
        jwtIssuer: "https://api.example.com",
        jwtJwksUrl: "https://api.example.com/.well-known/engine-jwks.json",
        hfToken: "hf_test_token_123",
        videoCompileMode: "default",
      },
      idleTimeoutS: 120,
      disconnectTimeoutS: 30,
      initialPrompt: "cyberpunk neon jacket",
      initialRefImageUrl: "https://cdn.example.com/img.png",
      initialRefAudioUrl: "https://cdn.example.com/voice.wav",
      compileCacheUrl: "https://s3.example.com/cache.tar.zst?sig=abc",
    });

    assert.equal(env["ENGINE_INSTANCE_ID"], "inst-123");
    assert.equal(env["ENGINE_USER_ID"], "user-456");
    assert.equal(env["ENGINE_JWT_AUDIENCE"], "inst-123");
    assert.equal(
      env["ENGINE_JWT_JWKS_URL"],
      "https://api.example.com/.well-known/engine-jwks.json",
    );
    assert.equal(env["ENGINE_JWT_PUBLIC_KEY"], undefined);
    assert.equal(env["ENGINE_ENABLE_VOICE"], undefined);
    assert.equal(env["ENGINE_ENABLE_VIDEO"], undefined);
    assert.equal(env["AUTO_DOWNLOAD_MODELS"], undefined);
    assert.equal(env["MODEL_VOLUME_DIR"], undefined);
    assert.equal(env["ENGINE_VIDEO_WIDTH"], "1248");
    assert.equal(env["ENGINE_VIDEO_HEIGHT"], "720");
    assert.equal(env["ENGINE_VIDEO_COMPILE_MODE"], "default");
    assert.equal(
      env["ENGINE_VIDEO_COMPILE_CACHE_URL"],
      "https://s3.example.com/cache.tar.zst?sig=abc",
    );
    assert.equal(env["ENGINE_LIFECYCLE_WEBHOOK_SECRET"], "sec-789");
    assert.equal(env["ENGINE_INITIAL_PROMPT"], "cyberpunk neon jacket");
    assert.equal(env["HF_TOKEN"], "hf_test_token_123");

    const voiceOnlyHw = resolveHardwareProfile({
      modalities: ["voice"],
      quality: "standard",
      config: defaultOrchestratorConfig,
    });
    const voiceEnv = buildEngineEnv({
      instanceId: "inst-voice",
      userId: "user-456",
      hardware: voiceOnlyHw,
      config: { ...defaultOrchestratorConfig, videoCompileMode: "default" },
      idleTimeoutS: 120,
      disconnectTimeoutS: 30,
      compileCacheUrl: "https://s3.example.com/ignored.tar.zst",
    });
    assert.equal(voiceEnv["ENGINE_VIDEO_COMPILE_MODE"], undefined);
    assert.equal(voiceEnv["ENGINE_VIDEO_COMPILE_CACHE_URL"], undefined);
    assert.equal(voiceEnv["HF_TOKEN"], undefined);
  });
});
