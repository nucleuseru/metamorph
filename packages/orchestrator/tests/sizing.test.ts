import assert from "node:assert/strict";
import { describe, test } from "node:test";

import { defaultOrchestratorConfig } from "../src/config.ts";
import { buildEngineEnv, resolveHardwareProfile } from "../src/sizing.ts";

describe("Hardware sizing and engine env generation", () => {
  test("selects :voice target, >=8GB VRAM, and no fixed GPU name for voice-only profile", () => {
    const hw = resolveHardwareProfile({
      modality: "voice",
      quality: "standard",
      config: defaultOrchestratorConfig,
    });
    assert.equal(hw.imageTarget, "voice");
    assert.equal(hw.image, "metamorph-engine:voice");
    assert.equal(hw.minVramGb, 8);
    assert.equal(hw.diskGb, 15);
    assert.equal(hw.minCudaVersion, "12.8");
    assert.equal(hw.enableVoice, true);
    assert.equal(hw.enableVideo, false);
    assert.equal(hw.gpuName, undefined);
  });

  test("selects :video target, RTX 5090, and >=60GB disk for video profiles", () => {
    const videoStd = resolveHardwareProfile({
      modality: "video",
      quality: "standard",
      config: defaultOrchestratorConfig,
    });
    assert.equal(videoStd.imageTarget, "video");
    assert.equal(videoStd.image, "metamorph-engine:video");
    assert.equal(videoStd.minVramGb, 32);
    assert.equal(videoStd.diskGb, 60);
    assert.equal(videoStd.gpuName, "RTX 5090");
    assert.equal(videoStd.videoWidth, 840);
    assert.equal(videoStd.videoHeight, 480);
    assert.equal(videoStd.enableVoice, false);
    assert.equal(videoStd.enableVideo, true);

    const videoHigh = resolveHardwareProfile({
      modality: "video",
      quality: "high",
      config: defaultOrchestratorConfig,
    });
    assert.equal(videoHigh.imageTarget, "video");
    assert.equal(videoHigh.minVramGb, 48);
    assert.equal(videoHigh.diskGb, 60);
    assert.equal(videoHigh.gpuName, "RTX 5090");
    assert.equal(videoHigh.videoWidth, 1248);
    assert.equal(videoHigh.videoHeight, 720);
  });

  test("populates JWKS-only ENGINE_* environment variables and compile cache URL per modality", () => {
    const hw = resolveHardwareProfile({
      modality: "video",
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
    assert.equal(env["ENGINE_INITIAL_REF_IMAGE_URL"], "https://cdn.example.com/img.png");
    assert.equal(env["ENGINE_INITIAL_REF_AUDIO_URL"], undefined);
    assert.equal(env["HF_TOKEN"], "hf_test_token_123");

    const voiceOnlyHw = resolveHardwareProfile({
      modality: "voice",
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
      initialPrompt: "ignored on voice",
      initialRefImageUrl: "https://cdn.example.com/ignored.png",
      initialRefAudioUrl: "https://cdn.example.com/voice.wav",
      compileCacheUrl: "https://s3.example.com/ignored.tar.zst",
    });
    assert.equal(voiceEnv["ENGINE_VIDEO_COMPILE_MODE"], undefined);
    assert.equal(voiceEnv["ENGINE_VIDEO_COMPILE_CACHE_URL"], undefined);
    assert.equal(voiceEnv["ENGINE_VIDEO_WIDTH"], undefined);
    assert.equal(voiceEnv["ENGINE_INITIAL_PROMPT"], undefined);
    assert.equal(voiceEnv["ENGINE_INITIAL_REF_IMAGE_URL"], undefined);
    assert.equal(voiceEnv["ENGINE_INITIAL_REF_AUDIO_URL"], "https://cdn.example.com/voice.wav");
    assert.equal(voiceEnv["HF_TOKEN"], undefined);

    const coldCacheEnv = buildEngineEnv({
      instanceId: "inst-cold",
      userId: "user-789",
      hardware: hw,
      config: {
        ...defaultOrchestratorConfig,
        webhookBaseUrl: "https://api.example.com",
        prewarmSecret: "prewarm-sec",
      },
      idleTimeoutS: 120,
      disconnectTimeoutS: 30,
    });
    assert.equal(coldCacheEnv["ENGINE_VIDEO_COMPILE_CACHE_URL"], undefined);
    assert.equal(coldCacheEnv["ENGINE_PREWARM_API_URL"], "https://api.example.com");
    assert.equal(coldCacheEnv["ENGINE_PREWARM_SECRET"], "prewarm-sec");
  });
});
