import assert from "node:assert/strict";
import { describe, test } from "node:test";

import { defaultOrchestratorConfig } from "../../src/orchestrator/config.ts";
import { buildEngineEnv, resolveHardwareProfile } from "../../src/orchestrator/sizing.ts";

describe("Hardware sizing and engine env generation", () => {
  test("uses single unified engine image while sizing RTX PRO 6000 for 720p video and smaller Ampere GPUs for voice", () => {
    const voiceStd = resolveHardwareProfile({
      modalities: ["voice"],
      quality: "standard",
      config: defaultOrchestratorConfig,
    });
    assert.equal(voiceStd.image, "metamorph-engine:latest");
    assert.equal(voiceStd.enableVoice, true);
    assert.equal(voiceStd.enableVideo, false);
    assert.equal(voiceStd.gpuName, undefined);
    assert.equal(voiceStd.gpuNames, undefined);
    assert.equal(voiceStd.minVramGb, 4);
    assert.equal(voiceStd.maxVramGb, 24);
    assert.equal(voiceStd.minComputeCap, 800);

    const videoStd = resolveHardwareProfile({
      modalities: ["video"],
      quality: "standard",
      config: defaultOrchestratorConfig,
    });
    assert.equal(videoStd.image, "metamorph-engine:latest");
    assert.equal(videoStd.gpuName, "RTX PRO 6000");
    assert.deepEqual(videoStd.gpuNames, [
      "RTX PRO 6000 WS",
      "RTX PRO 6000 S",
      "RTX PRO 6000 Max-Q",
      "RTX PRO 6000",
    ]);
    assert.equal(videoStd.minVramGb, 96);
    assert.equal(videoStd.minComputeCap, 1200);
    assert.equal(videoStd.maxVramGb, undefined);
    assert.equal(videoStd.diskGb, 70);
    assert.equal(videoStd.videoWidth, 1248);
    assert.equal(videoStd.videoHeight, 720);
    assert.equal(videoStd.videoOutputWidth, 1280);
    assert.equal(videoStd.videoOutputHeight, 720);
    assert.equal(videoStd.videoFps, 16);
    assert.equal(videoStd.enableVoice, false);
    assert.equal(videoStd.enableVideo, true);
    assert.ok(videoStd.minVramGb > voiceStd.minVramGb);
    assert.ok(videoStd.diskGb > voiceStd.diskGb);

    const dualHighDefault = resolveHardwareProfile({
      modalities: ["voice", "video"],
      quality: "high",
      config: defaultOrchestratorConfig,
    });
    assert.equal(dualHighDefault.image, "metamorph-engine:latest");
    assert.equal(dualHighDefault.gpuName, "RTX PRO 6000");
    assert.deepEqual(dualHighDefault.gpuNames, videoStd.gpuNames);
    assert.equal(dualHighDefault.minVramGb, 96);
    assert.equal(dualHighDefault.minComputeCap, 1200);
    assert.equal(dualHighDefault.videoWidth, 1248);
    assert.equal(dualHighDefault.videoHeight, 720);
    assert.equal(dualHighDefault.videoFps, 16);
    assert.equal(dualHighDefault.enableVoice, true);
    assert.equal(dualHighDefault.enableVideo, true);

    const dualHighOverride = resolveHardwareProfile({
      modalities: ["voice", "video"],
      quality: "high",
      config: defaultOrchestratorConfig,
      gpuTypeOverride: "H100 SXM",
    });
    assert.equal(dualHighOverride.image, "metamorph-engine:latest");
    assert.equal(dualHighOverride.gpuName, "H100 SXM");
    assert.equal(dualHighOverride.gpuNames, undefined);
    assert.equal(dualHighOverride.minVramGb, 32);
    assert.equal(dualHighOverride.minComputeCap, 890);
  });

  test("populates JWKS-only ENGINE_* environment variables isolated per modality", () => {
    const hw = resolveHardwareProfile({
      modalities: ["video"],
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
    });

    assert.equal(env["ENGINE_INSTANCE_ID"], "inst-123");
    assert.equal(env["ENGINE_USER_ID"], "user-456");
    assert.equal(env["ENGINE_JWT_AUDIENCE"], "inst-123");
    assert.equal(
      env["ENGINE_JWT_JWKS_URL"],
      "https://api.example.com/.well-known/engine-jwks.json",
    );
    assert.equal(env["ENGINE_JWT_PUBLIC_KEY"], undefined);
    assert.equal(env["ENGINE_ENABLE_VOICE"], "false");
    assert.equal(env["ENGINE_ENABLE_VIDEO"], "true");
    assert.equal(env["ENGINE_VIDEO_WIDTH"], String(hw.videoWidth));
    assert.equal(env["ENGINE_VIDEO_HEIGHT"], String(hw.videoHeight));
    assert.equal(env["ENGINE_VIDEO_COMPILE_MODE"], "default");
    assert.equal(env["ENGINE_LIFECYCLE_WEBHOOK_SECRET"], "sec-789");
    assert.equal(env["ENGINE_INITIAL_PROMPT"], "cyberpunk neon jacket");
    assert.equal(env["ENGINE_INITIAL_REF_IMAGE_URL"], "https://cdn.example.com/img.png");
    assert.equal(env["ENGINE_INITIAL_REF_AUDIO_URL"], undefined);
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
      initialPrompt: "ignored on voice",
      initialRefImageUrl: "https://cdn.example.com/ignored.png",
      initialRefAudioUrl: "https://cdn.example.com/voice.wav",
    });
    assert.equal(voiceEnv["ENGINE_VIDEO_COMPILE_MODE"], undefined);
    assert.equal(voiceEnv["ENGINE_VIDEO_WIDTH"], undefined);
    assert.equal(voiceEnv["ENGINE_INITIAL_PROMPT"], undefined);
    assert.equal(voiceEnv["ENGINE_INITIAL_REF_IMAGE_URL"], undefined);
    assert.equal(voiceEnv["ENGINE_INITIAL_REF_AUDIO_URL"], "https://cdn.example.com/voice.wav");
    assert.equal(voiceEnv["HF_TOKEN"], undefined);
  });

  test("flips native 720p inference and output dimensions for portrait orientation", () => {
    const landscapeHw = resolveHardwareProfile({
      modalities: ["voice", "video"],
      quality: "standard",
      orientation: "landscape",
      config: defaultOrchestratorConfig,
    });
    assert.equal(landscapeHw.videoWidth, 1248);
    assert.equal(landscapeHw.videoHeight, 720);
    assert.equal(landscapeHw.videoOutputWidth, 1280);
    assert.equal(landscapeHw.videoOutputHeight, 720);
    assert.equal(landscapeHw.videoFps, 16);

    const portraitHw = resolveHardwareProfile({
      modalities: ["voice", "video"],
      quality: "standard",
      orientation: "portrait",
      config: defaultOrchestratorConfig,
    });
    assert.equal(portraitHw.videoWidth, 720);
    assert.equal(portraitHw.videoHeight, 1248);
    assert.equal(portraitHw.videoOutputWidth, 720);
    assert.equal(portraitHw.videoOutputHeight, 1280);
    assert.equal(portraitHw.videoFps, 16);

    const portraitEnv = buildEngineEnv({
      instanceId: "inst-portrait",
      userId: "user-1",
      hardware: portraitHw,
      config: defaultOrchestratorConfig,
      idleTimeoutS: 120,
      disconnectTimeoutS: 30,
    });
    assert.equal(portraitEnv["ENGINE_VIDEO_WIDTH"], "720");
    assert.equal(portraitEnv["ENGINE_VIDEO_HEIGHT"], "1248");
    assert.equal(portraitEnv["ENGINE_VIDEO_OUTPUT_WIDTH"], "720");
    assert.equal(portraitEnv["ENGINE_VIDEO_OUTPUT_HEIGHT"], "1280");
    assert.equal(portraitEnv["ENGINE_VIDEO_FPS"], "16");
  });

  test("omits user-specific env vars when building poolable container env", () => {
    const hw = resolveHardwareProfile({
      modalities: ["voice", "video"],
      quality: "standard",
      config: defaultOrchestratorConfig,
    });
    const env = buildEngineEnv({
      instanceId: "slot-pool-1",
      userId: "user-secret",
      hardware: hw,
      webhookUrl: "https://api.example.com/internal/webhooks/engine/slot-pool-1",
      webhookSecret: "sec-pool",
      config: defaultOrchestratorConfig,
      idleTimeoutS: 120,
      disconnectTimeoutS: 30,
      initialPrompt: "private user prompt",
      initialRefImageUrl: "https://cdn.example.com/private.png",
      initialRefAudioUrl: "https://cdn.example.com/private.wav",
      poolable: true,
    });
    assert.equal(env["ENGINE_INSTANCE_ID"], "slot-pool-1");
    assert.equal(env["ENGINE_JWT_AUDIENCE"], "slot-pool-1");
    assert.equal(env["ENGINE_USER_ID"], undefined);
    assert.equal(env["ENGINE_INITIAL_PROMPT"], undefined);
    assert.equal(env["ENGINE_INITIAL_REF_IMAGE_URL"], undefined);
    assert.equal(env["ENGINE_INITIAL_REF_AUDIO_URL"], undefined);
    assert.equal(env["ENGINE_VIDEO_WIDTH"], String(hw.videoWidth));
  });
});
