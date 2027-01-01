import assert from "node:assert/strict";
import { describe, test } from "node:test";

import { defaultOrchestratorConfig } from "../../src/orchestrator/config.ts";
import { buildEngineEnv, resolveHardwareProfile } from "../../src/orchestrator/sizing.ts";

describe("Hardware sizing and engine env generation", () => {
  test("uses single unified engine image while sizing RTX PRO 6000 for 720p video and smaller Ampere GPUs for voice", () => {
    const voiceOnly = resolveHardwareProfile({
      modalities: ["voice"],
      config: defaultOrchestratorConfig,
    });
    assert.equal(voiceOnly.image, "metamorph-engine:latest");
    assert.equal(voiceOnly.enableVoice, true);
    assert.equal(voiceOnly.enableVideo, false);
    assert.equal(voiceOnly.gpuName, undefined);
    assert.equal(voiceOnly.gpuNames, undefined);
    assert.equal(voiceOnly.minVramGb, 4);
    assert.equal(voiceOnly.maxVramGb, 24);
    assert.equal(voiceOnly.minComputeCap, 800);

    const videoOnly = resolveHardwareProfile({
      modalities: ["video"],
      config: defaultOrchestratorConfig,
    });
    assert.equal(videoOnly.image, "metamorph-engine:latest");
    assert.equal(videoOnly.gpuName, "RTX PRO 6000");
    assert.deepEqual(videoOnly.gpuNames, [
      "RTX PRO 6000 WS",
      "RTX PRO 6000 S",
      "RTX PRO 6000 Max-Q",
      "RTX PRO 6000",
    ]);
    assert.equal(videoOnly.minVramGb, 96);
    assert.equal(videoOnly.minComputeCap, 1200);
    assert.equal(videoOnly.maxVramGb, undefined);
    assert.equal(videoOnly.diskGb, 70);
    assert.equal(videoOnly.videoOrientation, "landscape");
    assert.equal(videoOnly.videoWidth, 1248);
    assert.equal(videoOnly.videoHeight, 720);
    assert.equal(videoOnly.videoFps, 16);
    assert.equal(videoOnly.enableVoice, false);
    assert.equal(videoOnly.enableVideo, true);
    assert.ok(videoOnly.minVramGb > voiceOnly.minVramGb);
    assert.ok(videoOnly.diskGb > voiceOnly.diskGb);

    const dualDefault = resolveHardwareProfile({
      modalities: ["voice", "video"],
      config: defaultOrchestratorConfig,
    });
    assert.equal(dualDefault.image, "metamorph-engine:latest");
    assert.equal(dualDefault.gpuName, "RTX PRO 6000");
    assert.deepEqual(dualDefault.gpuNames, videoOnly.gpuNames);
    assert.equal(dualDefault.minVramGb, 96);
    assert.equal(dualDefault.minComputeCap, 1200);
    assert.equal(dualDefault.videoWidth, 1248);
    assert.equal(dualDefault.videoHeight, 720);
    assert.equal(dualDefault.videoFps, 16);
    assert.equal(dualDefault.enableVoice, true);
    assert.equal(dualDefault.enableVideo, true);
  });

  test("populates JWKS-only ENGINE_* environment variables isolated per modality", () => {
    const hw = resolveHardwareProfile({
      modalities: ["video"],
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
    assert.equal(env["ENGINE_VIDEO_ORIENTATION"], "landscape");
    assert.equal(env["ENGINE_VIDEO_WIDTH"], undefined);
    assert.equal(env["ENGINE_VIDEO_HEIGHT"], undefined);
    assert.equal(env["ENGINE_VIDEO_FPS"], undefined);
    assert.equal(env["ENGINE_VIDEO_COMPILE_MODE"], undefined);
    assert.equal(env["ENGINE_LIFECYCLE_WEBHOOK_SECRET"], "sec-789");
    assert.equal(env["ENGINE_INITIAL_PROMPT"], "cyberpunk neon jacket");
    assert.equal(env["ENGINE_INITIAL_REF_IMAGE_URL"], "https://cdn.example.com/img.png");
    assert.equal(env["ENGINE_INITIAL_REF_AUDIO_URL"], undefined);
    assert.equal(env["HF_TOKEN"], "hf_test_token_123");

    const voiceOnlyHw = resolveHardwareProfile({
      modalities: ["voice"],
      config: defaultOrchestratorConfig,
    });
    const voiceEnv = buildEngineEnv({
      instanceId: "inst-voice",
      userId: "user-456",
      hardware: voiceOnlyHw,
      config: defaultOrchestratorConfig,
      idleTimeoutS: 120,
      disconnectTimeoutS: 30,
      initialPrompt: "ignored on voice",
      initialRefImageUrl: "https://cdn.example.com/ignored.png",
      initialRefAudioUrl: "https://cdn.example.com/voice.wav",
    });
    assert.equal(voiceEnv["ENGINE_VIDEO_ORIENTATION"], undefined);
    assert.equal(voiceEnv["ENGINE_INITIAL_PROMPT"], undefined);
    assert.equal(voiceEnv["ENGINE_INITIAL_REF_IMAGE_URL"], undefined);
    assert.equal(voiceEnv["ENGINE_INITIAL_REF_AUDIO_URL"], "https://cdn.example.com/voice.wav");
    assert.equal(voiceEnv["HF_TOKEN"], undefined);
  });

  test("flips native 720p dimensions for portrait orientation and passes ENGINE_VIDEO_ORIENTATION", () => {
    const landscapeHw = resolveHardwareProfile({
      modalities: ["voice", "video"],
      orientation: "landscape",
      config: defaultOrchestratorConfig,
    });
    assert.equal(landscapeHw.videoOrientation, "landscape");
    assert.equal(landscapeHw.videoWidth, 1248);
    assert.equal(landscapeHw.videoHeight, 720);
    assert.equal(landscapeHw.videoFps, 16);

    const portraitHw = resolveHardwareProfile({
      modalities: ["voice", "video"],
      orientation: "portrait",
      config: defaultOrchestratorConfig,
    });
    assert.equal(portraitHw.videoOrientation, "portrait");
    assert.equal(portraitHw.videoWidth, 720);
    assert.equal(portraitHw.videoHeight, 1248);
    assert.equal(portraitHw.videoFps, 16);

    const portraitEnv = buildEngineEnv({
      instanceId: "inst-portrait",
      userId: "user-1",
      hardware: portraitHw,
      config: defaultOrchestratorConfig,
      idleTimeoutS: 120,
      disconnectTimeoutS: 30,
    });
    assert.equal(portraitEnv["ENGINE_VIDEO_ORIENTATION"], "portrait");
  });

  test("omits user-specific env vars when building poolable container env", () => {
    const hw = resolveHardwareProfile({
      modalities: ["voice", "video"],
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
    assert.equal(env["ENGINE_VIDEO_ORIENTATION"], "landscape");
  });
});
