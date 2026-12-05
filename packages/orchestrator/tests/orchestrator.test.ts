import assert from "node:assert/strict";
import { describe, test } from "node:test";

import { Effect, Layer, Stream } from "effect";
import { Mac, SecureRandom } from "effect/crypto";
import { HttpClient, HttpClientResponse } from "effect/http";

import { OrchestratorConfig, defaultOrchestratorConfig } from "../src/config.ts";
import { EngineClient } from "../src/engine-client.ts";
import { OrchestratorEventBus } from "../src/events.ts";
import { EngineOrchestrator } from "../src/orchestrator.ts";
import {
  ProviderRegistry,
  type GpuProvider,
  type ManagedProviderInstance,
} from "../src/provider.ts";
import { InstanceStore } from "../src/store.ts";
import { signWebhookPayload } from "../src/webhooks.ts";

describe("EngineOrchestrator lifecycle, webhooks, conflicts, and reconciliation", () => {
  test("provisions session, watches readiness, enforces 1-active-session, verifies webhooks, and stops cleanly", async () => {
    const terminated: Array<string> = [];
    const provider: GpuProvider = {
      name: "local",
      provision: (req) =>
        Effect.succeed({
          provider: "local",
          providerInstanceId: `pod-${req.instanceId}`,
          gpuType: "RTX 5090",
          hourlyRateUsd: 1.5,
          httpUrl: "http://engine.local:8000",
          wsUrl: "ws://engine.local:8000/ws/session",
          tlsSupported: true,
        }),
      getStatus: () =>
        Effect.succeed({
          status: "running",
          httpUrl: "http://engine.local:8000",
          wsUrl: "ws://engine.local:8000/ws/session",
          tlsSupported: true,
        }),
      terminate: (id) =>
        Effect.sync(() => {
          terminated.push(id);
        }),
      listManaged: Effect.succeed([]),
    };

    const httpLayer = Layer.succeed(
      HttpClient.HttpClient,
      HttpClient.make((req) =>
        Effect.sync(() => {
          if (req.url.endsWith("/ready")) {
            return HttpClientResponse.fromWeb(
              req,
              new Response(
                JSON.stringify({
                  status: "ready",
                  lifecycle_state: "ready_idle",
                  instance_id: "inst-1",
                  modality: "video",
                }),
                { status: 200, headers: { "content-type": "application/json" } },
              ),
            );
          }
          if (req.url.endsWith("/session/shutdown")) {
            return HttpClientResponse.fromWeb(
              req,
              new Response(JSON.stringify({ status: "shutting_down", reason: "api_requested" }), {
                status: 200,
                headers: { "content-type": "application/json" },
              }),
            );
          }
          return HttpClientResponse.fromWeb(req, new Response("{}", { status: 404 }));
        }),
      ),
    );

    const testLayer = EngineOrchestrator.layer.pipe(
      Layer.provideMerge(
        OrchestratorConfig.layerFrom({
          ...defaultOrchestratorConfig,
          readinessPollIntervalMs: 20,
          webhookBaseUrl: "https://api.example.com",
        }),
      ),
      Layer.provideMerge(InstanceStore.layerMemory),
      Layer.provideMerge(ProviderRegistry.layerFrom([provider])),
      Layer.provideMerge(EngineClient.layer.pipe(Layer.provide(httpLayer))),
      Layer.provideMerge(OrchestratorEventBus.layer),
      Layer.provideMerge(Mac.layerWebCrypto.pipe(Layer.provide(SecureRandom.layerWebCrypto))),
    );

    await Effect.runPromise(
      Effect.gen(function* () {
        const orchestrator = yield* EngineOrchestrator;
        const eventBus = yield* OrchestratorEventBus;

        const session = yield* orchestrator.provisionSession({
          userId: "user-1",
          modalities: ["voice", "video"],
          quality: "standard",
          instanceId: "inst-1",
        });

        assert.equal(session.status, "provisioning");
        assert.equal(session.gpuType, "RTX 5090");
        assert.equal(session.instances.length, 2);
        assert.equal(session.hourlyRateUsd, 3);
        const videoInst = session.instances.find((i) => i.modality === "video")!;
        const voiceInst = session.instances.find((i) => i.modality === "voice")!;
        assert.equal(videoInst.instanceId, "inst-1-video");
        assert.equal(voiceInst.instanceId, "inst-1-voice");

        // Wait for background watcher to mark both instances ready
        const readyEvent = yield* eventBus.subscribe("inst-1").pipe(
          Stream.filter((evt) => evt.type === "session_ready"),
          Stream.take(1),
          Stream.runCollect,
        );
        assert.equal(readyEvent.length, 1);

        // Enforce 1 active session per user
        const conflict = yield* orchestrator
          .provisionSession({
            userId: "user-1",
            modalities: ["voice"],
            quality: "standard",
          })
          .pipe(Effect.flip);
        assert.equal(conflict._tag, "ActiveSessionConflictError");

        // Invalid signature rejected
        const bodyBytes = new TextEncoder().encode(
          JSON.stringify({
            event: "connected",
            instance_id: "inst-1-video",
            timestamp: 123,
            user_id: "user-1",
          }),
        );
        const badSigErr = yield* orchestrator
          .handleWebhook("inst-1-video", bodyBytes, "sha256=deadbeef")
          .pipe(Effect.flip);
        assert.equal(badSigErr._tag, "WebhookVerificationError");

        // Valid signed webhook transitions state
        const validSig = yield* signWebhookPayload(bodyBytes, videoInst.webhookSecret);
        const active = yield* orchestrator.handleWebhook("inst-1-video", bodyBytes, validSig);
        assert.equal(active.status, "active");

        // Late 'ready' webhook must not revert active or disconnect_grace back to ready
        const lateReadyBytes = new TextEncoder().encode(
          JSON.stringify({
            event: "ready",
            instance_id: "inst-1-video",
            timestamp: 123.5,
            modality: "video",
          }),
        );
        const lateReadySig = yield* signWebhookPayload(lateReadyBytes, videoInst.webhookSecret);
        const stillActive = yield* orchestrator.handleWebhook(
          "inst-1-video",
          lateReadyBytes,
          lateReadySig,
        );
        assert.equal(stillActive.status, "active");

        const disconnectBytes = new TextEncoder().encode(
          JSON.stringify({
            event: "disconnected",
            instance_id: "inst-1-video",
            timestamp: 124,
            user_id: "user-1",
            reason: "client_disconnected",
            disconnect_timeout_s: 30,
          }),
        );
        const discSig = yield* signWebhookPayload(disconnectBytes, videoInst.webhookSecret);
        const graced = yield* orchestrator.handleWebhook("inst-1-video", disconnectBytes, discSig);
        assert.equal(graced.status, "disconnect_grace");

        const stillGraced = yield* orchestrator.handleWebhook(
          "inst-1-video",
          lateReadyBytes,
          lateReadySig,
        );
        assert.equal(stillGraced.status, "disconnect_grace");

        // Shutting down webhook on either instance stops & terminates BOTH provider pods
        const shutdownBytes = new TextEncoder().encode(
          JSON.stringify({
            event: "shutting_down",
            instance_id: "inst-1-voice",
            timestamp: 125,
            user_id: "user-1",
            reason: "disconnect_grace_timeout",
          }),
        );
        const shutSig = yield* signWebhookPayload(shutdownBytes, voiceInst.webhookSecret);
        const stopped = yield* orchestrator.handleWebhook("inst-1-voice", shutdownBytes, shutSig);
        assert.equal(stopped.status, "stopped");
        assert.deepEqual([...terminated].sort(), ["pod-inst-1-video", "pod-inst-1-voice"]);
      }).pipe(Effect.provide(testLayer)),
    );
  });

  test("marks session failed when engine reports startup_failed shutting_down webhook", async () => {
    const terminated: Array<string> = [];
    const provider: GpuProvider = {
      name: "vastai",
      provision: (req) =>
        Effect.succeed({
          provider: "vastai",
          providerInstanceId: `pod-${req.instanceId}`,
          gpuType: "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
          hourlyRateUsd: 2.79,
          httpUrl: "https://inst-8000.proxy.example.com",
          wsUrl: "wss://inst-8000.proxy.example.com/ws/session",
          tlsSupported: true,
        }),
      getStatus: () =>
        Effect.succeed({
          status: "running",
          httpUrl: "https://inst-8000.proxy.example.com",
          wsUrl: "wss://inst-8000.proxy.example.com/ws/session",
          tlsSupported: true,
        }),
      terminate: (id) =>
        Effect.sync(() => {
          terminated.push(id);
        }),
      listManaged: Effect.succeed([]),
    };

    const httpLayer = Layer.succeed(
      HttpClient.HttpClient,
      HttpClient.make((req) =>
        Effect.succeed(
          HttpClientResponse.fromWeb(
            req,
            new Response(
              JSON.stringify({
                status: "warming",
                lifecycle_state: "booting",
                instance_id: "inst-fail",
                modality: "video",
              }),
              { status: 503, headers: { "content-type": "application/json" } },
            ),
          ),
        ),
      ),
    );

    const testLayer = EngineOrchestrator.layer.pipe(
      Layer.provideMerge(
        OrchestratorConfig.layerFrom({
          ...defaultOrchestratorConfig,
          readinessPollIntervalMs: 500,
          webhookBaseUrl: "https://api.example.com",
        }),
      ),
      Layer.provideMerge(InstanceStore.layerMemory),
      Layer.provideMerge(ProviderRegistry.layerFrom([provider])),
      Layer.provideMerge(EngineClient.layer.pipe(Layer.provide(httpLayer))),
      Layer.provideMerge(OrchestratorEventBus.layer),
      Layer.provideMerge(Mac.layerWebCrypto.pipe(Layer.provide(SecureRandom.layerWebCrypto))),
    );

    await Effect.runPromise(
      Effect.gen(function* () {
        const orchestrator = yield* EngineOrchestrator;
        const session = yield* orchestrator.provisionSession({
          userId: "user-fail",
          modalities: ["voice", "video"],
          quality: "standard",
          instanceId: "inst-fail",
        });

        const videoFailInst = session.instances.find((i) => i.modality === "video")!;
        const bodyBytes = new TextEncoder().encode(
          JSON.stringify({
            event: "shutting_down",
            instance_id: "inst-fail-video",
            timestamp: 126,
            reason: "startup_failed: Missing required JoyAI video checkpoints",
          }),
        );
        const sig = yield* signWebhookPayload(bodyBytes, videoFailInst.webhookSecret);
        const failed = yield* orchestrator.handleWebhook("inst-fail-video", bodyBytes, sig);
        assert.equal(failed.status, "failed");
        assert.equal(
          failed.failureReason,
          "startup_failed: Missing required JoyAI video checkpoints",
        );
        assert.deepEqual([...terminated].sort(), ["pod-inst-fail-video", "pod-inst-fail-voice"]);
      }).pipe(Effect.provide(testLayer)),
    );
  });

  test("reconcileOnce terminates orphaned provider instances not tracked as active", async () => {
    const terminated: Array<string> = [];
    const orphan: ManagedProviderInstance = {
      provider: "vastai",
      providerInstanceId: "orphan-pod-99",
      instanceId: "missing-session",
      status: "running",
      createdAtMs: Date.now() - 300_000,
    };

    const provider: GpuProvider = {
      name: "vastai",
      provision: () => Effect.die("unused"),
      getStatus: () =>
        Effect.succeed({ status: "running", httpUrl: null, wsUrl: null, tlsSupported: true }),
      terminate: (id) =>
        Effect.sync(() => {
          terminated.push(id);
        }),
      listManaged: Effect.succeed([orphan]),
    };

    const testLayer = EngineOrchestrator.layer.pipe(
      Layer.provideMerge(
        OrchestratorConfig.layerFrom({
          ...defaultOrchestratorConfig,
          orphanGracePeriodS: 60,
        }),
      ),
      Layer.provideMerge(InstanceStore.layerMemory),
      Layer.provideMerge(ProviderRegistry.layerFrom([provider])),
      Layer.provideMerge(
        EngineClient.layer.pipe(
          Layer.provide(
            Layer.succeed(
              HttpClient.HttpClient,
              HttpClient.make((req) =>
                Effect.succeed(HttpClientResponse.fromWeb(req, new Response("{}"))),
              ),
            ),
          ),
        ),
      ),
      Layer.provideMerge(OrchestratorEventBus.layer),
      Layer.provideMerge(Mac.layerWebCrypto.pipe(Layer.provide(SecureRandom.layerWebCrypto))),
    );

    await Effect.runPromise(
      Effect.gen(function* () {
        const orchestrator = yield* EngineOrchestrator;
        yield* orchestrator.reconcileOnce;
        assert.deepEqual(terminated, ["orphan-pod-99"]);
      }).pipe(Effect.provide(testLayer)),
    );
  });

  test("defers premature ready webhook until external proxy /ready is reachable", async () => {
    let proxyReady = false;
    const provider: GpuProvider = {
      name: "vastai",
      provision: (req) =>
        Effect.succeed({
          provider: "vastai",
          providerInstanceId: `pod-${req.instanceId}`,
          gpuType: "NVIDIA L4",
          hourlyRateUsd: 0.44,
          httpUrl: "https://inst-fast-8000.proxy.example.com",
          wsUrl: "wss://inst-fast-8000.proxy.example.com/ws/session",
          tlsSupported: true,
        }),
      getStatus: () =>
        Effect.succeed({
          status: "running",
          httpUrl: "https://inst-fast-8000.proxy.example.com",
          wsUrl: "wss://inst-fast-8000.proxy.example.com/ws/session",
          tlsSupported: true,
        }),
      terminate: () => Effect.void,
      listManaged: Effect.succeed([]),
    };

    const httpLayer = Layer.succeed(
      HttpClient.HttpClient,
      HttpClient.make((req) =>
        Effect.sync(() => {
          if (req.url.endsWith("/ready")) {
            if (!proxyReady) {
              return HttpClientResponse.fromWeb(req, new Response("Bad Gateway", { status: 502 }));
            }
            return HttpClientResponse.fromWeb(
              req,
              new Response(
                JSON.stringify({
                  status: "ready",
                  lifecycle_state: "ready_idle",
                  instance_id: "inst-fast",
                  modality: "voice",
                }),
                { status: 200, headers: { "content-type": "application/json" } },
              ),
            );
          }
          return HttpClientResponse.fromWeb(req, new Response("{}", { status: 404 }));
        }),
      ),
    );

    const testLayer = EngineOrchestrator.layer.pipe(
      Layer.provideMerge(
        OrchestratorConfig.layerFrom({
          ...defaultOrchestratorConfig,
          readinessPollIntervalMs: 30,
          webhookBaseUrl: "https://api.example.com",
        }),
      ),
      Layer.provideMerge(InstanceStore.layerMemory),
      Layer.provideMerge(ProviderRegistry.layerFrom([provider])),
      Layer.provideMerge(EngineClient.layer.pipe(Layer.provide(httpLayer))),
      Layer.provideMerge(OrchestratorEventBus.layer),
      Layer.provideMerge(Mac.layerWebCrypto.pipe(Layer.provide(SecureRandom.layerWebCrypto))),
    );

    await Effect.runPromise(
      Effect.gen(function* () {
        const orchestrator = yield* EngineOrchestrator;
        const eventBus = yield* OrchestratorEventBus;

        const session = yield* orchestrator.provisionSession({
          userId: "user-fast",
          modalities: ["voice"],
          quality: "standard",
          instanceId: "inst-fast",
        });

        // Outbound ready webhook arrives while external proxy still returns 502
        const readyBytes = new TextEncoder().encode(
          JSON.stringify({
            event: "ready",
            instance_id: "inst-fast",
            timestamp: 100,
            modality: "voice",
          }),
        );
        const sig = yield* signWebhookPayload(readyBytes, session.webhookSecret);
        const afterHook = yield* orchestrator.handleWebhook("inst-fast", readyBytes, sig);
        assert.equal(afterHook.status, "warming");

        // Once the proxy finishes propagating, watchReadiness promotes to ready
        proxyReady = true;
        const readyEvents = yield* eventBus.subscribe("inst-fast").pipe(
          Stream.filter((evt) => evt.type === "session_ready"),
          Stream.take(1),
          Stream.runCollect,
        );
        assert.equal(readyEvents.length, 1);

        const finalRec = yield* orchestrator.getSession("inst-fast");
        assert.equal(finalRec.status, "ready");
      }).pipe(Effect.provide(testLayer)),
    );
  });
});
