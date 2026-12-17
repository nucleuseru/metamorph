import assert from "node:assert/strict";
import { describe, test } from "node:test";

import { Effect, Layer, Stream } from "effect";
import { Mac, SecureRandom } from "effect/crypto";
import { HttpClient, HttpClientResponse } from "effect/http";

import { OrchestratorConfig, defaultOrchestratorConfig } from "../../src/orchestrator/config.ts";
import { EngineClient } from "../../src/orchestrator/engine-client.ts";
import { StoreError } from "../../src/orchestrator/errors.ts";
import { OrchestratorEventBus } from "../../src/orchestrator/events.ts";
import { EngineOrchestrator } from "../../src/orchestrator/orchestrator.ts";
import {
  ProviderRegistry,
  type GpuProvider,
  type ManagedProviderInstance,
} from "../../src/orchestrator/provider.ts";
import { InstanceStore } from "../../src/orchestrator/store.ts";
import { MachineTelemetryStore } from "../../src/orchestrator/telemetry.ts";
import { WarmPoolStore } from "../../src/orchestrator/warm-pool.ts";
import { signWebhookPayload } from "../../src/orchestrator/webhooks.ts";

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
          tlsSupported: true,
        }),
      getStatus: () =>
        Effect.succeed({
          status: "running",
          httpUrl: "http://engine.local:8000",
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
                  enabled_modalities: ["voice", "video"],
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
        assert.equal(session.hourlyRateUsd, 1.5);
        assert.equal(session.id, "inst-1");

        // Wait for background watcher to mark the instance ready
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
            instance_id: "inst-1",
            timestamp: 123,
            user_id: "user-1",
          }),
        );
        const badSigErr = yield* orchestrator
          .handleWebhook("inst-1", bodyBytes, "sha256=deadbeef")
          .pipe(Effect.flip);
        assert.equal(badSigErr._tag, "WebhookVerificationError");

        // Valid signed webhook transitions state
        const validSig = yield* signWebhookPayload(bodyBytes, session.webhookSecret);
        const active = yield* orchestrator.handleWebhook("inst-1", bodyBytes, validSig);
        assert.equal(active.status, "active");

        // Late 'ready' webhook must not revert active or disconnect_grace back to ready
        const lateReadyBytes = new TextEncoder().encode(
          JSON.stringify({
            event: "ready",
            instance_id: "inst-1",
            timestamp: 123.5,
            enabled_modalities: ["voice", "video"],
          }),
        );
        const lateReadySig = yield* signWebhookPayload(lateReadyBytes, session.webhookSecret);
        const stillActive = yield* orchestrator.handleWebhook(
          "inst-1",
          lateReadyBytes,
          lateReadySig,
        );
        assert.equal(stillActive.status, "active");

        const disconnectBytes = new TextEncoder().encode(
          JSON.stringify({
            event: "disconnected",
            instance_id: "inst-1",
            timestamp: 124,
            user_id: "user-1",
            reason: "client_disconnected",
            disconnect_timeout_s: 30,
          }),
        );
        const discSig = yield* signWebhookPayload(disconnectBytes, session.webhookSecret);
        const graced = yield* orchestrator.handleWebhook("inst-1", disconnectBytes, discSig);
        assert.equal(graced.status, "disconnect_grace");

        const stillGraced = yield* orchestrator.handleWebhook(
          "inst-1",
          lateReadyBytes,
          lateReadySig,
        );
        assert.equal(stillGraced.status, "disconnect_grace");

        // Shutting down webhook stops & terminates the provider pod
        const shutdownBytes = new TextEncoder().encode(
          JSON.stringify({
            event: "shutting_down",
            instance_id: "inst-1",
            timestamp: 125,
            user_id: "user-1",
            reason: "disconnect_grace_timeout",
          }),
        );
        const shutSig = yield* signWebhookPayload(shutdownBytes, session.webhookSecret);
        const stopped = yield* orchestrator.handleWebhook("inst-1", shutdownBytes, shutSig);
        assert.equal(stopped.status, "stopped");
        assert.deepEqual(terminated, ["pod-inst-1"]);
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
          tlsSupported: true,
        }),
      getStatus: () =>
        Effect.succeed({
          status: "running",
          httpUrl: "https://inst-8000.proxy.example.com",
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
                enabled_modalities: ["voice", "video"],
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

        const bodyBytes = new TextEncoder().encode(
          JSON.stringify({
            event: "shutting_down",
            instance_id: "inst-fail",
            timestamp: 126,
            reason: "startup_failed: Missing required JoyAI video checkpoints",
          }),
        );
        const sig = yield* signWebhookPayload(bodyBytes, session.webhookSecret);
        const failed = yield* orchestrator.handleWebhook("inst-fail", bodyBytes, sig);
        assert.equal(failed.status, "failed");
        assert.equal(
          failed.failureReason,
          "startup_failed: Missing required JoyAI video checkpoints",
        );
        assert.deepEqual(terminated, ["pod-inst-fail"]);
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
      getStatus: () => Effect.succeed({ status: "running", httpUrl: null, tlsSupported: true }),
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
          tlsSupported: true,
        }),
      getStatus: () =>
        Effect.succeed({
          status: "running",
          httpUrl: "https://inst-fast-8000.proxy.example.com",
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
                  enabled_modalities: ["voice"],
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
            enabled_modalities: ["voice"],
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

  test("reconcileOnce respects orphanGracePeriodS and terminates max-duration sessions", async () => {
    const terminated: Array<string> = [];
    const oldOrphan: ManagedProviderInstance = {
      provider: "vastai",
      providerInstanceId: "old-orphan-pod",
      instanceId: "missing-old",
      status: "running",
      createdAtMs: Date.now() - 300_000,
    };
    const youngOrphan: ManagedProviderInstance = {
      provider: "vastai",
      providerInstanceId: "young-orphan-pod",
      instanceId: "missing-young",
      status: "running",
      createdAtMs: Date.now() - 5_000,
    };

    const provider: GpuProvider = {
      name: "vastai",
      provision: (req) =>
        Effect.succeed({
          provider: "vastai",
          providerInstanceId: `pod-${req.instanceId}`,
          gpuType: "RTX 5090",
          hourlyRateUsd: 1.0,
          httpUrl: "https://engine.local",
          tlsSupported: true,
        }),
      getStatus: () =>
        Effect.succeed({
          status: "running",
          httpUrl: "https://engine.local",
          tlsSupported: true,
        }),
      terminate: (id) =>
        Effect.sync(() => {
          terminated.push(id);
        }),
      listManaged: Effect.succeed([oldOrphan, youngOrphan]),
    };

    const httpLayer = Layer.succeed(
      HttpClient.HttpClient,
      HttpClient.make((req) =>
        Effect.succeed(
          HttpClientResponse.fromWeb(
            req,
            new Response(
              JSON.stringify({
                status: "ready",
                lifecycle_state: "ready_idle",
                instance_id: "inst-expired",
                enabled_modalities: ["voice"],
              }),
              { status: 200, headers: { "content-type": "application/json" } },
            ),
          ),
        ),
      ),
    );

    const testLayer = EngineOrchestrator.layer.pipe(
      Layer.provideMerge(
        OrchestratorConfig.layerFrom({
          ...defaultOrchestratorConfig,
          orphanGracePeriodS: 60,
          maxSessionDurationS: 1,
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
        const store = yield* InstanceStore;

        // Seed an old active session exceeding maxSessionDurationS=1
        yield* store.create({
          id: "inst-expired",
          userId: "user-exp",
          personaId: null,
          status: "active",
          modalities: ["voice"],
          quality: "standard",
          provider: "vastai",
          providerInstanceId: "pod-expired",
          gpuType: "RTX 5090",
          image: "metamorph-engine:latest",
          hourlyRateUsd: 1.0,
          httpUrl: "https://engine.local",
          tlsSupported: true,
          webhookSecret: "sec-exp",
          idleTimeoutS: 3600,
          disconnectTimeoutS: 3600,
          maxDurationS: 1,
          initialPrompt: null,
          refImageAssetId: null,
          refAudioAssetId: null,
        });
        // Wait >1s so createdAt + maxDurationS < now
        yield* Effect.sleep(1100);

        yield* orchestrator.reconcileOnce;

        assert.equal(terminated.includes("old-orphan-pod"), true);
        assert.equal(terminated.includes("young-orphan-pod"), false);
        assert.equal(terminated.includes("pod-expired"), true);

        const updated = yield* orchestrator.getSession("inst-expired");
        assert.equal(updated.status, "stopped");
        assert.equal(updated.failureReason, "max_session_duration_exceeded");
      }).pipe(Effect.provide(testLayer)),
    );
  });

  test("provisionSession terminates provisioned provider pod if store.create fails", async () => {
    const terminated: Array<string> = [];
    const provider: GpuProvider = {
      name: "local",
      provision: (req) =>
        Effect.succeed({
          provider: "local",
          providerInstanceId: `pod-${req.instanceId}`,
          gpuType: "RTX 5090",
          hourlyRateUsd: 1.0,
          httpUrl: "http://engine.local:8000",
          tlsSupported: false,
        }),
      getStatus: () => Effect.succeed({ status: "running", httpUrl: null, tlsSupported: false }),
      terminate: (id) =>
        Effect.sync(() => {
          terminated.push(id);
        }),
      listManaged: Effect.succeed([]),
    };

    const failingStoreLayer = Layer.succeed(
      InstanceStore,
      InstanceStore.of({
        create: () =>
          Effect.fail(
            new StoreError({ operation: "create", cause: new Error("db insert failed") }),
          ),
        getById: () => Effect.succeed(null),
        findActiveByAuthAudience: () => Effect.succeed(null),
        findActiveByUserId: () => Effect.succeed(null),
        listActive: Effect.succeed([]),
        listByUserId: () => Effect.succeed([]),
        update: () => Effect.die("unused"),
      }),
    );

    const testLayer = EngineOrchestrator.layer.pipe(
      Layer.provideMerge(OrchestratorConfig.layerFrom(defaultOrchestratorConfig)),
      Layer.provideMerge(failingStoreLayer),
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

    const err = await Effect.runPromise(
      Effect.flip(
        Effect.gen(function* () {
          const orchestrator = yield* EngineOrchestrator;
          return yield* orchestrator.provisionSession({
            userId: "user-rollback",
            modalities: ["voice"],
            quality: "standard",
            instanceId: "inst-rollback",
          });
        }),
      ).pipe(Effect.provide(testLayer)),
    );

    assert.equal(err._tag, "StoreError");
    assert.deepEqual(terminated, ["pod-inst-rollback"]);
  });

  test("handleLogs verifies HMAC signature and tags logs by session modality", async () => {
    const provider: GpuProvider = {
      name: "local",
      provision: () => Effect.die("unused"),
      getStatus: () => Effect.succeed({ status: "running", httpUrl: null, tlsSupported: false }),
      terminate: () => Effect.void,
      listManaged: Effect.succeed([]),
    };

    const testLayer = EngineOrchestrator.layer.pipe(
      Layer.provideMerge(OrchestratorConfig.layerFrom(defaultOrchestratorConfig)),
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
        const store = yield* InstanceStore;

        yield* store.create({
          id: "inst-logs-dual",
          userId: "user-logs",
          personaId: null,
          status: "warming",
          modalities: ["video", "voice"],
          quality: "high",
          provider: "vastai",
          providerInstanceId: "pod-logs",
          gpuType: "RTX 5090",
          image: "metamorph-engine:latest",
          hourlyRateUsd: 1.0,
          httpUrl: "http://engine.local:8000",
          tlsSupported: false,
          webhookSecret: "logs-secret-123",
          idleTimeoutS: 3600,
          disconnectTimeoutS: 3600,
          maxDurationS: 3600,
          initialPrompt: null,
          refImageAssetId: null,
          refAudioAssetId: null,
        });

        const bodyBytes = new TextEncoder().encode(
          JSON.stringify({
            instance_id: "inst-logs-dual",
            modalities: ["video", "voice"],
            entries: [
              { stream: "stdout", line: "#####[STREAM] chunk=0 in_frames=1" },
              { stream: "stderr", line: "Fetching 15 files: 100%" },
            ],
          }),
        );
        const sig = yield* signWebhookPayload(bodyBytes, "logs-secret-123");

        const result = yield* orchestrator.handleLogs("inst-logs-dual", bodyBytes, sig);
        assert.equal(result.accepted, 2);
        assert.equal(result.modalityTag, "video+voice");

        const badSigErr = yield* Effect.flip(
          orchestrator.handleLogs("inst-logs-dual", bodyBytes, "sha256=" + "0".repeat(64)),
        );
        assert.equal(badSigErr._tag, "WebhookVerificationError");
      }).pipe(Effect.provide(testLayer)),
    );
  });

  test("records machine pull, warmup, confirmed cache, and startup failure telemetry across lifecycle", async () => {
    let providerMode: "healthy" | "fail_before_running" = "healthy";
    const provider: GpuProvider = {
      name: "vastai",
      provision: (req) =>
        Effect.succeed({
          provider: "vastai",
          providerInstanceId: `pod-${req.instanceId}`,
          providerMachineId: providerMode === "healthy" ? "1501" : "1502",
          providerHostId: providerMode === "healthy" ? "2501" : "2502",
          providerGeolocation: "Frankfurt, DE",
          gpuType: "RTX 4060",
          hourlyRateUsd: 0.11,
          httpUrl: null,
          tlsSupported: false,
        }),
      getStatus: () =>
        providerMode === "healthy"
          ? Effect.succeed({
              status: "running",
              httpUrl: "http://engine.local:8000",
              tlsSupported: false,
            })
          : Effect.succeed({
              status: "failed",
              httpUrl: null,
              tlsSupported: false,
              reason: "exited",
            }),
      terminate: () => Effect.void,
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
                status: "ready",
                lifecycle_state: "ready_idle",
                instance_id: "inst-tel-ok",
                enabled_modalities: ["voice"],
              }),
              { status: 200, headers: { "content-type": "application/json" } },
            ),
          ),
        ),
      ),
    );

    const testLayer = EngineOrchestrator.layer.pipe(
      Layer.provideMerge(
        OrchestratorConfig.layerFrom({
          ...defaultOrchestratorConfig,
          readinessPollIntervalMs: 15,
        }),
      ),
      Layer.provideMerge(InstanceStore.layerMemory),
      Layer.provideMerge(MachineTelemetryStore.layerMemory),
      Layer.provideMerge(ProviderRegistry.layerFrom([provider])),
      Layer.provideMerge(EngineClient.layer.pipe(Layer.provide(httpLayer))),
      Layer.provideMerge(OrchestratorEventBus.layer),
      Layer.provideMerge(Mac.layerWebCrypto.pipe(Layer.provide(SecureRandom.layerWebCrypto))),
    );

    await Effect.runPromise(
      Effect.gen(function* () {
        const orchestrator = yield* EngineOrchestrator;
        const eventBus = yield* OrchestratorEventBus;
        const telemetry = yield* MachineTelemetryStore;

        // 1. Healthy startup -> confirms image cache and records pull + warmup timings
        providerMode = "healthy";
        const okSession = yield* orchestrator.provisionSession({
          userId: "user-tel-1",
          modalities: ["voice"],
          quality: "standard",
          instanceId: "inst-tel-ok",
        });
        assert.equal(okSession.providerMachineId, "1501");
        assert.equal(okSession.providerHostId, "2501");

        yield* eventBus.subscribe("inst-tel-ok").pipe(
          Stream.filter((evt) => evt.type === "session_ready"),
          Stream.take(1),
          Stream.runCollect,
        );

        const snapAfterOk = yield* telemetry.getSnapshot("vastai", okSession.image);
        const m1501 = snapAfterOk.byMachineId.get("1501");
        assert.ok(m1501);
        assert.equal(m1501.imageCached, true);
        assert.equal(m1501.successCount, 1);
        assert.equal(m1501.consecutiveFailures, 0);
        assert.ok(m1501.avgImagePullS !== null && m1501.avgImagePullS >= 0);
        assert.ok(m1501.avgVoiceWarmupS !== null && m1501.avgVoiceWarmupS >= 0);
        assert.equal(m1501.avgVideoWarmupS, null);
        assert.deepEqual(snapAfterOk.cachedMachineIds, ["1501"]);

        // 2. Startup failure before running -> records machine & host failure and keeps uncached
        providerMode = "fail_before_running";
        const failSession = yield* orchestrator.provisionSession({
          userId: "user-tel-2",
          modalities: ["voice"],
          quality: "standard",
          instanceId: "inst-tel-fail",
        });

        yield* eventBus.subscribe("inst-tel-fail").pipe(
          Stream.filter((evt) => evt.type === "session_failed"),
          Stream.take(1),
          Stream.runCollect,
        );

        const snapAfterFail = yield* telemetry.getSnapshot("vastai", failSession.image);
        const m1502 = snapAfterFail.byMachineId.get("1502");
        assert.ok(m1502);
        assert.equal(m1502.imageCached, false);
        assert.equal(m1502.failureCount, 1);
        assert.equal(m1502.consecutiveFailures, 1);
        assert.ok(m1502.lastFailureAt !== null);
        const h2502 = snapAfterFail.byHostId.get("2502");
        assert.ok(h2502);
        assert.equal(h2502.failureCount, 1);
        assert.equal(h2502.consecutiveFailures, 1);
      }).pipe(Effect.provide(testLayer)),
    );
  });

  test("parks stopped video instances in warm pool, reclaims for next user with webhook routing, and expires TTL slots", async () => {
    const provisionedEnvs: Array<Record<string, string>> = [];
    const stoppedIds: Array<string> = [];
    const startedCalls: Array<{ readonly id: string; readonly sessionId?: string | undefined }> =
      [];
    const terminatedIds: Array<string> = [];
    let nextStartShouldFail = false;
    let provisionCount = 0;

    const provider: GpuProvider = {
      name: "vastai",
      provision: (req) => {
        provisionCount += 1;
        provisionedEnvs.push({ ...req.env });
        return Effect.succeed({
          provider: "vastai",
          providerInstanceId: `vast-pod-${provisionCount}`,
          providerMachineId: "5090",
          providerHostId: "8090",
          gpuType: "RTX 5090",
          hourlyRateUsd: 0.78,
          httpUrl: "http://engine.local:8000",
          tlsSupported: false,
        });
      },
      getStatus: () =>
        Effect.succeed({
          status: "running",
          httpUrl: "http://engine.local:8000",
          tlsSupported: false,
        }),
      stop: (id) =>
        Effect.sync(() => {
          stoppedIds.push(id);
        }),
      start: (id, options) =>
        Effect.sync(() => {
          startedCalls.push({ id, sessionId: options?.sessionId });
          if (nextStartShouldFail) {
            nextStartShouldFail = false;
            return { started: false, reason: "host_gpu_busy" };
          }
          return { started: true };
        }),
      terminate: (id) =>
        Effect.sync(() => {
          terminatedIds.push(id);
        }),
      listManaged: Effect.succeed([
        {
          provider: "vastai",
          providerInstanceId: "vast-pod-1",
          instanceId: "sess-warm-1",
          status: "stopped",
          createdAtMs: Date.now() - 120_000,
        },
      ]),
    };

    const httpLayer = Layer.succeed(
      HttpClient.HttpClient,
      HttpClient.make((req) =>
        Effect.succeed(
          HttpClientResponse.fromWeb(
            req,
            new Response(
              JSON.stringify({
                status: "ready",
                lifecycle_state: "ready_idle",
                instance_id: "sess-warm-1",
                enabled_modalities: ["voice", "video"],
              }),
              { status: 200, headers: { "content-type": "application/json" } },
            ),
          ),
        ),
      ),
    );

    const testLayer = EngineOrchestrator.layer.pipe(
      Layer.provideMerge(
        OrchestratorConfig.layerFrom({
          ...defaultOrchestratorConfig,
          readinessPollIntervalMs: 15,
          warmPoolMaxStopped: 2,
          warmPoolTtlS: 3600,
          orphanGracePeriodS: 60,
        }),
      ),
      Layer.provideMerge(InstanceStore.layerMemory),
      Layer.provideMerge(MachineTelemetryStore.layerMemory),
      Layer.provideMerge(WarmPoolStore.layerMemory),
      Layer.provideMerge(ProviderRegistry.layerFrom([provider])),
      Layer.provideMerge(EngineClient.layer.pipe(Layer.provide(httpLayer))),
      Layer.provideMerge(OrchestratorEventBus.layer),
      Layer.provideMerge(Mac.layerWebCrypto.pipe(Layer.provide(SecureRandom.layerWebCrypto))),
    );

    await Effect.runPromise(
      Effect.gen(function* () {
        const orchestrator = yield* EngineOrchestrator;
        const eventBus = yield* OrchestratorEventBus;
        const warmPool = yield* WarmPoolStore;

        // 1. User 1 provisions a poolable video session (cold start)
        const s1 = yield* orchestrator.provisionSession({
          userId: "user-warm-1",
          modalities: ["voice", "video"],
          quality: "standard",
          instanceId: "sess-warm-1",
          initialPrompt: "user-1 secret prompt",
        });
        assert.equal(provisionCount, 1);
        assert.equal(s1.authAudience, "sess-warm-1");
        assert.ok(s1.profileKey);
        assert.equal(provisionedEnvs[0]?.["ENGINE_USER_ID"], undefined);
        assert.equal(provisionedEnvs[0]?.["ENGINE_INITIAL_PROMPT"], undefined);

        yield* eventBus.subscribe("sess-warm-1").pipe(
          Stream.filter((evt) => evt.type === "session_ready"),
          Stream.take(1),
          Stream.runCollect,
        );

        // 2. Stopping session 1 parks the pod in warm pool instead of destroying it
        yield* orchestrator.stopSession("sess-warm-1", "user-warm-1");
        assert.deepEqual(stoppedIds, ["vast-pod-1"]);
        assert.equal(terminatedIds.length, 0);
        assert.equal(yield* warmPool.countStandby, 1);

        // Reconciler preserves tracked standby warm-pool pod (does NOT terminate it as an orphan)
        yield* orchestrator.reconcileOnce;
        assert.equal(terminatedIds.length, 0);
        assert.equal(yield* warmPool.countStandby, 1);

        // 3. User 2 provisions a matching video session -> reclaims vast-pod-1 without cold provision
        const s2 = yield* orchestrator.provisionSession({
          userId: "user-warm-2",
          modalities: ["voice", "video"],
          quality: "standard",
          instanceId: "sess-warm-2",
        });
        assert.equal(provisionCount, 1);
        assert.equal(s2.providerInstanceId, "vast-pod-1");
        assert.equal(s2.authAudience, "sess-warm-1");
        assert.equal(s2.webhookSecret, s1.webhookSecret);
        assert.deepEqual(startedCalls, [{ id: "vast-pod-1", sessionId: "sess-warm-2" }]);
        assert.equal(yield* warmPool.countStandby, 0);

        yield* eventBus.subscribe("sess-warm-2").pipe(
          Stream.filter((evt) => evt.type === "session_ready"),
          Stream.take(1),
          Stream.runCollect,
        );

        // 4. Webhooks addressed to the warm slot's stable route ID (`sess-warm-1`) route to `sess-warm-2`
        const connBytes = new TextEncoder().encode(
          JSON.stringify({
            event: "connected",
            instance_id: "sess-warm-1",
            timestamp: 500,
            user_id: "user-warm-2",
          }),
        );
        const connSig = yield* signWebhookPayload(connBytes, s2.webhookSecret);
        const activeS2 = yield* orchestrator.handleWebhook("sess-warm-1", connBytes, connSig);
        assert.equal(activeS2.id, "sess-warm-2");
        assert.equal(activeS2.status, "active");

        // Stop session 2 -> re-parks vast-pod-1
        yield* orchestrator.stopSession("sess-warm-2", "user-warm-2");
        assert.deepEqual(stoppedIds, ["vast-pod-1", "vast-pod-1"]);
        assert.equal(yield* warmPool.countStandby, 1);

        // 5. If restarting the warm pod fails (GPU busy), evicts/terminates it and falls back to cold provision
        nextStartShouldFail = true;
        const s3 = yield* orchestrator.provisionSession({
          userId: "user-warm-3",
          modalities: ["voice", "video"],
          quality: "standard",
          instanceId: "sess-warm-3",
        });
        assert.deepEqual(terminatedIds, ["vast-pod-1"]);
        assert.equal(provisionCount, 2);
        assert.equal(s3.providerInstanceId, "vast-pod-2");

        // 6. Expired warm-pool slots are terminated during reconcileOnce
        yield* warmPool.add({
          id: "slot-expired",
          provider: "vastai",
          providerInstanceId: "vast-pod-expired",
          gpuType: "RTX 5090",
          image: s1.image,
          profileKey: s1.profileKey!,
          webhookSecret: "sec-exp",
          hourlyRateUsd: 0.78,
          stoppedAt: new Date(Date.now() - 7_200_000),
          expiresAt: new Date(Date.now() - 60_000),
        });
        yield* orchestrator.reconcileOnce;
        assert.ok(terminatedIds.includes("vast-pod-expired"));
        assert.equal(yield* warmPool.countStandby, 0);
      }).pipe(Effect.provide(testLayer)),
    );
  });
});
