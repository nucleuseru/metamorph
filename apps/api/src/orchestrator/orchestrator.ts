import type { ProviderName } from "@metamorph/shared";
import { Context, Duration, Effect, Layer, Option, Schedule } from "effect";
import { Mac } from "effect/crypto";

import { OrchestratorConfig } from "./config.ts";
import { EngineClient } from "./engine-client.ts";
import type {
  ActiveSessionConflictError,
  InstanceNotFoundError,
  NoCapacityError,
  ProviderUnavailableError,
  StoreError,
  WebhookVerificationError,
} from "./errors.ts";
import { OrchestratorEventBus } from "./events.ts";
import {
  assertSessionControllable,
  makeLifecycleManager,
  toStatusEvent,
  type ProvisionSessionInput,
} from "./lifecycle.ts";
import { ProviderRegistry } from "./provider.ts";
import { ReconcilerLock, makeReconcileOnce } from "./reconciler.ts";
import { InstanceStore, type EngineInstanceRecord } from "./store.ts";
import { MachineTelemetryStore, noopMachineTelemetryStore } from "./telemetry.ts";
import { makeWarmPoolManager } from "./warm-pool-manager.ts";
import { WarmPoolStore } from "./warm-pool.ts";
import { makeWebhookHandlers } from "./webhook-handler.ts";

export { ReconcilerLock, assertSessionControllable, toStatusEvent, type ProvisionSessionInput };

export interface EngineOrchestratorShape {
  readonly provisionSession: (
    input: ProvisionSessionInput,
  ) => Effect.Effect<
    EngineInstanceRecord,
    ActiveSessionConflictError | NoCapacityError | ProviderUnavailableError | StoreError
  >;
  readonly getSession: (
    instanceId: string,
  ) => Effect.Effect<EngineInstanceRecord, InstanceNotFoundError | StoreError>;
  readonly getSessionForUser: (
    instanceId: string,
    userId: string,
  ) => Effect.Effect<EngineInstanceRecord, InstanceNotFoundError | StoreError>;
  readonly getActiveSessionForUser: (
    userId: string,
  ) => Effect.Effect<EngineInstanceRecord | null, StoreError>;
  readonly listUserSessions: (
    userId: string,
    options?: { readonly includeEnded?: boolean | undefined; readonly limit?: number | undefined },
  ) => Effect.Effect<ReadonlyArray<EngineInstanceRecord>, StoreError>;
  readonly stopSession: (
    instanceId: string,
    userId: string,
    options?: {
      readonly engineToken?: string | undefined;
      readonly reason?: string | undefined;
    },
  ) => Effect.Effect<
    EngineInstanceRecord,
    InstanceNotFoundError | ProviderUnavailableError | StoreError
  >;
  readonly handleWebhook: (
    instanceId: string,
    rawBody: Uint8Array,
    signatureHeader: string | undefined,
  ) => Effect.Effect<
    EngineInstanceRecord,
    InstanceNotFoundError | WebhookVerificationError | StoreError
  >;
  readonly handleLogs: (
    instanceId: string,
    rawBody: Uint8Array,
    signatureHeader: string | undefined,
  ) => Effect.Effect<
    { readonly accepted: number; readonly modalityTag: string },
    InstanceNotFoundError | WebhookVerificationError | StoreError
  >;
  readonly reconcileOnce: Effect.Effect<void, never>;
}

export class EngineOrchestrator extends Context.Service<
  EngineOrchestrator,
  EngineOrchestratorShape
>()("@metamorph/api/orchestrator/EngineOrchestrator") {
  static readonly layer = Layer.effect(
    EngineOrchestrator,
    Effect.gen(function* () {
      const config = yield* OrchestratorConfig;
      const store = yield* InstanceStore;
      const registry = yield* ProviderRegistry;
      const engineClient = yield* EngineClient;
      const eventBus = yield* OrchestratorEventBus;
      const mac = yield* Mac.Mac;
      const serviceScope = yield* Effect.scope;
      const telemetryOpt = yield* Effect.serviceOption(MachineTelemetryStore);
      const telemetry = Option.getOrElse(telemetryOpt, () => noopMachineTelemetryStore);
      const warmPoolOpt = yield* Effect.serviceOption(WarmPoolStore);
      const warmPool = Option.getOrUndefined(warmPoolOpt);

      const terminateProviderSafely = (providerName: ProviderName, providerInstanceId: string) =>
        Effect.gen(function* () {
          const provider = registry.get(providerName);
          if (!provider) return;
          yield* provider
            .terminate(providerInstanceId)
            .pipe(
              Effect.catch((err) =>
                Effect.logWarning(
                  `Failed to terminate ${providerName} instance '${providerInstanceId}': ${err.message}`,
                ),
              ),
            );
        });

      const warmPoolManager = makeWarmPoolManager({
        config,
        registry,
        warmPool,
        terminateProviderSafely,
      });

      const lifecycle = makeLifecycleManager({
        config,
        store,
        registry,
        engineClient,
        eventBus,
        telemetry,
        warmPool,
        warmPoolManager,
        serviceScope,
        terminateProviderSafely,
      });

      const webhooks = makeWebhookHandlers({
        store,
        registry,
        engineClient,
        eventBus,
        mac,
        lifecycle,
      });

      const reconcileOnce = makeReconcileOnce({
        config,
        store,
        registry,
        warmPool,
        warmPoolManager,
        lifecycle,
        terminateProviderSafely,
      });

      return EngineOrchestrator.of({
        provisionSession: lifecycle.provisionSession,
        getSession: lifecycle.getSession,
        getSessionForUser: lifecycle.getSessionForUser,
        getActiveSessionForUser: (userId) => store.findActiveByUserId(userId),
        listUserSessions: (userId, options) => store.listByUserId(userId, options),
        stopSession: lifecycle.stopSession,
        handleWebhook: webhooks.handleWebhook,
        handleLogs: webhooks.handleLogs,
        reconcileOnce,
      });
    }),
  );
}

/** Background layer running periodic orphan and timeout reconciliation. */
export const ReconcilerLayer = Layer.effectDiscard(
  Effect.gen(function* () {
    const config = yield* OrchestratorConfig;
    const orchestrator = yield* EngineOrchestrator;
    const lockOpt = yield* Effect.serviceOption(ReconcilerLock);

    const tick = Option.isSome(lockOpt)
      ? lockOpt.value.withLock(orchestrator.reconcileOnce)
      : orchestrator.reconcileOnce;

    const loop = tick.pipe(
      Effect.catchCause((cause) => Effect.logWarning("Orchestrator reconciler tick failed", cause)),
      Effect.repeat(Schedule.spaced(Duration.seconds(Math.max(5, config.reconcileIntervalS)))),
    );

    yield* Effect.forkScoped(loop);
  }),
);
