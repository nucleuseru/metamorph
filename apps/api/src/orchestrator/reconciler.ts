import { TERMINAL_SESSION_STATUSES, type ProviderName } from "@metamorph/shared";
import { Clock, Context, Effect } from "effect";

import type { OrchestratorConfigShape } from "./config.ts";
import type { LifecycleManager } from "./lifecycle.ts";
import type { ProviderRegistryShape } from "./provider.ts";
import type { InstanceStoreShape } from "./store.ts";
import type { WarmPoolManager } from "./warm-pool-manager.ts";
import type { WarmPoolStoreShape } from "./warm-pool.ts";

interface ReconcilerLockShape {
  /** Runs `effect` only when this process holds the distributed reconciler lock. */
  readonly withLock: <A, E, R>(effect: Effect.Effect<A, E, R>) => Effect.Effect<void, E, R>;
}

/** Optional distributed lock preventing concurrent reconciler ticks across API replicas. */
export class ReconcilerLock extends Context.Service<ReconcilerLock, ReconcilerLockShape>()(
  "@metamorph/api/orchestrator/ReconcilerLock",
) {}

interface ReconcilerDeps {
  readonly config: OrchestratorConfigShape;
  readonly store: InstanceStoreShape;
  readonly registry: ProviderRegistryShape;
  readonly warmPool: WarmPoolStoreShape | undefined;
  readonly warmPoolManager: WarmPoolManager;
  readonly lifecycle: LifecycleManager;
  readonly terminateProviderSafely: (
    providerName: ProviderName,
    providerInstanceId: string,
  ) => Effect.Effect<void>;
}

/** Builds a single-pass reconciliation sweep for timeouts, warm-pool expiry, and orphan GPUs. */
export const makeReconcileOnce = ({
  config,
  store,
  registry,
  warmPool,
  warmPoolManager,
  lifecycle,
  terminateProviderSafely,
}: ReconcilerDeps): Effect.Effect<void, never> =>
  Effect.gen(function* () {
    const nowMs = yield* Clock.currentTimeMillis;
    const active = yield* store.listActive.pipe(Effect.orElseSucceed(() => []));
    const knownProviderKeys = new Set<string>();

    for (const item of active) {
      knownProviderKeys.add(`${item.provider}:${item.providerInstanceId}`);
      const ageS = (nowMs - item.createdAt.getTime()) / 1000;

      if (ageS > item.maxDurationS) {
        yield* lifecycle
          .finalizeSession(item, "stopped", "max_session_duration_exceeded")
          .pipe(Effect.ignore);
        continue;
      }

      if (
        (item.status === "provisioning" || item.status === "warming") &&
        ageS > lifecycle.effectiveStartupTimeoutS(item.modalities) + 15
      ) {
        yield* lifecycle
          .finalizeSession(item, "failed", "startup_timeout_reconciled")
          .pipe(Effect.ignore);
        continue;
      }

      if (
        item.status === "disconnect_grace" &&
        item.disconnectedAt !== null &&
        (nowMs - item.disconnectedAt.getTime()) / 1000 > item.disconnectTimeoutS + 15
      ) {
        yield* lifecycle
          .finalizeSession(item, "stopped", "disconnect_grace_timeout_reconciled")
          .pipe(Effect.ignore);
        continue;
      }

      if (
        item.status === "ready" &&
        item.readyAt !== null &&
        (nowMs - item.readyAt.getTime()) / 1000 > item.idleTimeoutS + 15
      ) {
        yield* lifecycle
          .finalizeSession(item, "stopped", "idle_timeout_reconciled")
          .pipe(Effect.ignore);
        continue;
      }

      // Freshly reclaimed warm-pool slots transiently report "stopped" while the provider
      // starts the container, so only treat "stopped" as terminal once past provisioning.
      yield* lifecycle.probeAndAdvanceInstance(item, nowMs, {
        stopOnProviderStopped: item.status !== "provisioning",
      });
    }

    const trackedWarmSlotsByKey = yield* warmPoolManager.reconcileWarmPool(
      nowMs,
      knownProviderKeys,
    );

    // Terminate orphan provider instances tagged as metamorph-* that have no active DB session
    // or tracked warm-pool standby entry
    for (const provider of registry.list()) {
      const managed = yield* provider.listManaged.pipe(Effect.orElseSucceed(() => []));
      for (const inst of managed) {
        const key = `${inst.provider}:${inst.providerInstanceId}`;
        const warmSlot = trackedWarmSlotsByKey.get(key);
        if (warmSlot && warmPool) {
          if (inst.status === "terminated" || inst.status === "failed") {
            yield* warmPool.remove(warmSlot.id).pipe(Effect.ignore);
            if (inst.status === "failed") {
              yield* terminateProviderSafely(inst.provider, inst.providerInstanceId);
            }
          }
          continue;
        }

        if (inst.status === "terminated") continue;
        if (knownProviderKeys.has(key)) continue;

        if (inst.instanceId !== null) {
          const dbRecord = yield* store
            .getById(inst.instanceId)
            .pipe(Effect.orElseSucceed(() => null));
          if (dbRecord && !TERMINAL_SESSION_STATUSES.has(dbRecord.status)) {
            continue;
          }
        }

        const ageS =
          inst.createdAtMs !== null
            ? (nowMs - inst.createdAtMs) / 1000
            : config.orphanGracePeriodS + 1;
        if (ageS > config.orphanGracePeriodS) {
          yield* Effect.logWarning(
            `Terminating orphan ${inst.provider} instance '${inst.providerInstanceId}' (instanceId=${inst.instanceId ?? "unknown"}, status=${inst.status})`,
          );
          yield* terminateProviderSafely(inst.provider, inst.providerInstanceId);
        }
      }
    }
  }).pipe(Effect.withSpan("EngineOrchestrator.reconcileOnce"));
