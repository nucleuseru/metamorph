import type { ProviderName } from "@metamorph/shared";
import { Clock, Effect } from "effect";

import type { OrchestratorConfigShape } from "./config.ts";
import type { ProviderRegistryShape } from "./provider.ts";
import type { EngineInstanceRecord } from "./store.ts";
import type { WarmPoolRecord, WarmPoolStoreShape } from "./warm-pool.ts";

interface WarmPoolManagerDeps {
  readonly config: OrchestratorConfigShape;
  readonly registry: ProviderRegistryShape;
  readonly warmPool: WarmPoolStoreShape | undefined;
  readonly terminateProviderSafely: (
    providerName: ProviderName,
    providerInstanceId: string,
  ) => Effect.Effect<void>;
}

/** Encapsulates parking, reclaiming, and expiring stopped warm-standby GPU instances. */
export const makeWarmPoolManager = ({
  config,
  registry,
  warmPool,
  terminateProviderSafely,
}: WarmPoolManagerDeps) => {
  const tryParkInWarmPool = Effect.fn("EngineOrchestrator.tryParkInWarmPool")(function* (
    record: EngineInstanceRecord,
    endedAt: Date,
  ): Effect.fn.Return<boolean> {
    if (
      !warmPool ||
      config.warmPoolMaxStopped <= 0 ||
      config.warmPoolTtlS <= 0 ||
      record.readyAt === null ||
      record.authAudience === null ||
      record.profileKey === null
    ) {
      return false;
    }
    const provider = registry.get(record.provider);
    if (!provider?.stop || !provider.start) return false;

    const currentStandby = yield* warmPool.countStandby.pipe(
      Effect.orElseSucceed(() => config.warmPoolMaxStopped),
    );
    if (currentStandby >= config.warmPoolMaxStopped) {
      return false;
    }

    const stopRes = yield* provider.stop(record.providerInstanceId).pipe(Effect.result);
    if (stopRes._tag === "Failure") {
      yield* Effect.logWarning(
        `Failed to stop ${record.provider} instance '${record.providerInstanceId}' for warm pool; terminating instead: ${stopRes.failure.message}`,
      );
      return false;
    }

    const expiresAt = new Date(endedAt.getTime() + config.warmPoolTtlS * 1000);
    const addRes = yield* warmPool
      .add({
        id: record.authAudience,
        provider: record.provider,
        providerInstanceId: record.providerInstanceId,
        providerMachineId: record.providerMachineId,
        providerHostId: record.providerHostId,
        gpuType: record.gpuType,
        image: record.image,
        profileKey: record.profileKey,
        webhookSecret: record.webhookSecret,
        hourlyRateUsd: record.hourlyRateUsd,
        stoppedAt: endedAt,
        expiresAt,
      })
      .pipe(Effect.result);

    if (addRes._tag === "Failure") {
      yield* Effect.logWarning(
        `Failed to persist warm pool slot '${record.authAudience}'; terminating instance '${record.providerInstanceId}': ${addRes.failure.message}`,
      );
      return false;
    }

    yield* Effect.logInfo(
      `Parked ${record.provider} instance '${record.providerInstanceId}' in warm pool (slot=${record.authAudience}, ttl=${config.warmPoolTtlS}s)`,
    );
    return true;
  });

  const tryClaimWarmSlot = Effect.fn("EngineOrchestrator.tryClaimWarmSlot")(function* (params: {
    readonly sessionId: string;
    readonly profileKey: string;
    readonly preferredProvider: ProviderName | undefined;
  }): Effect.fn.Return<WarmPoolRecord | null> {
    if (!warmPool) return null;
    const candidateProviders =
      params.preferredProvider !== undefined
        ? [registry.get(params.preferredProvider)].filter((p): p is NonNullable<typeof p> =>
            Boolean(p?.stop && p.start),
          )
        : registry.list().filter((p) => Boolean(p.stop && p.start));

    const claimNowMs = yield* Clock.currentTimeMillis;
    for (const provider of candidateProviders) {
      if (!provider.start) continue;
      for (let attempt = 0; attempt < 3; attempt++) {
        const slot = yield* warmPool
          .claim({ provider: provider.name, profileKey: params.profileKey, nowMs: claimNowMs })
          .pipe(Effect.orElseSucceed(() => null));
        if (!slot) break;

        const startRes = yield* provider
          .start(slot.providerInstanceId, { sessionId: params.sessionId })
          .pipe(Effect.result);

        if (startRes._tag === "Success" && startRes.success.started) {
          yield* warmPool.remove(slot.id).pipe(Effect.ignore);
          yield* Effect.logInfo(
            `Reclaimed warm ${slot.provider} instance '${slot.providerInstanceId}' for session '${params.sessionId}' (slot=${slot.id})`,
          );
          return slot;
        }

        const reason =
          startRes._tag === "Failure"
            ? startRes.failure.message
            : (startRes.success.reason ?? "unavailable");
        yield* Effect.logWarning(
          `Warm pool instance '${slot.providerInstanceId}' could not restart (${reason}); evicting and terminating`,
        );
        yield* warmPool.remove(slot.id).pipe(Effect.ignore);
        yield* terminateProviderSafely(slot.provider, slot.providerInstanceId);
      }
    }
    return null;
  });

  const reconcileWarmPool = Effect.fn("EngineOrchestrator.reconcileWarmPool")(function* (
    nowMs: number,
    knownProviderKeys: Set<string>,
  ) {
    const trackedWarmSlotsByKey = new Map<string, WarmPoolRecord>();
    if (!warmPool) return trackedWarmSlotsByKey;

    const allWarm = yield* warmPool.listAll.pipe(Effect.orElseSucceed(() => []));
    let standbyKept = 0;
    for (const slot of allWarm) {
      const isExpired = slot.expiresAt.getTime() <= nowMs;
      const isStaleClaim = slot.status === "claiming" && nowMs - slot.updatedAt.getTime() > 60_000;
      const isExcessStandby = slot.status === "standby" && standbyKept >= config.warmPoolMaxStopped;

      if (isExpired || isStaleClaim || isExcessStandby) {
        const reason = isExpired
          ? "ttl_expired"
          : isStaleClaim
            ? "stale_claim"
            : "pool_cap_exceeded";
        yield* Effect.logInfo(
          `Terminating warm pool ${slot.provider} instance '${slot.providerInstanceId}' (slot=${slot.id}, reason=${reason})`,
        );
        yield* warmPool.remove(slot.id).pipe(Effect.ignore);
        yield* terminateProviderSafely(slot.provider, slot.providerInstanceId);
        continue;
      }

      if (slot.status === "standby") standbyKept += 1;
      const key = `${slot.provider}:${slot.providerInstanceId}`;
      knownProviderKeys.add(key);
      trackedWarmSlotsByKey.set(key, slot);
    }

    return trackedWarmSlotsByKey;
  });

  return {
    tryParkInWarmPool,
    tryClaimWarmSlot,
    reconcileWarmPool,
  };
};

export type WarmPoolManager = ReturnType<typeof makeWarmPoolManager>;
