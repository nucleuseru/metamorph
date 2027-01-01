import {
  TERMINAL_SESSION_STATUSES,
  type Modality,
  type OrchestratedSessionStatus,
  type ProviderName,
  type SessionEvent,
  type VideoOrientation,
} from "@metamorph/shared";
import { Clock, Duration, Effect, type Scope } from "effect";
import { SecureRandom } from "effect/crypto";
import { Hex } from "effect/encoding";

import type { OrchestratorConfigShape } from "./config.ts";
import type { EngineClientShape } from "./engine-client.ts";
import {
  ActiveSessionConflictError,
  InstanceNotFoundError,
  InstanceStateError,
  ProviderUnavailableError,
} from "./errors.ts";
import type { OrchestratorEventBusShape } from "./events.ts";
import type { ProviderRegistryShape } from "./provider.ts";
import { buildEngineEnv, resolveHardwareProfile } from "./sizing.ts";
import type { EngineInstanceRecord, InstanceStoreShape } from "./store.ts";
import type { MachineTelemetryStoreShape } from "./telemetry.ts";
import type { WarmPoolManager } from "./warm-pool-manager.ts";
import { computeWarmPoolProfileKey, type WarmPoolStoreShape } from "./warm-pool.ts";

export interface ProvisionSessionInput {
  readonly userId: string;
  readonly modalities: ReadonlyArray<Modality>;
  readonly orientation?: VideoOrientation | undefined;
  readonly personaId?: string | null | undefined;
  readonly initialPrompt?: string | null | undefined;
  readonly initialRefImageUrl?: string | null | undefined;
  readonly initialRefAudioUrl?: string | null | undefined;
  readonly refImageAssetId?: string | null | undefined;
  readonly refAudioAssetId?: string | null | undefined;
  readonly providerOverride?: ProviderName | undefined;
  readonly imageOverride?: string | undefined;
  readonly instanceId?: string | undefined;
  readonly preferredRegions?: ReadonlyArray<string> | undefined;
}

type ControllableSessionRecord = Omit<EngineInstanceRecord, "httpUrl"> & {
  readonly httpUrl: string;
};

/** Computes elapsed active seconds and USD cost from billing rate and timestamps. */
function computeUsageCost(
  record: Pick<EngineInstanceRecord, "createdAt" | "hourlyRateUsd">,
  endedAt: Date,
): { readonly activeSeconds: number; readonly estimatedCostUsd: number } {
  const activeSeconds = Math.max(
    0,
    Math.round((endedAt.getTime() - record.createdAt.getTime()) / 1000),
  );
  const rate = record.hourlyRateUsd ?? 0;
  const estimatedCostUsd = Number(((activeSeconds / 3600) * rate).toFixed(6));
  return { activeSeconds, estimatedCostUsd };
}

export function toStatusEvent(
  record: EngineInstanceRecord,
  reason: string | null = record.failureReason,
): SessionEvent {
  return {
    type: "session_status",
    sessionId: record.id,
    status: record.status,
    httpUrl: record.httpUrl,
    tlsSupported: record.tlsSupported,
    timestamp: new Date().toISOString(),
    reason,
  };
}

/** Ensures a session and its backing engine instance are reachable over HTTP. */
export function assertSessionControllable(
  record: EngineInstanceRecord,
): Effect.Effect<ControllableSessionRecord, InstanceStateError> {
  if (
    !record.httpUrl ||
    (record.status !== "ready" &&
      record.status !== "active" &&
      record.status !== "disconnect_grace")
  ) {
    return Effect.fail(
      new InstanceStateError({
        instanceId: record.id,
        currentStatus: record.status,
        message: `Session '${record.id}' is not ready for control (status=${record.status}).`,
      }),
    );
  }
  return Effect.succeed({
    ...record,
    httpUrl: record.httpUrl,
  });
}

interface LifecycleDeps {
  readonly config: OrchestratorConfigShape;
  readonly store: InstanceStoreShape;
  readonly registry: ProviderRegistryShape;
  readonly engineClient: EngineClientShape;
  readonly eventBus: OrchestratorEventBusShape;
  readonly telemetry: MachineTelemetryStoreShape;
  readonly warmPool: WarmPoolStoreShape | undefined;
  readonly warmPoolManager: WarmPoolManager;
  readonly serviceScope: Scope.Scope;
  readonly terminateProviderSafely: (
    providerName: ProviderName,
    providerInstanceId: string,
  ) => Effect.Effect<void>;
}

/** Session provisioning, readiness watching, state probes, telemetry, and termination. */
export const makeLifecycleManager = ({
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
}: LifecycleDeps) => {
  const recordPullTelemetry = (record: EngineInstanceRecord, runningAtMs: number) => {
    if (!record.providerMachineId) return Effect.void;
    const imagePullS = Math.max(0, (runningAtMs - record.createdAt.getTime()) / 1000);
    return telemetry
      .recordImagePullCompleted({
        provider: record.provider,
        machineId: record.providerMachineId,
        hostId: record.providerHostId,
        image: record.image,
        imagePullS,
        at: new Date(runningAtMs),
      })
      .pipe(
        Effect.catch((err) =>
          Effect.logWarning(
            `Failed to record image pull telemetry for machine '${record.providerMachineId}': ${err.message}`,
          ),
        ),
      );
  };

  const recordReadyTelemetry = (
    record: EngineInstanceRecord,
    readyAtMs: number,
    runningAt: Date | null,
  ) => {
    if (!record.providerMachineId) return Effect.void;
    const baselineMs = runningAt ? runningAt.getTime() : record.createdAt.getTime();
    const warmupS = Math.max(0, (readyAtMs - baselineMs) / 1000);
    return telemetry
      .recordStartupReady({
        provider: record.provider,
        machineId: record.providerMachineId,
        hostId: record.providerHostId,
        image: record.image,
        warmupS,
        enableVideo: record.modalities.includes("video"),
        at: new Date(readyAtMs),
      })
      .pipe(
        Effect.catch((err) =>
          Effect.logWarning(
            `Failed to record startup ready telemetry for machine '${record.providerMachineId}': ${err.message}`,
          ),
        ),
      );
  };

  const recordFailureTelemetry = (record: EngineInstanceRecord, reason: string, nowMs: number) => {
    if (!record.providerMachineId) return Effect.void;
    return telemetry
      .recordStartupFailure({
        provider: record.provider,
        machineId: record.providerMachineId,
        hostId: record.providerHostId,
        image: record.image,
        reason,
        beforeRunning: record.runningAt === null,
        at: new Date(nowMs),
      })
      .pipe(
        Effect.catch((err) =>
          Effect.logWarning(
            `Failed to record startup failure telemetry for machine '${record.providerMachineId}': ${err.message}`,
          ),
        ),
      );
  };

  const effectiveStartupTimeoutS = (modalities: ReadonlyArray<Modality>): number =>
    modalities.includes("video") ? Math.max(config.startupTimeoutS, 1200) : config.startupTimeoutS;

  const finalizeSession = Effect.fn("EngineOrchestrator.finalizeSession")(function* (
    record: EngineInstanceRecord,
    status: "failed" | "stopped",
    reason: string,
  ) {
    const nowMillis = yield* Clock.currentTimeMillis;
    const endedAt = new Date(nowMillis);
    const parked =
      status === "stopped" ? yield* warmPoolManager.tryParkInWarmPool(record, endedAt) : false;
    if (!parked) {
      yield* terminateProviderSafely(record.provider, record.providerInstanceId);
    }
    if (status === "failed" && record.readyAt === null) {
      yield* recordFailureTelemetry(record, reason, nowMillis);
    }
    const usage = computeUsageCost(record, endedAt);
    const updated = yield* store.update(record.id, {
      status,
      failureReason: reason,
      endedAt,
      activeSeconds: usage.activeSeconds,
      estimatedCostUsd: usage.estimatedCostUsd,
    });
    const finalRecord = updated ?? {
      ...record,
      status,
      failureReason: reason,
      endedAt,
      ...usage,
    };
    yield* eventBus.publish({
      type: status === "failed" ? "session_failed" : "session_stopped",
      sessionId: finalRecord.id,
      reason,
      activeSeconds: finalRecord.activeSeconds,
      estimatedCostUsd: finalRecord.estimatedCostUsd,
      timestamp: endedAt.toISOString(),
    });
    return finalRecord;
  });

  const publishUpdatedState = (updated: EngineInstanceRecord, nowMs: number) =>
    updated.status === "ready" && updated.httpUrl
      ? eventBus.publish({
          type: "session_ready",
          sessionId: updated.id,
          status: updated.status,
          httpUrl: updated.httpUrl,
          tlsSupported: updated.tlsSupported,
          timestamp: (updated.readyAt ?? new Date(nowMs)).toISOString(),
        })
      : eventBus.publish(toStatusEvent(updated));

  const probeAndAdvanceInstance = Effect.fn("EngineOrchestrator.probeAndAdvanceInstance")(
    function* (
      record: EngineInstanceRecord,
      nowMs: number,
      options?: {
        readonly logFailures?: boolean;
        readonly failureAttempt?: { count: number };
        readonly stopOnProviderStopped?: boolean;
      },
    ) {
      let nextStatus: OrchestratedSessionStatus = record.status;
      let nextHttpUrl = record.httpUrl;
      let nextTls = record.tlsSupported;
      let runningAt = record.runningAt;
      let readyAt = record.readyAt;
      let changed = false;

      const provider = registry.get(record.provider);
      if (provider) {
        const pStatus = yield* provider.getStatus(record.providerInstanceId).pipe(Effect.result);
        if (pStatus._tag === "Success") {
          const ps = pStatus.success;
          if (options?.stopOnProviderStopped && ps.status === "stopped") {
            yield* finalizeSession(record, "stopped", "provider_stopped").pipe(Effect.ignore);
            return { record, aborted: true, promotedReady: false } as const;
          }
          if (ps.status === "failed" || ps.status === "terminated") {
            const reason =
              ps.status === "terminated" && options?.stopOnProviderStopped
                ? "provider_terminated"
                : `Provider reported ${ps.status}${ps.reason ? `: ${ps.reason}` : ""}`;
            const targetStatus =
              ps.status === "terminated" && options?.stopOnProviderStopped ? "stopped" : "failed";
            yield* finalizeSession(record, targetStatus, reason).pipe(Effect.ignore);
            return { record, aborted: true, promotedReady: false } as const;
          }
          if (
            (ps.httpUrl !== null && ps.httpUrl !== record.httpUrl) ||
            (ps.status === "running" && (record.status === "provisioning" || runningAt === null))
          ) {
            nextStatus = ps.status === "running" ? "warming" : record.status;
            nextHttpUrl = ps.httpUrl ?? record.httpUrl;
            nextTls = ps.tlsSupported;
            if (ps.status === "running" && runningAt === null) {
              runningAt = new Date(nowMs);
            }
            changed = true;
          }
        }
      }

      if (nextHttpUrl && (nextStatus === "provisioning" || nextStatus === "warming")) {
        const readyRes = yield* engineClient.ready(nextHttpUrl, record.id).pipe(Effect.result);
        if (readyRes._tag === "Success") {
          if (readyRes.success.ready) {
            nextStatus = "ready";
            readyAt = record.readyAt ?? new Date(nowMs);
            changed = true;
          } else if (
            readyRes.success.response.status === "warming" &&
            nextStatus === "provisioning"
          ) {
            nextStatus = "warming";
            changed = true;
          } else if (readyRes.success.response.status === "shutting_down") {
            const reason =
              readyRes.success.response.reason ?? "engine_shutting_down_during_startup";
            yield* finalizeSession(record, "failed", reason).pipe(Effect.ignore);
            return { record, aborted: true, promotedReady: false } as const;
          }
        } else if (options?.logFailures && options.failureAttempt && nextStatus === "warming") {
          options.failureAttempt.count += 1;
          if (options.failureAttempt.count === 1 || options.failureAttempt.count % 5 === 0) {
            yield* Effect.logWarning(
              `Readiness probe for session '${record.id}' (${nextHttpUrl}/ready) failed (attempt ${options.failureAttempt.count}): ${readyRes.failure.message}`,
            );
          }
        }
      }

      if (!changed) {
        return { record, aborted: false, promotedReady: false } as const;
      }

      const fresh = yield* store.getById(record.id).pipe(Effect.orElseSucceed(() => null));
      if (!fresh || (fresh.status !== "provisioning" && fresh.status !== "warming")) {
        return { record, aborted: true, promotedReady: false } as const;
      }
      const updated = yield* store
        .update(fresh.id, {
          status: nextStatus,
          httpUrl: nextHttpUrl,
          tlsSupported: nextTls,
          runningAt,
          readyAt,
        })
        .pipe(Effect.orElseSucceed(() => null));

      if (!updated) {
        return { record, aborted: false, promotedReady: false } as const;
      }

      if (fresh.runningAt === null && updated.runningAt !== null) {
        yield* recordPullTelemetry(updated, updated.runningAt.getTime());
      }
      if (fresh.readyAt === null && updated.readyAt !== null) {
        yield* recordReadyTelemetry(updated, updated.readyAt.getTime(), updated.runningAt);
      }

      yield* publishUpdatedState(updated, nowMs);
      return {
        record: updated,
        aborted: false,
        promotedReady: updated.status === "ready" && Boolean(updated.httpUrl),
      } as const;
    },
  );

  const watchReadiness = (
    initialRecord: EngineInstanceRecord,
    startupTimeoutS = config.startupTimeoutS,
  ) =>
    Effect.gen(function* () {
      const startedMs = yield* Clock.currentTimeMillis;
      const deadlineMs = startedMs + startupTimeoutS * 1000;
      const pollInterval = Duration.millis(Math.max(50, config.readinessPollIntervalMs));
      let current = initialRecord;
      const failureAttempt = { count: 0 };

      while (true) {
        const latest = yield* store.getById(current.id).pipe(Effect.orElseSucceed(() => null));
        if (
          !latest ||
          TERMINAL_SESSION_STATUSES.has(latest.status) ||
          latest.status === "stopping" ||
          latest.status === "ready" ||
          latest.status === "active" ||
          latest.status === "disconnect_grace"
        ) {
          return;
        }
        current = latest;

        const nowMs = yield* Clock.currentTimeMillis;
        if (nowMs >= deadlineMs) {
          yield* finalizeSession(
            current,
            "failed",
            `Instance startup timed out after ${startupTimeoutS}s`,
          ).pipe(Effect.ignore);
          return;
        }

        const step = yield* probeAndAdvanceInstance(current, nowMs, {
          logFailures: true,
          failureAttempt,
        });
        current = step.record;
        if (step.aborted || step.promotedReady) {
          return;
        }

        yield* Effect.sleep(pollInterval);
      }
    }).pipe(
      Effect.catchCause((cause) =>
        Effect.logWarning(
          `Readiness watcher for session '${initialRecord.id}' ended abnormally`,
          cause,
        ),
      ),
    );

  const getSession = Effect.fn("EngineOrchestrator.getSession")(function* (instanceId: string) {
    const found = yield* store.getById(instanceId);
    if (found === null) {
      return yield* new InstanceNotFoundError({ instanceId });
    }
    return found;
  });

  const getSessionForUser = Effect.fn("EngineOrchestrator.getSessionForUser")(function* (
    instanceId: string,
    userId: string,
  ) {
    const found = yield* getSession(instanceId);
    if (found.userId !== userId) {
      return yield* new InstanceNotFoundError({ instanceId });
    }
    return found;
  });

  const provisionSession = Effect.fn("EngineOrchestrator.provisionSession")(function* (
    input: ProvisionSessionInput,
  ) {
    const existing = yield* store.findActiveByUserId(input.userId);
    if (existing !== null) {
      return yield* new ActiveSessionConflictError({
        userId: input.userId,
        existingSessionId: existing.id,
        message: `User already has active session '${existing.id}' (${existing.status}).`,
      });
    }

    const uniqueModalities: Array<Modality> = [];
    for (const m of input.modalities) {
      if (!uniqueModalities.includes(m)) uniqueModalities.push(m);
    }
    if (uniqueModalities.length === 0) {
      return yield* new ProviderUnavailableError({
        provider: "local",
        message: "At least one modality ('voice' or 'video') must be requested.",
        retryable: false,
      });
    }

    const sessionId = input.instanceId ?? SecureRandom.uuidV4Unsafe();
    const preferredProvider = config.allowOverrides ? input.providerOverride : undefined;

    const hardware = resolveHardwareProfile({
      modalities: uniqueModalities,
      orientation: input.orientation,
      config,
      imageOverride: config.allowOverrides ? input.imageOverride : undefined,
    });

    const canUseWarmPool =
      warmPool !== undefined &&
      config.warmPoolMaxStopped > 0 &&
      config.warmPoolTtlS > 0 &&
      hardware.enableVideo &&
      !input.imageOverride;
    const profileKey = canUseWarmPool ? computeWarmPoolProfileKey(hardware) : null;

    const claimedWarmSlot =
      canUseWarmPool && profileKey
        ? yield* warmPoolManager.tryClaimWarmSlot({
            sessionId,
            profileKey,
            preferredProvider,
          })
        : null;

    let provisionedProvider: ProviderName;
    let provisionedInstanceId: string;
    let provisionedMachineId: string | null;
    let provisionedHostId: string | null;
    let provisionedGpuType: string;
    let provisionedHourlyRateUsd: number | null;
    let provisionedHttpUrl: string | null;
    let provisionedTlsSupported: boolean;
    let webhookSecret: string;
    let authAudience: string | null;
    let sessionProfileKey: string | null;

    if (claimedWarmSlot) {
      provisionedProvider = claimedWarmSlot.provider;
      provisionedInstanceId = claimedWarmSlot.providerInstanceId;
      provisionedMachineId = claimedWarmSlot.providerMachineId;
      provisionedHostId = claimedWarmSlot.providerHostId;
      provisionedGpuType = claimedWarmSlot.gpuType;
      provisionedHourlyRateUsd = claimedWarmSlot.hourlyRateUsd;
      provisionedHttpUrl = null;
      provisionedTlsSupported = false;
      webhookSecret = claimedWarmSlot.webhookSecret;
      authAudience = claimedWarmSlot.id;
      sessionProfileKey = claimedWarmSlot.profileKey;
    } else {
      const hasPoolableProvider =
        canUseWarmPool &&
        (preferredProvider !== undefined
          ? Boolean(registry.get(preferredProvider)?.stop && registry.get(preferredProvider)?.start)
          : registry.list().some((p) => Boolean(p.stop && p.start)));

      webhookSecret = Hex.encode(SecureRandom.randomBytesUnsafe(32));
      const webhookUrl = config.webhookBaseUrl
        ? `${config.webhookBaseUrl}/internal/webhooks/engine/${sessionId}`
        : undefined;

      const env = buildEngineEnv({
        instanceId: sessionId,
        userId: input.userId,
        hardware,
        webhookUrl,
        webhookSecret,
        config,
        idleTimeoutS: config.idleTimeoutS,
        disconnectTimeoutS: config.disconnectTimeoutS,
        initialPrompt: hardware.enableVideo ? (input.initialPrompt ?? undefined) : undefined,
        initialRefImageUrl: hardware.enableVideo
          ? (input.initialRefImageUrl ?? undefined)
          : undefined,
        initialRefAudioUrl: hardware.enableVoice
          ? (input.initialRefAudioUrl ?? undefined)
          : undefined,
        poolable: hasPoolableProvider,
      });

      const provisioned = yield* registry.provisionWithFailover(
        {
          instanceId: sessionId,
          userId: input.userId,
          modalities: uniqueModalities,
          hardware,
          env,
          ...(input.preferredRegions !== undefined
            ? { preferredRegions: input.preferredRegions }
            : {}),
        },
        preferredProvider,
      );

      const selectedProvider = registry.get(provisioned.provider);
      const isSlotPoolable =
        hasPoolableProvider && Boolean(selectedProvider?.stop && selectedProvider.start);

      provisionedProvider = provisioned.provider;
      provisionedInstanceId = provisioned.providerInstanceId;
      provisionedMachineId = provisioned.providerMachineId ?? null;
      provisionedHostId = provisioned.providerHostId ?? null;
      provisionedGpuType = provisioned.gpuType;
      provisionedHourlyRateUsd = provisioned.hourlyRateUsd;
      provisionedHttpUrl = provisioned.httpUrl;
      provisionedTlsSupported = provisioned.tlsSupported;
      authAudience = isSlotPoolable ? sessionId : null;
      sessionProfileKey = isSlotPoolable ? profileKey : null;
    }

    const record = yield* store
      .create({
        id: sessionId,
        userId: input.userId,
        personaId: input.personaId ?? null,
        status: "provisioning",
        modalities: uniqueModalities,
        provider: provisionedProvider,
        providerInstanceId: provisionedInstanceId,
        providerMachineId: provisionedMachineId,
        providerHostId: provisionedHostId,
        authAudience,
        profileKey: sessionProfileKey,
        gpuType: provisionedGpuType,
        image: hardware.image,
        httpUrl: provisionedHttpUrl,
        tlsSupported: provisionedTlsSupported,
        webhookSecret,
        hourlyRateUsd: provisionedHourlyRateUsd,
        idleTimeoutS: config.idleTimeoutS,
        disconnectTimeoutS: config.disconnectTimeoutS,
        maxDurationS: config.maxSessionDurationS,
        initialPrompt: input.initialPrompt ?? null,
        refImageAssetId: input.refImageAssetId ?? null,
        refAudioAssetId: input.refAudioAssetId ?? null,
      })
      .pipe(
        Effect.onError(() => terminateProviderSafely(provisionedProvider, provisionedInstanceId)),
      );

    yield* eventBus.publish(toStatusEvent(record));
    yield* Effect.forkIn(
      watchReadiness(record, effectiveStartupTimeoutS(uniqueModalities)),
      serviceScope,
    );

    return record;
  });

  const stopSession = Effect.fn("EngineOrchestrator.stopSession")(function* (
    instanceId: string,
    userId: string,
    options?: {
      readonly engineToken?: string | undefined;
      readonly reason?: string | undefined;
    },
  ) {
    const current = yield* getSessionForUser(instanceId, userId);
    if (TERMINAL_SESSION_STATUSES.has(current.status)) {
      return current;
    }

    const reason = options?.reason ?? "user_requested_stop";
    const stopping = yield* store.update(current.id, { status: "stopping" });
    const working = stopping ?? { ...current, status: "stopping" as const };
    yield* eventBus.publish(toStatusEvent(working, reason));

    if (working.httpUrl && options?.engineToken) {
      yield* engineClient
        .shutdown(working.httpUrl, working.id, options.engineToken)
        .pipe(
          Effect.catch((err) =>
            Effect.logWarning(
              `Best-effort engine /session/shutdown failed for '${working.id}': ${err.message}`,
            ),
          ),
        );
    }

    return yield* finalizeSession(working, "stopped", reason);
  });

  return {
    effectiveStartupTimeoutS,
    recordReadyTelemetry,
    finalizeSession,
    publishUpdatedState,
    probeAndAdvanceInstance,
    getSession,
    getSessionForUser,
    provisionSession,
    stopSession,
  };
};

export type LifecycleManager = ReturnType<typeof makeLifecycleManager>;
