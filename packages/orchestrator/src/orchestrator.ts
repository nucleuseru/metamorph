import {
  TERMINAL_SESSION_STATUSES,
  type Modality,
  type OrchestratedSessionStatus,
  type ProviderName,
  type QualityTier,
  type SessionEvent,
} from "@metamorph/shared";
import { Clock, Context, Duration, Effect, Layer, Schedule } from "effect";
import { Mac, SecureRandom } from "effect/crypto";
import { Hex } from "effect/encoding";

import { OrchestratorConfig } from "./config.ts";
import { EngineClient } from "./engine-client.ts";
import {
  ActiveSessionConflictError,
  InstanceNotFoundError,
  InstanceStateError,
  NoCapacityError,
  ProviderUnavailableError,
  StoreError,
  WebhookVerificationError,
} from "./errors.ts";
import { OrchestratorEventBus } from "./events.ts";
import { ProviderRegistry } from "./provider.ts";
import { buildEngineEnv, resolveHardwareProfile } from "./sizing.ts";
import { InstanceStore, type EngineInstanceRecord, type ModalityInstanceRecord } from "./store.ts";
import { parseWebhookEvent, verifyWebhookSignature } from "./webhooks.ts";

export interface ProvisionSessionInput {
  readonly userId: string;
  readonly modalities: ReadonlyArray<Modality>;
  readonly quality: QualityTier;
  readonly personaId?: string | null | undefined;
  readonly initialPrompt?: string | null | undefined;
  readonly initialRefImageUrl?: string | null | undefined;
  readonly initialRefAudioUrl?: string | null | undefined;
  readonly refImageAssetId?: string | null | undefined;
  readonly refAudioAssetId?: string | null | undefined;
  readonly compileCacheUrl?: string | undefined;
  readonly providerOverride?: ProviderName | undefined;
  readonly gpuTypeOverride?: string | undefined;
  readonly imageOverride?: string | undefined;
  readonly instanceId?: string | undefined;
}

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
      readonly engineTokens?: Partial<Record<Modality, string>> | undefined;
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
  readonly reconcileOnce: Effect.Effect<void, never>;
}

/** Computes elapsed active seconds and USD cost from billing rate and timestamps. */
export function computeUsageCost(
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
    wsUrl: record.wsUrl,
    tlsSupported: record.tlsSupported,
    timestamp: new Date().toISOString(),
    reason,
  };
}

/** Derives the aggregate session status from all backing per-modality instances. */
export function deriveAggregateStatus(
  instances: ReadonlyArray<ModalityInstanceRecord>,
): OrchestratedSessionStatus {
  if (instances.some((i) => i.status === "failed")) return "failed";
  if (instances.some((i) => i.status === "stopped")) return "stopped";
  if (instances.some((i) => i.status === "stopping")) return "stopping";
  if (instances.some((i) => i.status === "provisioning")) return "provisioning";
  if (instances.some((i) => i.status === "warming")) return "warming";
  if (instances.some((i) => i.status === "active")) return "active";
  if (instances.some((i) => i.status === "disconnect_grace")) return "disconnect_grace";
  return "ready";
}

function selectPrimaryInstance(
  instances: ReadonlyArray<ModalityInstanceRecord>,
): ModalityInstanceRecord {
  return instances.find((i) => i.modality === "video") ?? instances[0]!;
}

function sumHourlyRates(instances: ReadonlyArray<ModalityInstanceRecord>): number | null {
  let hasRate = false;
  let total = 0;
  for (const inst of instances) {
    if (inst.hourlyRateUsd !== null) {
      hasRate = true;
      total += inst.hourlyRateUsd;
    }
  }
  return hasRate ? Number(total.toFixed(6)) : null;
}

function replaceInstance(
  instances: ReadonlyArray<ModalityInstanceRecord>,
  updated: ModalityInstanceRecord,
): ReadonlyArray<ModalityInstanceRecord> {
  return instances.map((inst) => (inst.instanceId === updated.instanceId ? updated : inst));
}

export class EngineOrchestrator extends Context.Service<
  EngineOrchestrator,
  EngineOrchestratorShape
>()("@metamorph/orchestrator/EngineOrchestrator") {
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

      const terminateAllInstances = (instances: ReadonlyArray<ModalityInstanceRecord>) =>
        Effect.forEach(
          instances,
          (inst) => terminateProviderSafely(inst.provider, inst.providerInstanceId),
          { concurrency: "unbounded", discard: true },
        );

      const failAndCleanup = Effect.fn("EngineOrchestrator.failAndCleanup")(function* (
        record: EngineInstanceRecord,
        reason: string,
      ) {
        yield* terminateAllInstances(record.instances);
        const nowMillis = yield* Clock.currentTimeMillis;
        const endedAt = new Date(nowMillis);
        const usage = computeUsageCost(record, endedAt);
        const failedInstances = record.instances.map((inst) => ({
          ...inst,
          status: "failed" as const,
          failureReason: inst.failureReason ?? reason,
          endedAt: inst.endedAt ?? endedAt,
        }));
        const updated = yield* store.update(record.id, {
          status: "failed",
          failureReason: reason,
          endedAt,
          activeSeconds: usage.activeSeconds,
          estimatedCostUsd: usage.estimatedCostUsd,
          instances: failedInstances,
        });
        const finalRecord = updated ?? {
          ...record,
          status: "failed" as const,
          failureReason: reason,
          endedAt,
          instances: failedInstances,
          ...usage,
        };
        yield* eventBus.publish({
          type: "session_failed",
          sessionId: finalRecord.id,
          reason,
          activeSeconds: finalRecord.activeSeconds,
          estimatedCostUsd: finalRecord.estimatedCostUsd,
          timestamp: endedAt.toISOString(),
        });
        return finalRecord;
      });

      const stopAndCleanup = Effect.fn("EngineOrchestrator.stopAndCleanup")(function* (
        record: EngineInstanceRecord,
        reason: string,
      ) {
        yield* terminateAllInstances(record.instances);
        const nowMillis = yield* Clock.currentTimeMillis;
        const endedAt = new Date(nowMillis);
        const usage = computeUsageCost(record, endedAt);
        const stoppedInstances = record.instances.map((inst) => ({
          ...inst,
          status: "stopped" as const,
          failureReason: inst.failureReason ?? reason,
          endedAt: inst.endedAt ?? endedAt,
        }));
        const updated = yield* store.update(record.id, {
          status: "stopped",
          failureReason: reason,
          endedAt,
          activeSeconds: usage.activeSeconds,
          estimatedCostUsd: usage.estimatedCostUsd,
          instances: stoppedInstances,
        });
        const finalRecord = updated ?? {
          ...record,
          status: "stopped" as const,
          failureReason: reason,
          endedAt,
          instances: stoppedInstances,
          ...usage,
        };
        yield* eventBus.publish({
          type: "session_stopped",
          sessionId: finalRecord.id,
          reason,
          activeSeconds: finalRecord.activeSeconds,
          estimatedCostUsd: finalRecord.estimatedCostUsd,
          timestamp: endedAt.toISOString(),
        });
        return finalRecord;
      });

      const watchReadiness = (
        initialRecord: EngineInstanceRecord,
        startupTimeoutS = config.startupTimeoutS,
      ) =>
        Effect.gen(function* () {
          const startedMs = yield* Clock.currentTimeMillis;
          const deadlineMs = startedMs + startupTimeoutS * 1000;
          const pollInterval = Duration.millis(Math.max(50, config.readinessPollIntervalMs));
          let current = initialRecord;
          const readyFailureCounts = new Map<string, number>();

          while (true) {
            const latest = yield* store.getById(current.id).pipe(Effect.orElseSucceed(() => null));
            if (
              !latest ||
              TERMINAL_SESSION_STATUSES.has(latest.status) ||
              latest.status === "stopping"
            ) {
              return;
            }
            current = latest;

            if (
              current.status === "ready" ||
              current.status === "active" ||
              current.status === "disconnect_grace"
            ) {
              return;
            }

            const nowMs = yield* Clock.currentTimeMillis;
            if (nowMs >= deadlineMs) {
              yield* failAndCleanup(
                current,
                `Instance startup timed out after ${startupTimeoutS}s`,
              ).pipe(Effect.ignore);
              return;
            }

            let nextInstances = [...current.instances];
            let changed = false;

            for (let idx = 0; idx < nextInstances.length; idx++) {
              let inst = nextInstances[idx]!;
              if (inst.status !== "provisioning" && inst.status !== "warming") {
                continue;
              }

              const provider = registry.get(inst.provider);
              if (provider) {
                const pStatus = yield* provider
                  .getStatus(inst.providerInstanceId)
                  .pipe(Effect.result);
                if (pStatus._tag === "Success") {
                  const ps = pStatus.success;
                  if (ps.status === "failed" || ps.status === "terminated") {
                    yield* failAndCleanup(
                      current,
                      `Provider reported ${ps.status} for ${inst.modality}${ps.reason ? `: ${ps.reason}` : ""}`,
                    ).pipe(Effect.ignore);
                    return;
                  }
                  if (
                    (ps.httpUrl !== null && ps.httpUrl !== inst.httpUrl) ||
                    (ps.wsUrl !== null && ps.wsUrl !== inst.wsUrl) ||
                    (ps.status === "running" && inst.status === "provisioning")
                  ) {
                    inst = {
                      ...inst,
                      status:
                        ps.status === "running" && inst.status === "provisioning"
                          ? "warming"
                          : inst.status,
                      httpUrl: ps.httpUrl ?? inst.httpUrl,
                      wsUrl: ps.wsUrl ?? inst.wsUrl,
                      tlsSupported: ps.tlsSupported,
                    };
                    nextInstances[idx] = inst;
                    changed = true;
                  }
                }
              }

              if (inst.httpUrl) {
                const readyRes = yield* engineClient
                  .ready(inst.httpUrl, inst.instanceId)
                  .pipe(Effect.result);
                if (readyRes._tag === "Success") {
                  if (readyRes.success.ready && inst.wsUrl) {
                    const readyTimeMs = yield* Clock.currentTimeMillis;
                    inst = {
                      ...inst,
                      status: "ready",
                      readyAt: inst.readyAt ?? new Date(readyTimeMs),
                    };
                    nextInstances[idx] = inst;
                    changed = true;
                  } else if (
                    readyRes.success.response.status === "warming" &&
                    inst.status === "provisioning"
                  ) {
                    inst = { ...inst, status: "warming" };
                    nextInstances[idx] = inst;
                    changed = true;
                  } else if (readyRes.success.response.status === "shutting_down") {
                    const reason =
                      readyRes.success.response.reason ?? "engine_shutting_down_during_startup";
                    yield* failAndCleanup(current, reason).pipe(Effect.ignore);
                    return;
                  }
                } else if (inst.status === "warming") {
                  const count = (readyFailureCounts.get(inst.instanceId) ?? 0) + 1;
                  readyFailureCounts.set(inst.instanceId, count);
                  if (count === 1 || count % 5 === 0) {
                    yield* Effect.logWarning(
                      `Readiness probe for session '${current.id}' (${inst.modality}: ${inst.httpUrl}/ready) failed (attempt ${count}): ${readyRes.failure.message}`,
                    );
                  }
                }
              }
            }

            if (changed) {
              const fresh = yield* store.getById(current.id).pipe(Effect.orElseSucceed(() => null));
              if (!fresh || (fresh.status !== "provisioning" && fresh.status !== "warming")) {
                return;
              }
              // Merge our polled updates with any concurrent webhook updates on other instances
              const mergedInstances = fresh.instances.map((freshInst) => {
                const polled = nextInstances.find((n) => n.instanceId === freshInst.instanceId);
                if (!polled) return freshInst;
                if (freshInst.status !== "provisioning" && freshInst.status !== "warming") {
                  return freshInst;
                }
                return polled;
              });
              const nextStatus = deriveAggregateStatus(mergedInstances);
              const primary = selectPrimaryInstance(mergedInstances);
              const readyAt =
                nextStatus === "ready"
                  ? (fresh.readyAt ?? new Date(yield* Clock.currentTimeMillis))
                  : fresh.readyAt;

              const updated = yield* store
                .update(fresh.id, {
                  status: nextStatus,
                  httpUrl: primary.httpUrl,
                  wsUrl: primary.wsUrl,
                  tlsSupported: primary.tlsSupported,
                  readyAt,
                  instances: mergedInstances,
                })
                .pipe(Effect.orElseSucceed(() => null));

              if (updated) {
                current = updated;
                if (updated.status === "ready" && updated.httpUrl && updated.wsUrl) {
                  yield* eventBus.publish({
                    type: "session_ready",
                    sessionId: updated.id,
                    status: updated.status,
                    httpUrl: updated.httpUrl,
                    wsUrl: updated.wsUrl,
                    tlsSupported: updated.tlsSupported,
                    timestamp: (updated.readyAt ?? new Date()).toISOString(),
                  });
                  return;
                }
                yield* eventBus.publish(toStatusEvent(updated));
              }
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

      const provisionSession: EngineOrchestratorShape["provisionSession"] = Effect.fn(
        "EngineOrchestrator.provisionSession",
      )(function* (input: ProvisionSessionInput) {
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
          if (!uniqueModalities.includes(m)) {
            uniqueModalities.push(m);
          }
        }
        if (uniqueModalities.length === 0) {
          return yield* new ProviderUnavailableError({
            provider: "local",
            message: "At least one modality ('voice' or 'video') must be requested.",
            retryable: false,
          });
        }

        const sessionId = input.instanceId ?? SecureRandom.uuidV4Unsafe();
        const isDualModality = uniqueModalities.length > 1;
        const preferredProvider = config.allowOverrides ? input.providerOverride : undefined;

        const effectiveStartupTimeoutS =
          uniqueModalities.includes("video") && !input.compileCacheUrl
            ? Math.max(config.startupTimeoutS, 1200)
            : config.startupTimeoutS;

        const provisionedInstances: Array<ModalityInstanceRecord> = [];

        const provisionOne = (modality: Modality) =>
          Effect.gen(function* () {
            const childInstanceId = isDualModality ? `${sessionId}-${modality}` : sessionId;
            const hardware = resolveHardwareProfile({
              modality,
              quality: input.quality,
              config,
              gpuTypeOverride:
                config.allowOverrides && (!isDualModality || modality === "video")
                  ? input.gpuTypeOverride
                  : undefined,
              imageOverride:
                config.allowOverrides && !isDualModality ? input.imageOverride : undefined,
            });

            const secretBytes = SecureRandom.randomBytesUnsafe(32);
            const webhookSecret = Hex.encode(secretBytes);
            const webhookUrl = config.webhookBaseUrl
              ? `${config.webhookBaseUrl}/internal/webhooks/engine/${childInstanceId}`
              : undefined;

            // In dual-modality sessions, keep the fast-booting voice engine alive while the
            // heavier video engine finishes warming up.
            const effectiveIdleTimeoutS =
              isDualModality && modality === "voice"
                ? Math.max(config.idleTimeoutS, effectiveStartupTimeoutS)
                : config.idleTimeoutS;

            const env = buildEngineEnv({
              instanceId: childInstanceId,
              userId: input.userId,
              hardware,
              webhookUrl,
              webhookSecret,
              config,
              idleTimeoutS: effectiveIdleTimeoutS,
              disconnectTimeoutS: config.disconnectTimeoutS,
              initialPrompt: modality === "video" ? (input.initialPrompt ?? undefined) : undefined,
              initialRefImageUrl:
                modality === "video" ? (input.initialRefImageUrl ?? undefined) : undefined,
              initialRefAudioUrl:
                modality === "voice" ? (input.initialRefAudioUrl ?? undefined) : undefined,
              compileCacheUrl: modality === "video" ? input.compileCacheUrl : undefined,
            });

            const provisioned = yield* registry.provisionWithFailover(
              {
                instanceId: childInstanceId,
                userId: input.userId,
                modality,
                quality: input.quality,
                hardware,
                env,
              },
              preferredProvider,
            );

            const rec: ModalityInstanceRecord = {
              instanceId: childInstanceId,
              modality,
              status: "provisioning",
              provider: provisioned.provider,
              providerInstanceId: provisioned.providerInstanceId,
              gpuType: provisioned.gpuType,
              image: hardware.image,
              httpUrl: provisioned.httpUrl,
              wsUrl: provisioned.wsUrl,
              tlsSupported: provisioned.tlsSupported,
              webhookSecret,
              hourlyRateUsd: provisioned.hourlyRateUsd,
              failureReason: null,
              readyAt: null,
              connectedAt: null,
              disconnectedAt: null,
              endedAt: null,
            };
            provisionedInstances.push(rec);
            return rec;
          });

        const instances = yield* Effect.forEach(uniqueModalities, provisionOne, {
          concurrency: "unbounded",
        }).pipe(Effect.onError(() => terminateAllInstances(provisionedInstances)));

        const primary = selectPrimaryInstance(instances);
        const totalHourlyRateUsd = sumHourlyRates(instances);

        const record = yield* store
          .create({
            id: sessionId,
            userId: input.userId,
            personaId: input.personaId ?? null,
            status: "provisioning",
            modalities: uniqueModalities,
            quality: input.quality,
            provider: primary.provider,
            providerInstanceId: primary.providerInstanceId,
            gpuType: primary.gpuType,
            image: primary.image,
            httpUrl: primary.httpUrl,
            wsUrl: primary.wsUrl,
            tlsSupported: primary.tlsSupported,
            webhookSecret: primary.webhookSecret,
            hourlyRateUsd: totalHourlyRateUsd,
            idleTimeoutS: config.idleTimeoutS,
            disconnectTimeoutS: config.disconnectTimeoutS,
            maxDurationS: config.maxSessionDurationS,
            initialPrompt: input.initialPrompt ?? null,
            refImageAssetId: input.refImageAssetId ?? null,
            refAudioAssetId: input.refAudioAssetId ?? null,
            instances,
          })
          .pipe(Effect.onError(() => terminateAllInstances(instances)));

        yield* eventBus.publish(toStatusEvent(record));
        yield* Effect.forkIn(watchReadiness(record, effectiveStartupTimeoutS), serviceScope);

        return record;
      });

      const getSession: EngineOrchestratorShape["getSession"] = Effect.fn(
        "EngineOrchestrator.getSession",
      )(function* (instanceId: string) {
        const found = yield* store.getById(instanceId);
        if (found === null) {
          return yield* new InstanceNotFoundError({ instanceId });
        }
        return found;
      });

      const getSessionForUser: EngineOrchestratorShape["getSessionForUser"] = Effect.fn(
        "EngineOrchestrator.getSessionForUser",
      )(function* (instanceId: string, userId: string) {
        const found = yield* getSession(instanceId);
        if (found.userId !== userId) {
          return yield* new InstanceNotFoundError({ instanceId });
        }
        return found;
      });

      const getActiveSessionForUser: EngineOrchestratorShape["getActiveSessionForUser"] = (
        userId: string,
      ) => store.findActiveByUserId(userId);

      const listUserSessions: EngineOrchestratorShape["listUserSessions"] = (userId, options) =>
        store.listByUserId(userId, options);

      const stopSession: EngineOrchestratorShape["stopSession"] = Effect.fn(
        "EngineOrchestrator.stopSession",
      )(function* (
        instanceId: string,
        userId: string,
        options?: {
          readonly engineToken?: string | undefined;
          readonly engineTokens?: Partial<Record<Modality, string>> | undefined;
          readonly reason?: string | undefined;
        },
      ) {
        const current = yield* getSessionForUser(instanceId, userId);
        if (TERMINAL_SESSION_STATUSES.has(current.status)) {
          return current;
        }

        const reason = options?.reason ?? "user_requested_stop";
        const stoppingInstances = current.instances.map((inst) => ({
          ...inst,
          status: "stopping" as const,
        }));
        const stopping = yield* store.update(current.id, {
          status: "stopping",
          instances: stoppingInstances,
        });
        const working = stopping ?? {
          ...current,
          status: "stopping" as const,
          instances: stoppingInstances,
        };
        yield* eventBus.publish(toStatusEvent(working, reason));

        yield* Effect.forEach(
          working.instances,
          (inst) => {
            const token =
              options?.engineTokens?.[inst.modality] ??
              (working.instances.length === 1 ? options?.engineToken : undefined);
            if (!inst.httpUrl || !token) return Effect.void;
            return engineClient
              .shutdown(inst.httpUrl, inst.instanceId, token)
              .pipe(
                Effect.catch((err) =>
                  Effect.logWarning(
                    `Best-effort engine /session/shutdown failed for '${inst.instanceId}': ${err.message}`,
                  ),
                ),
              );
          },
          { concurrency: "unbounded", discard: true },
        );

        return yield* stopAndCleanup(working, reason);
      });

      const handleWebhook: EngineOrchestratorShape["handleWebhook"] = Effect.fn(
        "EngineOrchestrator.handleWebhook",
      )(function* (instanceId: string, rawBody: Uint8Array, signatureHeader: string | undefined) {
        const record = yield* store.getByEngineInstanceId(instanceId);
        if (record === null) {
          return yield* new InstanceNotFoundError({ instanceId });
        }

        const targetInst = record.instances.find((inst) => inst.instanceId === instanceId);
        if (!targetInst) {
          return yield* new InstanceNotFoundError({ instanceId });
        }

        yield* verifyWebhookSignature(rawBody, signatureHeader, targetInst.webhookSecret).pipe(
          Effect.provideService(Mac.Mac, mac),
        );
        const event = yield* parseWebhookEvent(rawBody);

        if (event.instance_id !== instanceId) {
          return yield* new WebhookVerificationError({
            message: `Webhook instance_id '${event.instance_id}' does not match route '${instanceId}'.`,
          });
        }

        if (TERMINAL_SESSION_STATUSES.has(record.status)) {
          return record;
        }

        const nowMs = yield* Clock.currentTimeMillis;
        const now = new Date(nowMs);

        if (event.event === "ready") {
          const canTransitionToReady =
            targetInst.status === "provisioning" || targetInst.status === "warming";
          if (!canTransitionToReady) {
            return record;
          }
          // Fast-booting pods (e.g. bundled voice images) can send the outbound `ready`
          // webhook before the provider's inbound HTTPS/WSS proxy is routable. Verify
          // `/ready` through `targetInst.httpUrl` first; if unreachable, stay `warming` and
          // let `watchReadiness` promote to `ready` once the external proxy routes traffic.
          if (targetInst.httpUrl) {
            const probe = yield* engineClient
              .ready(targetInst.httpUrl, targetInst.instanceId)
              .pipe(Effect.result);
            if (probe._tag === "Failure" || !probe.success.ready) {
              yield* Effect.logWarning(
                `Engine '${targetInst.instanceId}' sent 'ready' webhook before ${targetInst.httpUrl}/ready was reachable; waiting for readiness watcher`,
              );
              if (targetInst.status === "provisioning") {
                const nextInstances = replaceInstance(record.instances, {
                  ...targetInst,
                  status: "warming",
                });
                const nextStatus = deriveAggregateStatus(nextInstances);
                const warming = yield* store.update(record.id, {
                  status: nextStatus,
                  instances: nextInstances,
                });
                const res = warming ?? record;
                yield* eventBus.publish(toStatusEvent(res));
                return res;
              }
              return record;
            }
          }

          const nextInstances = replaceInstance(record.instances, {
            ...targetInst,
            status: "ready",
            readyAt: targetInst.readyAt ?? now,
          });
          const nextStatus = deriveAggregateStatus(nextInstances);
          const updated = yield* store.update(record.id, {
            status: nextStatus,
            readyAt: nextStatus === "ready" ? (record.readyAt ?? now) : record.readyAt,
            instances: nextInstances,
          });
          const res = updated ?? record;
          if (res.httpUrl && res.wsUrl && res.status === "ready") {
            yield* eventBus.publish({
              type: "session_ready",
              sessionId: res.id,
              status: res.status,
              httpUrl: res.httpUrl,
              wsUrl: res.wsUrl,
              tlsSupported: res.tlsSupported,
              timestamp: now.toISOString(),
            });
          } else {
            yield* eventBus.publish(toStatusEvent(res));
          }
          return res;
        }

        if (event.event === "connected") {
          const nextInstances = replaceInstance(record.instances, {
            ...targetInst,
            status: "active",
            connectedAt: targetInst.connectedAt ?? now,
            disconnectedAt: null,
          });
          const nextStatus = deriveAggregateStatus(nextInstances);
          const updated = yield* store.update(record.id, {
            status: nextStatus,
            connectedAt: record.connectedAt ?? now,
            disconnectedAt: nextStatus === "active" ? null : record.disconnectedAt,
            instances: nextInstances,
          });
          const res = updated ?? record;
          yield* eventBus.publish(toStatusEvent(res));
          return res;
        }

        if (event.event === "disconnected") {
          if (record.status === "stopping") return record;
          const nextInstances = replaceInstance(record.instances, {
            ...targetInst,
            status: "disconnect_grace",
            disconnectedAt: now,
          });
          const nextStatus = deriveAggregateStatus(nextInstances);
          const updated = yield* store.update(record.id, {
            status: nextStatus,
            disconnectedAt: nextStatus === "disconnect_grace" ? now : record.disconnectedAt,
            instances: nextInstances,
          });
          const res = updated ?? record;
          yield* eventBus.publish(toStatusEvent(res, event.reason ?? "client_disconnected"));
          return res;
        }

        // shutting_down: surface startup failures as `failed` instead of silently stopping
        const shutdownReason = event.reason ?? "engine_shutting_down";
        if (
          targetInst.status === "provisioning" ||
          targetInst.status === "warming" ||
          record.status === "provisioning" ||
          record.status === "warming" ||
          shutdownReason.startsWith("startup_failed")
        ) {
          return yield* failAndCleanup(record, shutdownReason);
        }
        return yield* stopAndCleanup(record, shutdownReason);
      });

      const reconcileOnce: EngineOrchestratorShape["reconcileOnce"] = Effect.gen(function* () {
        const nowMs = yield* Clock.currentTimeMillis;
        const active = yield* store.listActive.pipe(Effect.orElseSucceed(() => []));
        const knownProviderKeys = new Set<string>();

        for (const item of active) {
          for (const inst of item.instances) {
            knownProviderKeys.add(`${inst.provider}:${inst.providerInstanceId}`);
          }
          const ageS = (nowMs - item.createdAt.getTime()) / 1000;

          if (ageS > item.maxDurationS) {
            yield* stopAndCleanup(item, "max_session_duration_exceeded").pipe(Effect.ignore);
            continue;
          }

          const maxStartupTimeoutS = item.modalities.includes("video")
            ? Math.max(config.startupTimeoutS, 1200)
            : config.startupTimeoutS;
          if (
            (item.status === "provisioning" || item.status === "warming") &&
            ageS > maxStartupTimeoutS + 15
          ) {
            yield* failAndCleanup(item, "startup_timeout_reconciled").pipe(Effect.ignore);
            continue;
          }

          if (
            item.status === "disconnect_grace" &&
            item.disconnectedAt !== null &&
            (nowMs - item.disconnectedAt.getTime()) / 1000 > item.disconnectTimeoutS + 15
          ) {
            yield* stopAndCleanup(item, "disconnect_grace_timeout_reconciled").pipe(Effect.ignore);
            continue;
          }

          if (
            item.status === "ready" &&
            item.readyAt !== null &&
            (nowMs - item.readyAt.getTime()) / 1000 > item.idleTimeoutS + 15
          ) {
            yield* stopAndCleanup(item, "idle_timeout_reconciled").pipe(Effect.ignore);
            continue;
          }

          let nextInstances = [...item.instances];
          let changed = false;
          let aborted = false;

          for (let idx = 0; idx < nextInstances.length; idx++) {
            let inst = nextInstances[idx]!;
            const provider = registry.get(inst.provider);
            if (provider) {
              const pStatus = yield* provider
                .getStatus(inst.providerInstanceId)
                .pipe(Effect.result);
              if (pStatus._tag === "Success") {
                const ps = pStatus.success;
                if (ps.status === "terminated" || ps.status === "stopped") {
                  yield* stopAndCleanup(item, `provider_${ps.status}`).pipe(Effect.ignore);
                  aborted = true;
                  break;
                } else if (ps.status === "failed") {
                  yield* failAndCleanup(
                    item,
                    `provider_failed${ps.reason ? `: ${ps.reason}` : ""}`,
                  ).pipe(Effect.ignore);
                  aborted = true;
                  break;
                } else if (
                  (ps.httpUrl !== null && inst.httpUrl === null) ||
                  (ps.wsUrl !== null && inst.wsUrl === null)
                ) {
                  inst = {
                    ...inst,
                    httpUrl: ps.httpUrl ?? inst.httpUrl,
                    wsUrl: ps.wsUrl ?? inst.wsUrl,
                    tlsSupported: ps.tlsSupported,
                  };
                  nextInstances[idx] = inst;
                  changed = true;
                }
              }
            }

            // Recover provisioning/warming instances even if the API restarted mid-boot
            if (
              (inst.status === "provisioning" || inst.status === "warming") &&
              inst.httpUrl &&
              inst.wsUrl
            ) {
              const probe = yield* engineClient
                .ready(inst.httpUrl, inst.instanceId)
                .pipe(Effect.result);
              if (probe._tag === "Success" && probe.success.ready) {
                inst = {
                  ...inst,
                  status: "ready",
                  readyAt: inst.readyAt ?? new Date(nowMs),
                };
                nextInstances[idx] = inst;
                changed = true;
              }
            }
          }

          if (!aborted && changed) {
            const nextStatus = deriveAggregateStatus(nextInstances);
            const primary = selectPrimaryInstance(nextInstances);
            const readyAt =
              nextStatus === "ready" ? (item.readyAt ?? new Date(nowMs)) : item.readyAt;
            const updated = yield* store
              .update(item.id, {
                status: nextStatus,
                httpUrl: primary.httpUrl,
                wsUrl: primary.wsUrl,
                tlsSupported: primary.tlsSupported,
                readyAt,
                instances: nextInstances,
              })
              .pipe(Effect.orElseSucceed(() => null));
            if (updated) {
              if (updated.status === "ready" && updated.httpUrl && updated.wsUrl) {
                yield* eventBus.publish({
                  type: "session_ready",
                  sessionId: updated.id,
                  status: updated.status,
                  httpUrl: updated.httpUrl,
                  wsUrl: updated.wsUrl,
                  tlsSupported: updated.tlsSupported,
                  timestamp: (updated.readyAt ?? new Date(nowMs)).toISOString(),
                });
              } else {
                yield* eventBus.publish(toStatusEvent(updated));
              }
            }
          }
        }

        // Terminate orphan provider instances tagged as metamorph-* that have no active DB session
        for (const provider of registry.list()) {
          const managed = yield* provider.listManaged.pipe(Effect.orElseSucceed(() => []));
          for (const inst of managed) {
            if (inst.status === "terminated" || inst.status === "stopped") continue;
            const key = `${inst.provider}:${inst.providerInstanceId}`;
            if (knownProviderKeys.has(key)) continue;

            if (inst.instanceId !== null) {
              const dbRecord = yield* store
                .getByEngineInstanceId(inst.instanceId)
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
                `Terminating orphan ${inst.provider} instance '${inst.providerInstanceId}' (instanceId=${inst.instanceId ?? "unknown"})`,
              );
              yield* terminateProviderSafely(inst.provider, inst.providerInstanceId);
            }
          }
        }
      }).pipe(Effect.withSpan("EngineOrchestrator.reconcileOnce"));

      return EngineOrchestrator.of({
        provisionSession,
        getSession,
        getSessionForUser,
        getActiveSessionForUser,
        listUserSessions,
        stopSession,
        handleWebhook,
        reconcileOnce,
      });
    }),
  );
}

export type ControllableModalityInstance = Omit<ModalityInstanceRecord, "httpUrl" | "wsUrl"> & {
  readonly httpUrl: string;
  readonly wsUrl: string;
};

export type ControllableSessionRecord = Omit<
  EngineInstanceRecord,
  "httpUrl" | "wsUrl" | "instances"
> & {
  readonly httpUrl: string;
  readonly wsUrl: string;
  readonly instances: ReadonlyArray<ControllableModalityInstance>;
};

/** Ensures a session and all its backing engine instances are reachable over HTTP. */
export function assertSessionControllable(
  record: EngineInstanceRecord,
): Effect.Effect<ControllableSessionRecord, InstanceStateError> {
  const allReachable =
    record.instances.length > 0 &&
    record.instances.every((inst) => Boolean(inst.httpUrl) && Boolean(inst.wsUrl));
  if (
    !record.httpUrl ||
    !record.wsUrl ||
    !allReachable ||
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
    wsUrl: record.wsUrl,
    instances: record.instances as ReadonlyArray<ControllableModalityInstance>,
  });
}

/** Background layer running periodic orphan and timeout reconciliation. */
export const ReconcilerLayer = Layer.effectDiscard(
  Effect.gen(function* () {
    const config = yield* OrchestratorConfig;
    const orchestrator = yield* EngineOrchestrator;

    const loop = orchestrator.reconcileOnce.pipe(
      Effect.catchCause((cause) => Effect.logWarning("Orchestrator reconciler tick failed", cause)),
      Effect.repeat(Schedule.spaced(Duration.seconds(Math.max(5, config.reconcileIntervalS)))),
    );

    yield* Effect.forkScoped(loop);
  }),
);
