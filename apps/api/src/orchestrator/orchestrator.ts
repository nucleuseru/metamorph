import {
  TERMINAL_SESSION_STATUSES,
  type Modality,
  type OrchestratedSessionStatus,
  type ProviderName,
  type QualityTier,
  type SessionEvent,
  type VideoOrientation,
} from "@metamorph/shared";
import { Clock, Context, Duration, Effect, Layer, Option, Schedule } from "effect";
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
import { InstanceStore, type EngineInstanceRecord } from "./store.ts";
import { MachineTelemetryStore, noopMachineTelemetryStore } from "./telemetry.ts";
import { parseEngineLogBatch, parseWebhookEvent, verifyWebhookSignature } from "./webhooks.ts";

export interface ProvisionSessionInput {
  readonly userId: string;
  readonly modalities: ReadonlyArray<Modality>;
  readonly quality: QualityTier;
  readonly orientation?: VideoOrientation | undefined;
  readonly personaId?: string | null | undefined;
  readonly initialPrompt?: string | null | undefined;
  readonly initialRefImageUrl?: string | null | undefined;
  readonly initialRefAudioUrl?: string | null | undefined;
  readonly refImageAssetId?: string | null | undefined;
  readonly refAudioAssetId?: string | null | undefined;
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
    tlsSupported: record.tlsSupported,
    timestamp: new Date().toISOString(),
    reason,
  };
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

      const recordFailureTelemetry = (
        record: EngineInstanceRecord,
        reason: string,
        nowMs: number,
      ) => {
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
        modalities.includes("video")
          ? Math.max(config.startupTimeoutS, 1200)
          : config.startupTimeoutS;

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

      const finalizeSession = Effect.fn("EngineOrchestrator.finalizeSession")(function* (
        record: EngineInstanceRecord,
        status: "failed" | "stopped",
        reason: string,
      ) {
        yield* terminateProviderSafely(record.provider, record.providerInstanceId);
        const nowMillis = yield* Clock.currentTimeMillis;
        const endedAt = new Date(nowMillis);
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
            const pStatus = yield* provider
              .getStatus(record.providerInstanceId)
              .pipe(Effect.result);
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
                  ps.status === "terminated" && options?.stopOnProviderStopped
                    ? "stopped"
                    : "failed";
                yield* finalizeSession(record, targetStatus, reason).pipe(Effect.ignore);
                return { record, aborted: true, promotedReady: false } as const;
              }
              if (
                (ps.httpUrl !== null && ps.httpUrl !== record.httpUrl) ||
                (ps.status === "running" &&
                  (record.status === "provisioning" || runningAt === null))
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
          quality: input.quality,
          orientation: input.orientation,
          config,
          gpuTypeOverride: config.allowOverrides ? input.gpuTypeOverride : undefined,
          imageOverride: config.allowOverrides ? input.imageOverride : undefined,
        });

        const webhookSecret = Hex.encode(SecureRandom.randomBytesUnsafe(32));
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
        });

        const provisioned = yield* registry.provisionWithFailover(
          {
            instanceId: sessionId,
            userId: input.userId,
            modalities: uniqueModalities,
            quality: input.quality,
            hardware,
            env,
          },
          preferredProvider,
        );

        const record = yield* store
          .create({
            id: sessionId,
            userId: input.userId,
            personaId: input.personaId ?? null,
            status: "provisioning",
            modalities: uniqueModalities,
            quality: input.quality,
            provider: provisioned.provider,
            providerInstanceId: provisioned.providerInstanceId,
            providerMachineId: provisioned.providerMachineId ?? null,
            providerHostId: provisioned.providerHostId ?? null,
            gpuType: provisioned.gpuType,
            image: hardware.image,
            httpUrl: provisioned.httpUrl,
            tlsSupported: provisioned.tlsSupported,
            webhookSecret,
            hourlyRateUsd: provisioned.hourlyRateUsd,
            idleTimeoutS: config.idleTimeoutS,
            disconnectTimeoutS: config.disconnectTimeoutS,
            maxDurationS: config.maxSessionDurationS,
            initialPrompt: input.initialPrompt ?? null,
            refImageAssetId: input.refImageAssetId ?? null,
            refAudioAssetId: input.refAudioAssetId ?? null,
          })
          .pipe(
            Effect.onError(() =>
              terminateProviderSafely(provisioned.provider, provisioned.providerInstanceId),
            ),
          );

        yield* eventBus.publish(toStatusEvent(record));
        yield* Effect.forkIn(
          watchReadiness(record, effectiveStartupTimeoutS(uniqueModalities)),
          serviceScope,
        );

        return record;
      });

      const handleLogs: EngineOrchestratorShape["handleLogs"] = Effect.fn(
        "EngineOrchestrator.handleLogs",
      )(function* (instanceId: string, rawBody: Uint8Array, signatureHeader: string | undefined) {
        const record = yield* store.getById(instanceId);
        if (record === null) {
          return yield* new InstanceNotFoundError({ instanceId });
        }

        yield* verifyWebhookSignature(rawBody, signatureHeader, record.webhookSecret).pipe(
          Effect.provideService(Mac.Mac, mac),
        );
        const batch = yield* parseEngineLogBatch(rawBody);

        if (batch.instance_id !== instanceId) {
          return yield* new WebhookVerificationError({
            message: `Log batch instance_id '${batch.instance_id}' does not match route '${instanceId}'.`,
          });
        }

        const modalities =
          record.modalities.length > 0 ? record.modalities : (batch.modalities ?? []);
        const modalityTag = [...modalities].sort().join("+") || "unknown";

        for (const entry of batch.entries) {
          yield* Effect.logInfo(
            `[engine:${modalityTag}:${record.id}] (${entry.stream}) ${entry.line}`,
          );
        }

        return { accepted: batch.entries.length, modalityTag };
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

      const handleWebhook: EngineOrchestratorShape["handleWebhook"] = Effect.fn(
        "EngineOrchestrator.handleWebhook",
      )(function* (instanceId: string, rawBody: Uint8Array, signatureHeader: string | undefined) {
        const record = yield* store.getById(instanceId);
        if (record === null) {
          return yield* new InstanceNotFoundError({ instanceId });
        }

        yield* verifyWebhookSignature(rawBody, signatureHeader, record.webhookSecret).pipe(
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
          if (record.status !== "provisioning" && record.status !== "warming") {
            return record;
          }
          // Verify `/ready` through `record.httpUrl` before promoting; fast-booting engines may emit
          // the webhook before the external HTTPS/WSS tunnel propagates.
          if (record.httpUrl) {
            const probe = yield* engineClient.ready(record.httpUrl, record.id).pipe(Effect.result);
            if (probe._tag === "Failure" || !probe.success.ready) {
              yield* Effect.logWarning(
                `Engine '${record.id}' sent 'ready' webhook before ${record.httpUrl}/ready was reachable; waiting for readiness watcher`,
              );
              if (record.status === "provisioning") {
                const warming = yield* store.update(record.id, { status: "warming" });
                const res = warming ?? record;
                yield* eventBus.publish(toStatusEvent(res));
                return res;
              }
              return record;
            }
          }

          const updated = yield* store.update(record.id, {
            status: "ready",
            readyAt: record.readyAt ?? now,
          });
          const res = updated ?? record;
          if (record.readyAt === null && res.readyAt !== null) {
            yield* recordReadyTelemetry(res, res.readyAt.getTime(), res.runningAt);
          }
          yield* publishUpdatedState(res, nowMs);
          return res;
        }

        if (event.event === "connected") {
          const updated = yield* store.update(record.id, {
            status: "active",
            connectedAt: record.connectedAt ?? now,
            disconnectedAt: null,
          });
          const res = updated ?? record;
          yield* eventBus.publish(toStatusEvent(res));
          return res;
        }

        if (event.event === "disconnected") {
          if (record.status === "stopping") return record;
          const updated = yield* store.update(record.id, {
            status: "disconnect_grace",
            disconnectedAt: now,
          });
          const res = updated ?? record;
          yield* eventBus.publish(toStatusEvent(res, event.reason ?? "client_disconnected"));
          return res;
        }

        const shutdownReason = event.reason ?? "engine_shutting_down";
        const isStartupFailure =
          record.status === "provisioning" ||
          record.status === "warming" ||
          shutdownReason.startsWith("startup_failed");
        return yield* finalizeSession(
          record,
          isStartupFailure ? "failed" : "stopped",
          shutdownReason,
        );
      });

      const reconcileOnce: EngineOrchestratorShape["reconcileOnce"] = Effect.gen(function* () {
        const nowMs = yield* Clock.currentTimeMillis;
        const active = yield* store.listActive.pipe(Effect.orElseSucceed(() => []));
        const knownProviderKeys = new Set<string>();

        for (const item of active) {
          knownProviderKeys.add(`${item.provider}:${item.providerInstanceId}`);
          const ageS = (nowMs - item.createdAt.getTime()) / 1000;

          if (ageS > item.maxDurationS) {
            yield* finalizeSession(item, "stopped", "max_session_duration_exceeded").pipe(
              Effect.ignore,
            );
            continue;
          }

          if (
            (item.status === "provisioning" || item.status === "warming") &&
            ageS > effectiveStartupTimeoutS(item.modalities) + 15
          ) {
            yield* finalizeSession(item, "failed", "startup_timeout_reconciled").pipe(
              Effect.ignore,
            );
            continue;
          }

          if (
            item.status === "disconnect_grace" &&
            item.disconnectedAt !== null &&
            (nowMs - item.disconnectedAt.getTime()) / 1000 > item.disconnectTimeoutS + 15
          ) {
            yield* finalizeSession(item, "stopped", "disconnect_grace_timeout_reconciled").pipe(
              Effect.ignore,
            );
            continue;
          }

          if (
            item.status === "ready" &&
            item.readyAt !== null &&
            (nowMs - item.readyAt.getTime()) / 1000 > item.idleTimeoutS + 15
          ) {
            yield* finalizeSession(item, "stopped", "idle_timeout_reconciled").pipe(Effect.ignore);
            continue;
          }

          yield* probeAndAdvanceInstance(item, nowMs, { stopOnProviderStopped: true });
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
        handleLogs,
        reconcileOnce,
      });
    }),
  );
}

export type ControllableSessionRecord = Omit<EngineInstanceRecord, "httpUrl"> & {
  readonly httpUrl: string;
};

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
