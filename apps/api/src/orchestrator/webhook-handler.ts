import { TERMINAL_SESSION_STATUSES } from "@metamorph/shared";
import { Clock, Effect } from "effect";
import { Mac } from "effect/crypto";

import type { EngineClientShape } from "./engine-client.ts";
import { InstanceNotFoundError, WebhookVerificationError } from "./errors.ts";
import type { OrchestratorEventBusShape } from "./events.ts";
import { toStatusEvent, type LifecycleManager } from "./lifecycle.ts";
import type { ProviderRegistryShape } from "./provider.ts";
import type { InstanceStoreShape } from "./store.ts";
import { parseEngineLogBatch, parseWebhookEvent, verifyWebhookSignature } from "./webhooks.ts";

interface WebhookHandlerDeps {
  readonly store: InstanceStoreShape;
  readonly registry: ProviderRegistryShape;
  readonly engineClient: EngineClientShape;
  readonly eventBus: OrchestratorEventBusShape;
  readonly mac: Mac.Mac["Service"];
  readonly lifecycle: LifecycleManager;
}

/** Handles HMAC-verified engine lifecycle webhooks and forwarded engine log batches. */
export const makeWebhookHandlers = ({
  store,
  registry,
  engineClient,
  eventBus,
  mac,
  lifecycle,
}: WebhookHandlerDeps) => {
  const resolveSessionForEngineRoute = (routeId: string) =>
    Effect.gen(function* () {
      const activeMatch = yield* store.findActiveByAuthAudience(routeId);
      if (activeMatch !== null) return activeMatch;
      return yield* store.getById(routeId);
    });

  const handleLogs = Effect.fn("EngineOrchestrator.handleLogs")(function* (
    instanceId: string,
    rawBody: Uint8Array,
    signatureHeader: string | undefined,
  ) {
    const record = yield* resolveSessionForEngineRoute(instanceId);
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

    const modalities = record.modalities.length > 0 ? record.modalities : (batch.modalities ?? []);
    const modalityTag = [...modalities].sort().join("+") || "unknown";

    for (const entry of batch.entries) {
      yield* Effect.logInfo(`[engine:${modalityTag}:${record.id}] (${entry.stream}) ${entry.line}`);
    }

    return { accepted: batch.entries.length, modalityTag };
  });

  const handleWebhook = Effect.fn("EngineOrchestrator.handleWebhook")(function* (
    instanceId: string,
    rawBody: Uint8Array,
    signatureHeader: string | undefined,
  ) {
    const record = yield* resolveSessionForEngineRoute(instanceId);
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

      let resolvedHttpUrl = record.httpUrl;
      let resolvedTls = record.tlsSupported;
      let resolvedRunningAt = record.runningAt;

      if (!resolvedHttpUrl) {
        const provider = registry.get(record.provider);
        if (provider) {
          const pStatus = yield* provider.getStatus(record.providerInstanceId).pipe(Effect.result);
          if (pStatus._tag === "Success") {
            resolvedHttpUrl = pStatus.success.httpUrl ?? resolvedHttpUrl;
            resolvedTls = pStatus.success.tlsSupported;
            if (pStatus.success.status === "running" && resolvedRunningAt === null) {
              resolvedRunningAt = now;
            }
          }
        }
      }

      // Never promote to `ready` without a reachable `httpUrl`; fast-booting engines may emit
      // the webhook before the provider exposes the port mapping or external tunnel propagates.
      if (!resolvedHttpUrl) {
        yield* Effect.logWarning(
          `Engine '${record.id}' sent 'ready' webhook before provider exposed httpUrl; waiting for readiness watcher`,
        );
        if (record.status === "provisioning") {
          const warming = yield* store.update(record.id, {
            status: "warming",
            ...(resolvedRunningAt !== record.runningAt ? { runningAt: resolvedRunningAt } : {}),
          });
          const res = warming ?? record;
          yield* eventBus.publish(toStatusEvent(res));
          return res;
        }
        return record;
      }

      const probe = yield* engineClient.ready(resolvedHttpUrl, record.id).pipe(Effect.result);
      if (probe._tag === "Failure" || !probe.success.ready) {
        yield* Effect.logWarning(
          `Engine '${record.id}' sent 'ready' webhook before ${resolvedHttpUrl}/ready was reachable; waiting for readiness watcher`,
        );
        if (record.status === "provisioning" || resolvedHttpUrl !== record.httpUrl) {
          const warming = yield* store.update(record.id, {
            status: "warming",
            httpUrl: resolvedHttpUrl,
            tlsSupported: resolvedTls,
            ...(resolvedRunningAt !== record.runningAt ? { runningAt: resolvedRunningAt } : {}),
          });
          const res = warming ?? record;
          yield* eventBus.publish(toStatusEvent(res));
          return res;
        }
        return record;
      }

      const updated = yield* store.update(record.id, {
        status: "ready",
        httpUrl: resolvedHttpUrl,
        tlsSupported: resolvedTls,
        ...(resolvedRunningAt !== record.runningAt ? { runningAt: resolvedRunningAt } : {}),
        readyAt: record.readyAt ?? now,
      });
      const res = updated ?? record;
      if (record.readyAt === null && res.readyAt !== null) {
        yield* lifecycle.recordReadyTelemetry(res, res.readyAt.getTime(), res.runningAt);
      }
      yield* lifecycle.publishUpdatedState(res, nowMs);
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
    return yield* lifecycle.finalizeSession(
      record,
      isStartupFailure ? "failed" : "stopped",
      shutdownReason,
    );
  });

  return { handleWebhook, handleLogs };
};
