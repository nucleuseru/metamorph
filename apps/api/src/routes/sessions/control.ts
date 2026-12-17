import { TERMINAL_SESSION_STATUSES } from "@metamorph/shared";
import { Effect } from "effect";
import type { HttpApiBuilder } from "effect/http-api";

import { BadRequest, Conflict, Forbidden } from "../../api/index.ts";
import type { SessionsGroup } from "../../api/sessions.ts";
import { CurrentSession } from "../../middleware/auth.ts";
import { EngineClient, OrchestratorEventBus } from "../../orchestrator/index.ts";
import { EngineTokenService } from "../../services/engine-tokens.ts";
import { mapEngineClientError, type SessionHelpers } from "./helpers.ts";

type LifecycleHandled = "create" | "list" | "active" | "get" | "stop" | "events";

export const makeSessionControlHandlers = <R>(
  handlers: HttpApiBuilder.Handlers<R, typeof SessionsGroup.endpoints, LifecycleHandled>,
  helpers: SessionHelpers,
) =>
  Effect.gen(function* () {
    const engineClient = yield* EngineClient;
    const eventBus = yield* OrchestratorEventBus;
    const tokenService = yield* EngineTokenService;

    const { resolveConfigPatch, getOwnedSession, getControllableSession, mintShortLivedToken } =
      helpers;

    return handlers
      .handle("mintToken", ({ params, payload }) =>
        Effect.gen(function* () {
          const { user } = yield* CurrentSession;
          const found = yield* getOwnedSession(params.id, user.id);

          if (TERMINAL_SESSION_STATUSES.has(found.status) || found.status === "stopping") {
            return yield* new Conflict({
              message: `Cannot mint token for session '${found.id}' in status '${found.status}'.`,
            });
          }

          const requestedModalities = payload?.modalities ?? found.modalities;
          for (const mod of requestedModalities) {
            if (!found.modalities.includes(mod)) {
              return yield* new Forbidden({
                message: `Modality '${mod}' is not enabled on session '${found.id}'.`,
              });
            }
          }

          if (
            payload?.ttlSeconds !== undefined &&
            (payload.ttlSeconds < 60 || payload.ttlSeconds > 3600)
          ) {
            return yield* new BadRequest({
              message: "ttlSeconds must be between 60 and 3600 seconds.",
            });
          }

          return yield* tokenService
            .mintSessionToken({
              userId: user.id,
              instanceId: found.authAudience ?? found.id,
              modalities: [...requestedModalities],
              ttlSeconds: payload?.ttlSeconds,
            })
            .pipe(Effect.orDie);
        }),
      )
      .handle("engineStatus", ({ params }) =>
        Effect.gen(function* () {
          const { user } = yield* CurrentSession;
          const ready = yield* getControllableSession(params.id, user.id);
          const { token } = yield* mintShortLivedToken(user.id, ready);
          const status = yield* engineClient
            .getStatus(ready.httpUrl, ready.id, token)
            .pipe(Effect.mapError(mapEngineClientError));
          return {
            instance_id: status.instance_id,
            user_id: status.user_id ?? null,
            lifecycle_state: status.lifecycle_state,
            enabled_modalities: [...status.enabled_modalities],
            connected: status.connected,
            active_session_id: status.active_session_id ?? null,
            disconnect_countdown_s: status.disconnect_countdown_s ?? null,
            idle_countdown_s: status.idle_countdown_s ?? null,
            assets: status.assets,
            sync: status.sync,
          };
        }),
      )
      .handle("updateConfig", ({ params, payload }) =>
        Effect.gen(function* () {
          const { user } = yield* CurrentSession;
          const ready = yield* getControllableSession(params.id, user.id);
          const combinedPatch = yield* resolveConfigPatch(user.id, ready, payload);
          const { token } = yield* mintShortLivedToken(user.id, ready);
          const res = yield* engineClient
            .updateConfig(ready.httpUrl, ready.id, token, combinedPatch)
            .pipe(Effect.mapError(mapEngineClientError));

          yield* eventBus.publish({
            type: "session_config_updated",
            sessionId: ready.id,
            result: res,
            timestamp: new Date().toISOString(),
          });

          return res;
        }),
      );
  });
