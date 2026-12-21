import { TERMINAL_SESSION_STATUSES } from "@metamorph/shared";
import { Effect } from "effect";
import type { HttpApiBuilder } from "effect/http-api";

import { BadRequest, Conflict } from "../../api/index.ts";
import type { SessionsGroup } from "../../api/sessions.ts";
import { getClientCountryFromRequest } from "../../lib/geo.ts";
import { CurrentSession } from "../../middleware/auth.ts";
import { EngineClient } from "../../orchestrator/index.ts";
import { TurnService } from "../../services/turn.ts";
import { mapEngineClientError, type SessionHelpers } from "./helpers.ts";

type PriorHandled =
  | "create"
  | "list"
  | "active"
  | "get"
  | "stop"
  | "events"
  | "mintToken"
  | "engineStatus"
  | "updateConfig";

export const makeSessionWebRtcHandlers = <R>(
  handlers: HttpApiBuilder.Handlers<R, typeof SessionsGroup.endpoints, PriorHandled>,
  helpers: SessionHelpers,
) =>
  Effect.gen(function* () {
    const engineClient = yield* EngineClient;
    const turnService = yield* TurnService;
    const {
      getOwnedSession,
      getControllableSession,
      resolveConfigPatch,
      mintShortLivedToken,
      mintPeerToken,
    } = helpers;

    return handlers
      .handle("webrtcOffer", ({ params, payload }) =>
        Effect.gen(function* () {
          const { user } = yield* CurrentSession;
          const clientCountry = yield* getClientCountryFromRequest;
          const ready = yield* getControllableSession(params.id, user.id);

          if (!payload.sdp.trim()) {
            return yield* new BadRequest({ message: "SDP offer must be non-empty." });
          }

          const configPatch = payload.config
            ? yield* resolveConfigPatch(user.id, ready, payload.config)
            : undefined;

          const [{ token }, engineIce] = yield* Effect.all([
            mintPeerToken(user.id, ready),
            turnService.mintIceServers({ sessionId: ready.id, role: "engine", clientCountry }),
          ]);

          return yield* engineClient
            .webrtcOffer(ready.httpUrl, ready.id, token, {
              sdp: payload.sdp,
              type: payload.type ?? "offer",
              ice_servers: [...engineIce.iceServers],
              ...(configPatch !== undefined ? { config: configPatch } : {}),
            })
            .pipe(Effect.mapError(mapEngineClientError));
        }),
      )
      .handle("webrtcIce", ({ params, payload }) =>
        Effect.gen(function* () {
          const { user } = yield* CurrentSession;
          const ready = yield* getControllableSession(params.id, user.id);
          const { token } = yield* mintShortLivedToken(user.id, ready);

          return yield* engineClient
            .webrtcIce(ready.httpUrl, ready.id, token, payload)
            .pipe(Effect.mapError(mapEngineClientError));
        }),
      )
      .handle("webrtcIceRestart", ({ params, payload }) =>
        Effect.gen(function* () {
          const { user } = yield* CurrentSession;
          const clientCountry = yield* getClientCountryFromRequest;
          const ready = yield* getControllableSession(params.id, user.id);

          if (!payload.sdp.trim()) {
            return yield* new BadRequest({ message: "SDP offer must be non-empty." });
          }

          const [{ token }, engineIce] = yield* Effect.all([
            mintPeerToken(user.id, ready),
            turnService.mintIceServers({ sessionId: ready.id, role: "engine", clientCountry }),
          ]);

          return yield* engineClient
            .webrtcIceRestart(ready.httpUrl, ready.id, token, {
              peer_id: payload.peer_id,
              sdp: payload.sdp,
              type: payload.type ?? "offer",
              ice_servers: [...engineIce.iceServers],
            })
            .pipe(Effect.mapError(mapEngineClientError));
        }),
      )
      .handle("webrtcClose", ({ params }) =>
        Effect.gen(function* () {
          const { user } = yield* CurrentSession;
          const ready = yield* getControllableSession(params.id, user.id);
          const { token } = yield* mintShortLivedToken(user.id, ready);

          return yield* engineClient
            .webrtcClose(ready.httpUrl, ready.id, token, params.peerId)
            .pipe(Effect.mapError(mapEngineClientError));
        }),
      )
      .handle("webrtcIceServers", ({ params }) =>
        Effect.gen(function* () {
          const { user } = yield* CurrentSession;
          const clientCountry = yield* getClientCountryFromRequest;
          const found = yield* getOwnedSession(params.id, user.id);
          if (TERMINAL_SESSION_STATUSES.has(found.status) || found.status === "stopping") {
            return yield* new Conflict({
              message: `Cannot mint ICE credentials for session '${found.id}' in status '${found.status}'.`,
            });
          }
          const minted = yield* turnService.mintIceServers({
            sessionId: found.id,
            role: "client",
            clientCountry,
          });
          return {
            iceServers: [...minted.iceServers],
            expiresAt: minted.expiresAt,
          };
        }),
      );
  });
