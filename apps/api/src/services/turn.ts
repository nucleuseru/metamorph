import { createHmac } from "node:crypto";

import type { IceServerConfig } from "@metamorph/shared";
import { Clock, Config, Context, Effect, Layer, Option, Redacted } from "effect";

export type TurnRole = "client" | "engine";

export interface TurnConfig {
  readonly host?: string | undefined;
  readonly port?: number | undefined;
  readonly tlsPort?: number | undefined;
  readonly secret?: string | undefined;
  readonly ttlSeconds?: number | undefined;
  readonly stunUrls?: ReadonlyArray<string> | undefined;
}

export interface MintedIceServers {
  readonly iceServers: ReadonlyArray<IceServerConfig>;
  readonly expiresAt: string;
}

export interface TurnServiceShape {
  readonly mintIceServers: (input: {
    readonly sessionId: string;
    readonly role: TurnRole;
    readonly ttlSeconds?: number | undefined;
  }) => Effect.Effect<MintedIceServers>;
}

/**
 * Computes an RFC 8489 / coturn `use-auth-secret` HMAC-SHA1 credential for `username`.
 */
export function computeCoturnCredential(username: string, secret: string): string {
  return createHmac("sha1", secret).update(username).digest("base64");
}

function parseStunUrls(raw: string | undefined): ReadonlyArray<string> {
  if (!raw) return [];
  return raw
    .split(",")
    .map((item) => item.trim())
    .filter((item) => item.length > 0);
}

function makeTurnService(config: TurnConfig): TurnServiceShape {
  const host = config.host?.trim() || undefined;
  const port = config.port ?? 3478;
  const tlsPort = config.tlsPort;
  const secret = config.secret?.trim() || undefined;
  const defaultTtlSeconds = Math.max(60, Math.min(86400, config.ttlSeconds ?? 3600));
  const extraStunUrls = (config.stunUrls ?? []).map((u) => u.trim()).filter((u) => u.length > 0);

  return TurnService.of({
    mintIceServers: Effect.fn("TurnService.mintIceServers")(function* ({
      sessionId,
      role,
      ttlSeconds,
    }) {
      const nowMs = yield* Clock.currentTimeMillis;
      const ttl = Math.max(60, Math.min(86400, ttlSeconds ?? defaultTtlSeconds));
      const expiresAtSec = Math.floor(nowMs / 1000) + ttl;
      const expiresAt = new Date(expiresAtSec * 1000).toISOString();

      const stunList: Array<string> = [];
      for (const u of extraStunUrls) {
        if (!stunList.includes(u)) stunList.push(u);
      }
      if (host) {
        const hostStun = `stun:${host}:${port}`;
        if (!stunList.includes(hostStun)) stunList.push(hostStun);
      }

      const iceServers: Array<IceServerConfig> = [];
      if (stunList.length > 0) {
        iceServers.push({ urls: stunList });
      }

      if (host && secret) {
        const safeSession = sessionId.replace(/[^a-zA-Z0-9._-]/g, "_");
        const username = `${expiresAtSec}:${safeSession}:${role}`;
        const credential = computeCoturnCredential(username, secret);
        const turnUrls = [
          `turn:${host}:${port}?transport=udp`,
          `turn:${host}:${port}?transport=tcp`,
        ];
        if (tlsPort && tlsPort > 0) {
          turnUrls.push(`turns:${host}:${tlsPort}?transport=tcp`);
        }
        iceServers.push({
          urls: turnUrls,
          username,
          credential,
        });
      }

      return { iceServers, expiresAt };
    }),
  });
}

export class TurnService extends Context.Service<TurnService, TurnServiceShape>()(
  "@metamorph/api/services/TurnService",
) {
  static readonly layerFrom = (config: TurnConfig): Layer.Layer<TurnService> =>
    Layer.succeed(TurnService, makeTurnService(config));

  static readonly layer = Layer.effect(
    TurnService,
    Effect.gen(function* () {
      const hostOpt = yield* Config.option(Config.String("COTURN_HOST"));
      const port = yield* Config.Int("COTURN_PORT").pipe(Config.withDefault(3478));
      const tlsPortOpt = yield* Config.option(Config.Int("COTURN_TLS_PORT"));
      const secretOpt = yield* Config.option(Config.Redacted("COTURN_SECRET"));
      const ttlSeconds = yield* Config.Int("COTURN_TTL_SECONDS").pipe(Config.withDefault(3600));
      const stunUrlsOpt = yield* Config.option(Config.String("WEBRTC_STUN_URLS"));

      const host = Option.getOrUndefined(hostOpt)?.trim() || undefined;
      const secret = Option.isSome(secretOpt)
        ? Redacted.value(secretOpt.value).trim() || undefined
        : undefined;
      const tlsPort = Option.getOrUndefined(tlsPortOpt);
      const stunUrls = parseStunUrls(Option.getOrUndefined(stunUrlsOpt));

      if (host && !secret) {
        yield* Effect.logWarning(
          "COTURN_HOST is configured without COTURN_SECRET; TURN relay credentials will be omitted (STUN-only).",
        );
      }

      return makeTurnService({
        host,
        port,
        tlsPort,
        secret,
        ttlSeconds,
        stunUrls,
      });
    }),
  );
}
