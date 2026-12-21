import assert from "node:assert/strict";
import { createHmac } from "node:crypto";
import { describe, test } from "node:test";

import { ConfigProvider, Effect, Layer } from "effect";

import { TurnService, computeCoturnCredential } from "../src/services/turn.ts";

describe("TurnService (RFC 8489 coturn HMAC-SHA1 credentials)", () => {
  test("mints role-scoped TURN and STUN entries with valid HMAC-SHA1 credentials", async () => {
    const secret = "super-secret-coturn-key";
    const layer = TurnService.layerFrom({
      host: "198.51.100.42",
      port: 3478,
      tlsPort: 5349,
      secret,
      ttlSeconds: 1800,
      stunUrls: ["stun:stun.example.org:3478"],
    });

    const [clientIce, engineIce] = await Effect.runPromise(
      Effect.gen(function* () {
        const turn = yield* TurnService;
        const c = yield* turn.mintIceServers({ sessionId: "sess-abc-123", role: "client" });
        const e = yield* turn.mintIceServers({ sessionId: "sess-abc-123", role: "engine" });
        return [c, e] as const;
      }).pipe(Effect.provide(layer)),
    );

    assert.equal(clientIce.iceServers.length, 2);
    assert.deepEqual(clientIce.iceServers[0]?.urls, [
      "stun:stun.example.org:3478",
      "stun:198.51.100.42:3478",
    ]);
    assert.equal(clientIce.iceServers[0]?.username, undefined);

    const clientTurn = clientIce.iceServers[1]!;
    assert.deepEqual(clientTurn.urls, [
      "turn:198.51.100.42:3478?transport=udp",
      "turn:198.51.100.42:3478?transport=tcp",
      "turns:198.51.100.42:5349?transport=tcp",
    ]);
    assert.match(clientTurn.username ?? "", /^\d+:sess-abc-123:client$/);
    const expectedClientCred = createHmac("sha1", secret)
      .update(clientTurn.username!)
      .digest("base64");
    assert.equal(clientTurn.credential, expectedClientCred);
    assert.equal(clientTurn.credential, computeCoturnCredential(clientTurn.username!, secret));

    const engineTurn = engineIce.iceServers[1]!;
    assert.match(engineTurn.username ?? "", /^\d+:sess-abc-123:engine$/);
    assert.notEqual(engineTurn.username, clientTurn.username);
    assert.notEqual(engineTurn.credential, clientTurn.credential);

    const expSec = Number(clientTurn.username!.split(":")[0]);
    const nowSec = Math.floor(Date.now() / 1000);
    assert.ok(expSec >= nowSec + 1790 && expSec <= nowSec + 1810);
    assert.equal(new Date(clientIce.expiresAt).getTime(), expSec * 1000);
  });

  test("returns empty or STUN-only iceServers when COTURN_HOST is unset", async () => {
    const emptyLayer = TurnService.layer.pipe(
      Layer.provide(ConfigProvider.layer(ConfigProvider.fromUnknown({}))),
    );
    const emptyRes = await Effect.runPromise(
      Effect.gen(function* () {
        const turn = yield* TurnService;
        return yield* turn.mintIceServers({ sessionId: "local-1", role: "client" });
      }).pipe(Effect.provide(emptyLayer)),
    );
    assert.deepEqual(emptyRes.iceServers, []);

    const stunOnlyLayer = TurnService.layer.pipe(
      Layer.provide(
        ConfigProvider.layer(
          ConfigProvider.fromUnknown({
            WEBRTC_STUN_URLS: "stun:stun.l.google.com:19302, stun:stun1.l.google.com:19302",
          }),
        ),
      ),
    );
    const stunRes = await Effect.runPromise(
      Effect.gen(function* () {
        const turn = yield* TurnService;
        return yield* turn.mintIceServers({ sessionId: "local-2", role: "client" });
      }).pipe(Effect.provide(stunOnlyLayer)),
    );
    assert.deepEqual(stunRes.iceServers, [
      { urls: ["stun:stun.l.google.com:19302", "stun:stun1.l.google.com:19302"] },
    ]);
  });

  test("reads COTURN_* environment config through TurnService.layer", async () => {
    const envLayer = TurnService.layer.pipe(
      Layer.provide(
        ConfigProvider.layer(
          ConfigProvider.fromUnknown({
            COTURN_HOST: "turn.metamorph.example",
            COTURN_PORT: "3478",
            COTURN_SECRET: "env-turn-secret",
            COTURN_TTL_SECONDS: "600",
          }),
        ),
      ),
    );
    const res = await Effect.runPromise(
      Effect.gen(function* () {
        const turn = yield* TurnService;
        return yield* turn.mintIceServers({ sessionId: "sess-env", role: "engine" });
      }).pipe(Effect.provide(envLayer)),
    );
    assert.equal(res.iceServers.length, 2);
    assert.match(res.iceServers[1]?.username ?? "", /^\d+:sess-env:engine$/);
  });

  test("selects nearest regional TURN host from COTURN_REGIONAL_HOSTS and falls back to COTURN_HOST", async () => {
    const envLayer = TurnService.layer.pipe(
      Layer.provide(
        ConfigProvider.layer(
          ConfigProvider.fromUnknown({
            COTURN_HOST: "turn-default.metamorph.example",
            COTURN_REGIONAL_HOSTS:
              "eu=turn-eu.metamorph.example,na=turn-us.metamorph.example,apac=turn-ap.metamorph.example",
            COTURN_PORT: "3478",
            COTURN_SECRET: "regional-secret",
          }),
        ),
      ),
    );

    const [euIce, ngIce, usIce, sgIce, fallbackIce] = await Effect.runPromise(
      Effect.gen(function* () {
        const turn = yield* TurnService;
        return [
          yield* turn.mintIceServers({ sessionId: "s1", role: "client", clientCountry: "DE" }),
          yield* turn.mintIceServers({ sessionId: "s2", role: "engine", clientCountry: "NG" }),
          yield* turn.mintIceServers({ sessionId: "s3", role: "client", clientCountry: "US" }),
          yield* turn.mintIceServers({ sessionId: "s4", role: "client", clientCountry: "JP" }),
          yield* turn.mintIceServers({ sessionId: "s5", role: "client" }),
        ] as const;
      }).pipe(Effect.provide(envLayer)),
    );

    assert.ok(euIce.iceServers[1]?.urls.some((u) => u.includes("turn-eu.metamorph.example")));
    assert.ok(ngIce.iceServers[1]?.urls.some((u) => u.includes("turn-eu.metamorph.example")));
    assert.ok(usIce.iceServers[1]?.urls.some((u) => u.includes("turn-us.metamorph.example")));
    assert.ok(sgIce.iceServers[1]?.urls.some((u) => u.includes("turn-ap.metamorph.example")));
    assert.ok(
      fallbackIce.iceServers[1]?.urls.some((u) => u.includes("turn-default.metamorph.example")),
    );
  });
});
