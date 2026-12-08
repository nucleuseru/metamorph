import assert from "node:assert/strict";
import { generateKeyPairSync } from "node:crypto";
import { describe, test } from "node:test";

import { NodeCrypto } from "@effect/platform-node";
import { ConfigProvider, Effect, Layer } from "effect";

import { OrchestratorConfig } from "../src/orchestrator/config.ts";
import { Database } from "../src/services/db.ts";
import { EngineTokenService } from "../src/services/engine-tokens.ts";

describe("EngineTokenService", () => {
  test("mints EdDSA tokens, enforces aud/signature/TTL clamping, and verifies JWKS alignment", async () => {
    await Effect.runPromise(
      Effect.gen(function* () {
        const tokens = yield* EngineTokenService;

        // 1. Mints token with valid claims and rejects wrong instanceId (aud)
        const minted = yield* tokens.mintSessionToken({
          userId: "user-1",
          instanceId: "inst-abc",
          modalities: ["voice", "video"],
          ttlSeconds: 300,
        });
        const claims = yield* tokens.verifySessionToken(minted.token, "inst-abc");
        assert.equal(claims.sub, "user-1");
        assert.equal(claims.aud, "inst-abc");
        assert.deepEqual(claims.modalities, ["voice", "video"]);

        const wrongAud = yield* tokens
          .verifySessionToken(minted.token, "inst-other")
          .pipe(Effect.flip);
        assert.equal(wrongAud._tag, "EngineTokenError");

        // 2. Rejects tampered JWT signature
        const parts = minted.token.split(".");
        assert.equal(parts.length, 3);
        const tamperedSig = parts[2]!.slice(0, -4) + (parts[2]!.endsWith("AAAA") ? "BBBB" : "AAAA");
        const tampered = `${parts[0]}.${parts[1]}.${tamperedSig}`;
        const badSigErr = yield* tokens.verifySessionToken(tampered, "inst-abc").pipe(Effect.flip);
        assert.equal(badSigErr._tag, "EngineTokenError");

        // 3. Clamps requested TTL strictly to [60, 3600]
        const beforeMin = Math.floor(Date.now() / 1000);
        const tooShort = yield* tokens.mintSessionToken({
          userId: "user-1",
          instanceId: "inst-abc",
          modalities: ["voice"],
          ttlSeconds: 5,
        });
        const shortClaims = yield* tokens.verifySessionToken(tooShort.token, "inst-abc");
        assert.ok(shortClaims.exp - beforeMin >= 58 && shortClaims.exp - beforeMin <= 65);

        const tooLong = yield* tokens.mintSessionToken({
          userId: "user-1",
          instanceId: "inst-abc",
          modalities: ["voice"],
          ttlSeconds: 86_400,
        });
        const longClaims = yield* tokens.verifySessionToken(tooLong.token, "inst-abc");
        assert.ok(longClaims.exp - beforeMin >= 3595 && longClaims.exp - beforeMin <= 3605);
      }).pipe(
        Effect.provide(EngineTokenService.layerEphemeral().pipe(Layer.provide(NodeCrypto.layer))),
      ),
    );
  });

  test("EngineTokenService.layer matches OrchestratorConfig JWT_ISSUER fallback when only API_PUBLIC_URL is set", async () => {
    const { privateKey } = generateKeyPairSync("ed25519");
    const pkcs8Pem = privateKey.export({ type: "pkcs8", format: "pem" }).toString();

    const cfgProvider = ConfigProvider.layer(
      ConfigProvider.fromUnknown({
        API_PUBLIC_URL: "https://tunnel-demo.trycloudflare.com/",
        BETTER_AUTH_SECRET: "test-secret-test-secret-test-secret-123456",
        ENGINE_JWT_PRIVATE_KEY: pkcs8Pem,
      }),
    );

    const dummyDb = Layer.succeed(Database, {} as unknown as Database["Service"]);

    const serviceLayer = Layer.mergeAll(EngineTokenService.layer, OrchestratorConfig.layer).pipe(
      Layer.provide(dummyDb),
      Layer.provide(NodeCrypto.layer),
      Layer.provide(cfgProvider),
    );

    const result = await Effect.runPromise(
      Effect.gen(function* () {
        const tokenSvc = yield* EngineTokenService;
        const orchCfg = yield* OrchestratorConfig;
        const minted = yield* tokenSvc.mintSessionToken({
          userId: "u1",
          instanceId: "inst-1",
          modalities: ["voice"],
        });
        const claims = yield* tokenSvc.verifySessionToken(minted.token, "inst-1");
        return { tokenSvc, orchCfg, claims };
      }).pipe(Effect.provide(serviceLayer)),
    );

    assert.equal(result.tokenSvc.issuer, "https://tunnel-demo.trycloudflare.com");
    assert.equal(result.orchCfg.jwtIssuer, result.tokenSvc.issuer);
    assert.equal(
      result.orchCfg.jwtJwksUrl,
      "https://tunnel-demo.trycloudflare.com/.well-known/engine-jwks.json",
    );
    assert.equal(result.claims.iss, "https://tunnel-demo.trycloudflare.com");
  });
});
