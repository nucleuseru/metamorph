import assert from "node:assert/strict";
import { after, describe, test } from "node:test";

import { NodeCrypto } from "@effect/platform-node";
import { memoryAdapter } from "better-auth/adapters/memory";
import { Context, Layer } from "effect";
import { FetchHttpClient, HttpRouter, HttpServer } from "effect/http";

import { createAuth } from "../src/auth.ts";
import {
  EngineClient,
  EngineOrchestrator,
  InstanceStore,
  OrchestratorConfig,
  OrchestratorEventBus,
  ProviderRegistry,
  defaultOrchestratorConfig,
} from "../src/orchestrator/index.ts";
import { AssetRepository, PersonaRepository, UsageRepository } from "../src/repositories/index.ts";
import { AppRoutes } from "../src/server.ts";
import { AudioProcessor } from "../src/services/audio-processor.ts";
import { Auth, makeAuthShape } from "../src/services/auth.ts";
import { EngineTokenService } from "../src/services/engine-tokens.ts";
import { ObjectStorage } from "../src/services/storage.ts";
import { TurnService } from "../src/services/turn.ts";

describe("HTTP routes", () => {
  const instance = createAuth({
    database: memoryAdapter({}),
    secret: "test-secret-test-secret-test-secret-123456",
    baseUrl: "http://localhost:3001",
    trustedOrigins: ["http://localhost:3000"],
    googleClientId: "google-id",
    googleClientSecret: "google-secret",
    jwtIssuer: "http://localhost:3001",
    jwtAudience: "http://localhost:3001",
    jwtExpirationTime: "15m",
  });

  const infraLayer = Layer.mergeAll(
    NodeCrypto.layer,
    FetchHttpClient.layer,
    HttpServer.layerServices,
  );
  const repoAndStorageLayer = Layer.mergeAll(
    AudioProcessor.layerNoop,
    ObjectStorage.layerMemory(),
    EngineTokenService.layerEphemeral(),
    TurnService.layerFrom({}),
    AssetRepository.layerMemory,
    PersonaRepository.layerMemory,
    InstanceStore.layerMemory,
  ).pipe(Layer.provideMerge(infraLayer));
  const usageLayer = UsageRepository.layerFromStore.pipe(Layer.provideMerge(repoAndStorageLayer));
  const orchestratorLayer = EngineOrchestrator.layer.pipe(
    Layer.provideMerge(OrchestratorConfig.layerFrom(defaultOrchestratorConfig)),
    Layer.provideMerge(ProviderRegistry.layerFrom([])),
    Layer.provideMerge(EngineClient.layer),
    Layer.provideMerge(OrchestratorEventBus.layer),
    Layer.provideMerge(usageLayer),
  );

  const services = Context.make(Auth, Auth.of(makeAuthShape(instance)));
  const { handler, dispose } = HttpRouter.toWebHandler(
    AppRoutes.pipe(
      Layer.provide(Auth.layerFromInstance(instance)),
      Layer.provide(orchestratorLayer),
    ),
    { disableLogger: true },
  );

  after(async () => {
    await dispose();
  });

  test("GET /health", async () => {
    const response = await handler(new Request("http://localhost:3001/health"), services);
    assert.equal(response.status, 200);
    assert.deepEqual(await response.json(), { status: "ok" });
  });

  test("GET /me without a session is unauthorized", async () => {
    const response = await handler(new Request("http://localhost:3001/me"), services);
    assert.equal(response.status, 401);
  });

  test("forwards nested /api/auth/* paths to Better Auth", async () => {
    const ok = await handler(new Request("http://localhost:3001/api/auth/ok"), services);
    assert.equal(ok.status, 200);
    assert.deepEqual(await ok.json(), { ok: true });

    const signIn = await handler(
      new Request("http://localhost:3001/api/auth/sign-in/social", {
        method: "POST",
        headers: { "content-type": "application/json", origin: "http://localhost:3000" },
        body: JSON.stringify({ provider: "google", callbackURL: "http://localhost:3000/" }),
      }),
      services,
    );
    // Google is configured, so Better Auth answers with an OAuth redirect URL
    // (anything other than 404 proves the nested path reached Better Auth).
    assert.equal(signIn.status, 200);
    const body = (await signIn.json()) as { url?: string };
    assert.match(body.url ?? "", /accounts\.google\.com/);
  });

  test("rejects disabled email/password auth endpoints", async () => {
    const signUp = await handler(
      new Request("http://localhost:3001/api/auth/sign-up/email", {
        method: "POST",
        headers: { "content-type": "application/json", origin: "http://localhost:3000" },
        body: JSON.stringify({
          email: "user@example.com",
          password: "password123",
          name: "Test User",
        }),
      }),
      services,
    );
    assert.equal(signUp.status, 400);
  });
});

async function requestSignInCookies(
  auth: ReturnType<typeof createAuth>,
  url: string,
  origin: string,
  callbackURL: string,
): Promise<ReadonlyArray<string>> {
  const response = await auth.handler(
    new Request(url, {
      method: "POST",
      headers: { "content-type": "application/json", origin },
      body: JSON.stringify({ provider: "google", callbackURL }),
    }),
  );
  assert.equal(response.status, 200);
  return response.headers.getSetCookie();
}

describe("Cookie attributes for cross-site vs local deployments", () => {
  test("sets SameSite=None; Secure cookies in HTTP responses only for cross-site HTTPS", async () => {
    const crossSiteAuth = createAuth({
      database: memoryAdapter({}),
      secret: "test-secret-test-secret-test-secret-123456",
      baseUrl: "https://d123.cloudfront.net",
      trustedOrigins: ["https://app.example.com"],
      googleClientId: "google-id",
      googleClientSecret: "google-secret",
      jwtIssuer: "https://d123.cloudfront.net",
      jwtAudience: "https://d123.cloudfront.net",
      jwtExpirationTime: "15m",
    });
    const crossSiteCookies = await requestSignInCookies(
      crossSiteAuth,
      "https://d123.cloudfront.net/api/auth/sign-in/social",
      "https://app.example.com",
      "https://app.example.com/",
    );
    assert.ok(crossSiteCookies.length > 0);
    assert.ok(
      crossSiteCookies.every((c) => /SameSite=None/i.test(c) && /;\s*Secure/i.test(c)),
      `Expected SameSite=None; Secure on cross-site HTTPS cookies, got: ${crossSiteCookies.join(" | ")}`,
    );

    const localAuth = createAuth({
      database: memoryAdapter({}),
      secret: "test-secret-test-secret-test-secret-123456",
      baseUrl: "http://localhost:3001",
      trustedOrigins: ["http://localhost:3000"],
      googleClientId: "google-id",
      googleClientSecret: "google-secret",
      jwtIssuer: "http://localhost:3001",
      jwtAudience: "http://localhost:3001",
      jwtExpirationTime: "15m",
    });
    const localCookies = await requestSignInCookies(
      localAuth,
      "http://localhost:3001/api/auth/sign-in/social",
      "http://localhost:3000",
      "http://localhost:3000/",
    );
    assert.ok(localCookies.length > 0);
    assert.ok(
      localCookies.every((c) => !/SameSite=None/i.test(c)),
      `Did not expect SameSite=None on localhost HTTP cookies, got: ${localCookies.join(" | ")}`,
    );
  });
});
