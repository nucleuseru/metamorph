import assert from "node:assert/strict";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { after, describe, test } from "node:test";

import { NodeCrypto, NodeHttpServer } from "@effect/platform-node";
import type { IceServerConfig } from "@metamorph/shared";
import { Effect, Exit, Layer, Scope } from "effect";
import { FetchHttpClient, HttpRouter } from "effect/http";

import {
  EngineClient,
  EngineOrchestrator,
  InstanceStore,
  OrchestratorConfig,
  OrchestratorEventBus,
  ProviderRegistry,
  defaultOrchestratorConfig,
  signWebhookPayload,
  type GpuProvider,
} from "../src/orchestrator/index.ts";
import {
  AssetRepository,
  OfflineJobRepository,
  PersonaRepository,
  UsageRepository,
} from "../src/repositories/index.ts";
import { AppRoutes } from "../src/server.ts";
import { AudioProcessor } from "../src/services/audio-processor.ts";
import { Auth, type AuthShape } from "../src/services/auth.ts";
import { EngineTokenService } from "../src/services/engine-tokens.ts";
import { ObjectStorage } from "../src/services/storage.ts";
import { TurnService } from "../src/services/turn.ts";

interface MockEngineState {
  readonly configPatches: Array<{ readonly auth: string | undefined; readonly body: unknown }>;
  readonly multipartUploads: Array<{
    readonly auth: string | undefined;
    readonly bodyText: string;
  }>;
  readonly webrtcOffers: Array<{ readonly auth: string | undefined; readonly body: unknown }>;
  readonly webrtcIce: Array<{ readonly auth: string | undefined; readonly body: unknown }>;
  readonly webrtcIceRestarts: Array<{ readonly auth: string | undefined; readonly body: unknown }>;
  readonly webrtcCloses: Array<{ readonly auth: string | undefined; readonly peerId: string }>;
  shutdownCalls: number;
}

const TEST_USERS: Readonly<
  Record<string, { readonly id: string; readonly email: string; readonly name: string }>
> = {
  "user-1": { id: "user-1", email: "ada@example.com", name: "Ada" },
  "user-2": { id: "user-2", email: "bob@example.com", name: "Bob" },
  "user-3": { id: "user-3", email: "carol@example.com", name: "Carol" },
  "user-4": { id: "user-4", email: "dave@example.com", name: "Dave" },
  "user-5": { id: "user-5", email: "eve@example.com", name: "Eve" },
  "user-6": { id: "user-6", email: "frank@example.com", name: "Frank" },
  "user-7": { id: "user-7", email: "grace@example.com", name: "Grace" },
  "user-8": { id: "user-8", email: "heidi@example.com", name: "Heidi" },
};

function makeTestAuthLayer() {
  const shape: AuthShape = {
    instance: {} as never,
    handler: () => Effect.succeed(new Response("unused", { status: 404 })),
    getSession: (headers: Headers) => {
      const uid = headers.get("x-test-user");
      if (!uid || !(uid in TEST_USERS)) {
        return Effect.succeed(null);
      }
      const u = TEST_USERS[uid]!;
      const now = new Date();
      return Effect.succeed({
        user: {
          id: u.id,
          email: u.email,
          name: u.name,
          emailVerified: true,
          image: null,
          createdAt: now,
          updatedAt: now,
        },
        session: {
          id: `sess-${u.id}`,
          userId: u.id,
          token: `tok-${u.id}`,
          expiresAt: new Date(now.getTime() + 3600_000),
          ipAddress: null,
          userAgent: null,
          createdAt: now,
          updatedAt: now,
        },
      });
    },
  };
  return Layer.succeed(Auth, Auth.of(shape));
}

async function readNodeBody(req: import("node:http").IncomingMessage): Promise<Buffer> {
  const chunks: Array<Buffer> = [];
  for await (const chunk of req) {
    chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk as Uint8Array));
  }
  return Buffer.concat(chunks);
}

describe("Engine API, Orchestrator, Assets, Personas, SSE & WebRTC Signaling", () => {
  const mockState: MockEngineState = {
    configPatches: [],
    multipartUploads: [],
    webrtcOffers: [],
    webrtcIce: [],
    webrtcIceRestarts: [],
    webrtcCloses: [],
    shutdownCalls: 0,
  };

  let tokenServiceRef: EngineTokenService["Service"] | undefined;
  let mockEnginePort = 0;
  let apiPort = 0;
  const terminatedPods: Array<string> = [];
  const provisionedPreferredRegions = new Map<string, ReadonlyArray<string> | undefined>();

  const mockEngineServer: Server = createServer(async (req, res) => {
    const url = req.url ?? "/";
    const authHeader = req.headers.authorization;
    const bearer = authHeader?.startsWith("Bearer ") ? authHeader.slice(7).trim() : undefined;

    const verifyToken = async (): Promise<{ ok: boolean; status: number; detail?: string }> => {
      if (!bearer || !tokenServiceRef) return { ok: false, status: 401, detail: "Unauthorized" };
      const result = await Effect.runPromise(
        tokenServiceRef.verifySessionToken(bearer).pipe(Effect.result),
      );
      if (result._tag !== "Success") return { ok: false, status: 401, detail: "Unauthorized" };
      return { ok: true, status: 200 };
    };

    if (req.method === "GET" && url === "/health") {
      res.writeHead(200, { "content-type": "application/json" });
      res.end(
        JSON.stringify({
          status: "ok",
          instance_id: "mock-engine",
          backend: "mock",
          enabled_modalities: ["voice", "video"],
        }),
      );
      return;
    }

    if (req.method === "GET" && url === "/ready") {
      res.writeHead(200, { "content-type": "application/json" });
      res.end(
        JSON.stringify({
          status: "ready",
          lifecycle_state: "ready_idle",
          instance_id: "mock-engine",
          enabled_modalities: ["voice", "video"],
        }),
      );
      return;
    }

    const authCheck = await verifyToken();
    if (!authCheck.ok) {
      res.writeHead(authCheck.status, { "content-type": "application/json" });
      res.end(JSON.stringify({ detail: authCheck.detail ?? "Unauthorized" }));
      return;
    }

    if (req.method === "GET" && url === "/session/status") {
      res.writeHead(200, { "content-type": "application/json" });
      res.end(
        JSON.stringify({
          instance_id: "mock-engine",
          user_id: "user-1",
          lifecycle_state: "ready_idle",
          enabled_modalities: ["voice", "video"],
          connected: false,
          active_session_id: null,
          disconnect_countdown_s: null,
          idle_countdown_s: 110,
          assets: {
            has_prompt: true,
            prompt_preview: "cyberpunk",
            has_ref_image: true,
            has_ref_audio: true,
            voice_ready: true,
            video_ready: true,
          },
          sync: {
            video_latency_ms: 0,
            audio_latency_ms: 0,
          },
        }),
      );
      return;
    }

    if (req.method === "POST" && url === "/session/config") {
      const body = JSON.parse((await readNodeBody(req)).toString("utf8")) as unknown;
      mockState.configPatches.push({ auth: authHeader, body });
      res.writeHead(200, { "content-type": "application/json" });
      res.end(
        JSON.stringify({
          ok: true,
          hot_swapped: true,
          assets: {
            has_prompt: true,
            prompt_preview: "updated",
            has_ref_image: true,
            has_ref_audio: true,
            voice_ready: true,
            video_ready: true,
          },
        }),
      );
      return;
    }

    if (req.method === "POST" && url === "/session/shutdown") {
      mockState.shutdownCalls += 1;
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({ status: "shutting_down", reason: "api_requested" }));
      return;
    }

    if (req.method === "POST" && url === "/webrtc/offer") {
      const body = JSON.parse((await readNodeBody(req)).toString("utf8")) as unknown;
      mockState.webrtcOffers.push({ auth: authHeader, body });
      res.writeHead(201, { "content-type": "application/json" });
      res.end(
        JSON.stringify({
          peer_id: `peer-${mockState.webrtcOffers.length}`,
          sdp: "v=0\r\no=- 1 2 IN IP4 127.0.0.1\r\ns=-\r\nt=0 0\r\n",
          type: "answer",
          voice_active: true,
          video_active: true,
          video_config: {
            width: 512,
            height: 512,
            output_width: 512,
            output_height: 512,
            fps: 24,
          },
          audio_config: {
            sample_rate: 22050,
            block_time_s: 0.32,
          },
          assets: {
            has_prompt: true,
            prompt_preview: "cyberpunk",
            has_ref_image: true,
            has_ref_audio: true,
            voice_ready: true,
            video_ready: true,
          },
        }),
      );
      return;
    }

    if (req.method === "POST" && url === "/webrtc/ice") {
      const body = JSON.parse((await readNodeBody(req)).toString("utf8")) as unknown;
      mockState.webrtcIce.push({ auth: authHeader, body });
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({ ok: true }));
      return;
    }

    if (req.method === "POST" && url === "/webrtc/ice-restart") {
      const body = JSON.parse((await readNodeBody(req)).toString("utf8")) as { peer_id?: string };
      mockState.webrtcIceRestarts.push({ auth: authHeader, body });
      res.writeHead(200, { "content-type": "application/json" });
      res.end(
        JSON.stringify({
          peer_id: body.peer_id ?? "peer-1",
          sdp: "v=0\r\no=- 1 3 IN IP4 127.0.0.1\r\ns=-\r\nt=0 0\r\n",
          type: "answer",
        }),
      );
      return;
    }

    if (req.method === "DELETE" && url.startsWith("/webrtc/sessions/")) {
      const peerId = decodeURIComponent(url.slice("/webrtc/sessions/".length));
      mockState.webrtcCloses.push({ auth: authHeader, peerId });
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({ ok: true }));
      return;
    }

    res.writeHead(404);
    res.end();
  });

  const apiHttpServer = createServer();
  let appScope: Scope.Closeable | undefined;
  let instanceStoreRef: InstanceStore["Service"] | undefined;

  const setupDone = (async () => {
    await new Promise<void>((resolve) => {
      mockEngineServer.listen(0, "127.0.0.1", () => resolve());
    });
    mockEnginePort = (mockEngineServer.address() as AddressInfo).port;

    const testProvider: GpuProvider = {
      name: "local",
      provision: (req) => {
        provisionedPreferredRegions.set(req.instanceId, req.preferredRegions);
        return Effect.succeed({
          provider: "local",
          providerInstanceId: `mock-pod-${req.instanceId}`,
          gpuType: "NVIDIA RTX 5090",
          hourlyRateUsd: 1.5,
          httpUrl: `http://127.0.0.1:${mockEnginePort}`,
          tlsSupported: false,
        });
      },
      getStatus: () =>
        Effect.succeed({
          status: "running",
          httpUrl: `http://127.0.0.1:${mockEnginePort}`,
          tlsSupported: false,
        }),
      terminate: (id) =>
        Effect.sync(() => {
          terminatedPods.push(id);
        }),
      listManaged: Effect.succeed([]),
    };

    const infraLayer = Layer.mergeAll(NodeCrypto.layer, FetchHttpClient.layer);
    const baseServices = Layer.mergeAll(
      makeTestAuthLayer(),
      AudioProcessor.layerNoop,
      ObjectStorage.layerMemory({ baseUrl: "http://127.0.0.1:3001" }),
      EngineTokenService.layerEphemeral(),
      TurnService.layerFrom({
        host: "203.0.113.55",
        regionalHosts: { eu: "turn-eu.example.test", na: "turn-us.example.test" },
        port: 3478,
        secret: "test-turn-secret",
        ttlSeconds: 1800,
      }),
      AssetRepository.layerMemory,
      OfflineJobRepository.layerMemory,
      PersonaRepository.layerMemory,
      InstanceStore.layerMemory,
    ).pipe(Layer.provideMerge(infraLayer));
    const usageAndServices = UsageRepository.layerFromStore.pipe(Layer.provideMerge(baseServices));
    const orchestratorServices = EngineOrchestrator.layer.pipe(
      Layer.provideMerge(
        OrchestratorConfig.layerFrom({
          ...defaultOrchestratorConfig,
          readinessPollIntervalMs: 20,
          allowOverrides: false,
        }),
      ),
      Layer.provideMerge(ProviderRegistry.layerFrom([testProvider])),
      Layer.provideMerge(EngineClient.layer),
      Layer.provideMerge(OrchestratorEventBus.layer),
      Layer.provideMerge(usageAndServices),
    );

    const captureHandles = Layer.effectDiscard(
      Effect.gen(function* () {
        tokenServiceRef = yield* EngineTokenService;
        instanceStoreRef = yield* InstanceStore;
      }),
    );

    const serverLayer = HttpRouter.serve(AppRoutes).pipe(
      Layer.provideMerge(captureHandles),
      Layer.provide(orchestratorServices),
      Layer.provide(NodeHttpServer.layer(() => apiHttpServer, { host: "127.0.0.1", port: 0 })),
    );

    appScope = Scope.makeUnsafe();
    await Effect.runPromise(Layer.buildWithScope(serverLayer, appScope));
    apiPort = (apiHttpServer.address() as AddressInfo).port;
  })();

  after(async () => {
    await setupDone.catch(() => {});
    if (appScope) {
      await Effect.runPromise(Scope.close(appScope, Exit.void)).catch(() => {});
    }
    await new Promise<void>((resolve) => mockEngineServer.close(() => resolve()));
  });

  const apiUrl = (path: string) => `http://127.0.0.1:${apiPort}${path}`;

  async function uploadAsset(
    userId: string,
    kind: "ref_image" | "ref_audio",
    bytes: Uint8Array<ArrayBuffer>,
    filename: string,
    mimeType: string,
    name?: string,
  ): Promise<{
    id: string;
    kind: string;
    name: string;
    byteSize: number;
    downloadUrl: string;
  }> {
    const form = new FormData();
    form.set("kind", kind);
    if (name) form.set("name", name);
    form.set("file", new Blob([bytes], { type: mimeType }), filename);
    const res = await fetch(apiUrl("/assets"), {
      method: "POST",
      headers: { "x-test-user": userId },
      body: form,
    });
    assert.equal(res.status, 201);
    return (await res.json()) as {
      id: string;
      kind: string;
      name: string;
      byteSize: number;
      downloadUrl: string;
    };
  }

  async function waitForReadySession(userId: string, sessionId: string): Promise<void> {
    const sseRes = await fetch(apiUrl(`/sessions/${sessionId}/events`), {
      headers: { "x-test-user": userId, accept: "text/event-stream" },
    });
    assert.equal(sseRes.status, 200);
    const reader = sseRes.body!.getReader();
    const decoder = new TextDecoder();
    let sseBuffer = "";
    const deadline = Date.now() + 3000;
    while (Date.now() < deadline) {
      const { value, done } = await reader.read();
      if (done) break;
      sseBuffer += decoder.decode(value, { stream: true });
      if (sseBuffer.includes("session_ready")) break;
    }
    await reader.cancel();
    assert.match(sseBuffer, /"type":"session_ready"/);
  }

  test("1. Assets API: upload, MIME validation, list, signed download & tamper rejection, delete", async () => {
    await setupDone;

    // Unauthenticated rejected
    const unauth = await fetch(apiUrl("/assets"));
    assert.equal(unauth.status, 401);

    const pngBytes = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10, 1, 2, 3, 4]);
    const imgJson = await uploadAsset(
      "user-1",
      "ref_image",
      pngBytes,
      "avatar.png",
      "image/png",
      "Avatar Face",
    );
    assert.equal(imgJson.kind, "ref_image");
    assert.equal(imgJson.name, "Avatar Face");
    assert.equal(imgJson.byteSize, pngBytes.byteLength);

    const wavBytes = new Uint8Array([82, 73, 70, 70, 36, 0, 0, 0, 87, 65, 86, 69]);
    const audJson = await uploadAsset("user-1", "ref_audio", wavBytes, "voice.wav", "audio/wav");
    assert.equal(audJson.kind, "ref_audio");

    // Reject unsupported MIME type
    const badForm = new FormData();
    badForm.set("kind", "ref_image");
    badForm.set(
      "file",
      new Blob([new TextEncoder().encode("hi")], { type: "text/plain" }),
      "a.txt",
    );
    const badRes = await fetch(apiUrl("/assets"), {
      method: "POST",
      headers: { "x-test-user": "user-1" },
      body: badForm,
    });
    assert.equal(badRes.status, 422);

    // Filter list by kind
    const listRes = await fetch(apiUrl("/assets?kind=ref_image"), {
      headers: { "x-test-user": "user-1" },
    });
    assert.equal(listRes.status, 200);
    const listJson = (await listRes.json()) as { assets: Array<{ id: string }> };
    assert.ok(listJson.assets.some((a) => a.id === imgJson.id));

    // Signed download URL works
    const signedUrl = new URL(imgJson.downloadUrl);
    const dlRes = await fetch(apiUrl(`${signedUrl.pathname}${signedUrl.search}`));
    assert.equal(dlRes.status, 200);
    const dlBytes = new Uint8Array(await dlRes.arrayBuffer());
    assert.deepEqual([...dlBytes], [...pngBytes]);

    // Tampered signature rejected
    const badSigUrl = new URL(signedUrl.toString());
    badSigUrl.searchParams.set("sig", "0".repeat(64));
    const tamperRes = await fetch(apiUrl(`${badSigUrl.pathname}${badSigUrl.search}`));
    assert.equal(tamperRes.status, 403);

    // User isolation
    const otherRes = await fetch(apiUrl(`/assets/${imgJson.id}`), {
      headers: { "x-test-user": "user-2" },
    });
    assert.equal(otherRes.status, 404);

    // Upload and delete temporary asset
    const tmpCreated = await uploadAsset("user-1", "ref_image", pngBytes, "tmp.png", "image/png");
    const delRes = await fetch(apiUrl(`/assets/${tmpCreated.id}`), {
      method: "DELETE",
      headers: { "x-test-user": "user-1" },
    });
    assert.equal(delRes.status, 204);
    const afterDel = await fetch(apiUrl(`/assets/${tmpCreated.id}`), {
      headers: { "x-test-user": "user-1" },
    });
    assert.equal(afterDel.status, 404);
  });

  test("2. Personas API: CRUD and asset kind/ownership validation", async () => {
    await setupDone;
    const pngBytes = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10, 1, 2, 3, 4]);
    const wavBytes = new Uint8Array([82, 73, 70, 70, 36, 0, 0, 0, 87, 65, 86, 69]);
    const imgAsset = await uploadAsset(
      "user-2",
      "ref_image",
      pngBytes,
      "p-avatar.png",
      "image/png",
    );
    const audAsset = await uploadAsset("user-2", "ref_audio", wavBytes, "p-voice.wav", "audio/wav");

    // Mismatched kind rejected (audio asset passed as refImageAssetId)
    const badKindRes = await fetch(apiUrl("/personas"), {
      method: "POST",
      headers: { "content-type": "application/json", "x-test-user": "user-2" },
      body: JSON.stringify({
        name: "Invalid",
        modalities: ["voice", "video"],
        refImageAssetId: audAsset.id,
      }),
    });
    assert.equal(badKindRes.status, 422);

    // Missing asset rejected
    const missingAssetRes = await fetch(apiUrl("/personas"), {
      method: "POST",
      headers: { "content-type": "application/json", "x-test-user": "user-2" },
      body: JSON.stringify({
        name: "Missing",
        modalities: ["video"],
        refImageAssetId: "non-existent",
      }),
    });
    assert.equal(missingAssetRes.status, 404);

    // Create valid persona
    const createRes = await fetch(apiUrl("/personas"), {
      method: "POST",
      headers: { "content-type": "application/json", "x-test-user": "user-2" },
      body: JSON.stringify({
        name: "Cyber Punk",
        description: "Neon avatar",
        modalities: ["voice", "video"],
        prompt: "Neon cyberpunk jacket",
        refImageAssetId: imgAsset.id,
        refAudioAssetId: audAsset.id,
      }),
    });
    assert.equal(createRes.status, 201);
    const created = (await createRes.json()) as {
      id: string;
      refImageUrl: string | null;
      refAudioUrl: string | null;
      prompt: string | null;
    };
    assert.ok(created.refImageUrl?.includes(imgAsset.id));
    assert.ok(created.refAudioUrl?.includes(audAsset.id));

    // Update persona
    const patchRes = await fetch(apiUrl(`/personas/${created.id}`), {
      method: "PATCH",
      headers: { "content-type": "application/json", "x-test-user": "user-2" },
      body: JSON.stringify({ prompt: "Updated cyberpunk suit" }),
    });
    assert.equal(patchRes.status, 200);
    const patched = (await patchRes.json()) as { prompt: string };
    assert.equal(patched.prompt, "Updated cyberpunk suit");

    // List personas
    const listRes = await fetch(apiUrl("/personas"), {
      headers: { "x-test-user": "user-2" },
    });
    assert.equal(listRes.status, 200);
    const listJson = (await listRes.json()) as { personas: Array<{ id: string }> };
    assert.ok(listJson.personas.some((p) => p.id === created.id));
  });

  test("3. Sessions, JWKS, override gating, 1-active-session conflict, and SSE readiness", async () => {
    await setupDone;
    const pngBytes = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10, 1, 2, 3, 4]);
    const imgAsset = await uploadAsset(
      "user-3",
      "ref_image",
      pngBytes,
      "s-avatar.png",
      "image/png",
    );
    const personaRes = await fetch(apiUrl("/personas"), {
      method: "POST",
      headers: { "content-type": "application/json", "x-test-user": "user-3" },
      body: JSON.stringify({
        name: "Session Persona",
        modalities: ["voice", "video"],
        prompt: "Updated cyberpunk suit",
        refImageAssetId: imgAsset.id,
      }),
    });
    assert.equal(personaRes.status, 201);
    const persona = (await personaRes.json()) as { id: string };

    // Public engine JWKS
    const jwksRes = await fetch(apiUrl("/.well-known/engine-jwks.json"));
    assert.equal(jwksRes.status, 200);
    const jwks = (await jwksRes.json()) as { keys: Array<{ kty: string; crv?: string }> };
    assert.equal(jwks.keys.length, 1);
    assert.equal(jwks.keys[0]!.kty, "OKP");
    assert.equal(jwks.keys[0]!.crv, "Ed25519");

    // Overrides disabled -> 403
    const overrideRes = await fetch(apiUrl("/sessions"), {
      method: "POST",
      headers: { "content-type": "application/json", "x-test-user": "user-3" },
      body: JSON.stringify({
        modalities: ["voice"],
        providerOverride: "vastai",
      }),
    });
    assert.equal(overrideRes.status, 403);

    // Create session from persona
    const createRes = await fetch(apiUrl("/sessions"), {
      method: "POST",
      headers: { "content-type": "application/json", "x-test-user": "user-3" },
      body: JSON.stringify({
        personaId: persona.id,
      }),
    });
    assert.equal(createRes.status, 201);
    const session = (await createRes.json()) as {
      id: string;
      status: string;
      modalities: Array<string>;
      connection: {
        mode: string;
        signalingUrl: string;
        iceServers: Array<IceServerConfig>;
        iceServersExpiresAt: string | null;
        token: string | null;
      };
      initialConfig: {
        prompt: string | null;
        refImageUrl: string | null;
        video: { enabled?: boolean } | null;
        audio: { enabled?: boolean } | null;
      };
    };
    assert.deepEqual(session.modalities, ["voice", "video"]);
    assert.equal(session.connection.mode, "webrtc");
    assert.ok(session.connection.token);
    assert.match(session.connection.signalingUrl, /\/sessions\/[^/]+\/webrtc$/);
    assert.equal(session.connection.iceServers.length, 2);
    assert.match(session.connection.iceServers[1]?.username ?? "", /:client$/);
    assert.ok(session.connection.iceServersExpiresAt);
    assert.equal(session.initialConfig.prompt, "Updated cyberpunk suit");
    assert.ok(session.initialConfig.refImageUrl?.includes(imgAsset.id));
    assert.equal(session.initialConfig.video, null);
    assert.equal(session.initialConfig.audio, null);

    // Verify unified EdDSA JWT claims
    const claims = await Effect.runPromise(
      tokenServiceRef!.verifySessionToken(session.connection.token!, session.id),
    );
    assert.equal(claims.sub, "user-3");
    assert.equal(claims.aud, session.id);
    assert.deepEqual(claims.modalities, ["voice", "video"]);

    // Second concurrent session for same user -> 409 Conflict
    const conflictRes = await fetch(apiUrl("/sessions"), {
      method: "POST",
      headers: { "content-type": "application/json", "x-test-user": "user-3" },
      body: JSON.stringify({ modalities: ["voice"] }),
    });
    assert.equal(conflictRes.status, 409);

    await waitForReadySession("user-3", session.id);

    // GET /sessions/active and GET /sessions/:id return session state (and includeCredentials=false skips token/ICE minting)
    const activeRes = await fetch(apiUrl("/sessions/active"), {
      headers: { "x-test-user": "user-3" },
    });
    assert.equal(activeRes.status, 200);
    const activeJson = (await activeRes.json()) as typeof session;
    assert.equal(activeJson.status, "ready");
    assert.ok(activeJson.connection.token);
    assert.equal(activeJson.initialConfig.video, null);
    assert.equal(activeJson.initialConfig.audio, null);

    const lightActiveRes = await fetch(apiUrl("/sessions/active?includeCredentials=false"), {
      headers: { "x-test-user": "user-3" },
    });
    assert.equal(lightActiveRes.status, 200);
    const lightActiveJson = (await lightActiveRes.json()) as typeof session;
    assert.equal(lightActiveJson.status, "ready");
    assert.equal(lightActiveJson.connection.token, null);
    assert.equal(lightActiveJson.connection.iceServers.length, 0);

    const getRes = await fetch(apiUrl(`/sessions/${session.id}`), {
      headers: { "x-test-user": "user-3" },
    });
    assert.equal(getRes.status, 200);
    const getJson = (await getRes.json()) as typeof session;
    assert.equal(getJson.initialConfig.video, null);
    assert.equal(getJson.initialConfig.audio, null);

    await fetch(apiUrl(`/sessions/${session.id}`), {
      method: "DELETE",
      headers: { "x-test-user": "user-3" },
    });
  });

  test("4. Engine HTTP proxying: status and PATCH /config hot-swap", async () => {
    await setupDone;
    const pngBytes = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10, 1, 2, 3, 4]);
    const imgAsset = await uploadAsset("user-4", "ref_image", pngBytes, "cfg.png", "image/png");
    const personaRes = await fetch(apiUrl("/personas"), {
      method: "POST",
      headers: { "content-type": "application/json", "x-test-user": "user-4" },
      body: JSON.stringify({
        name: "Cfg Persona",
        modalities: ["voice", "video"],
        refImageAssetId: imgAsset.id,
      }),
    });
    const persona = (await personaRes.json()) as { id: string };
    const sess = (await (
      await fetch(apiUrl("/sessions"), {
        method: "POST",
        headers: { "content-type": "application/json", "x-test-user": "user-4" },
        body: JSON.stringify({ personaId: persona.id }),
      })
    ).json()) as { id: string };
    await waitForReadySession("user-4", sess.id);

    const statusRes = await fetch(apiUrl(`/sessions/${sess.id}/status`), {
      headers: { "x-test-user": "user-4" },
    });
    assert.equal(statusRes.status, 200);
    const statusJson = (await statusRes.json()) as { lifecycle_state: string };
    assert.equal(statusJson.lifecycle_state, "ready_idle");

    const beforeCount = mockState.configPatches.length;
    const cfgRes = await fetch(apiUrl(`/sessions/${sess.id}/config`), {
      method: "PATCH",
      headers: { "content-type": "application/json", "x-test-user": "user-4" },
      body: JSON.stringify({
        prompt: "Anime cel shading",
        refImageAssetId: imgAsset.id,
      }),
    });
    assert.equal(cfgRes.status, 200);
    const cfgJson = (await cfgRes.json()) as { ok: boolean; hot_swapped: boolean };
    assert.equal(cfgJson.ok, true);
    assert.equal(cfgJson.hot_swapped, true);
    const forwarded = mockState.configPatches[beforeCount]!.body as {
      prompt?: string;
      ref_image_url?: string;
    };
    assert.equal(forwarded.prompt, "Anime cel shading");
    assert.ok(forwarded.ref_image_url?.includes(imgAsset.id));

    const clearPatchRes = await fetch(apiUrl(`/sessions/${sess.id}/config`), {
      method: "PATCH",
      headers: { "content-type": "application/json", "x-test-user": "user-4" },
      body: JSON.stringify({
        personaId: persona.id,
        clearRefImage: true,
      }),
    });
    assert.equal(clearPatchRes.status, 200);
    const clearVideoPatch = mockState.configPatches
      .slice(-2)
      .map((p) => p.body as { clear_ref_image?: boolean; ref_image_url?: string })
      .find((b) => b.clear_ref_image === true);
    assert.ok(clearVideoPatch);
    assert.equal(clearVideoPatch.clear_ref_image, true);
    assert.equal(clearVideoPatch.ref_image_url, undefined);

    const b64PatchRes = await fetch(apiUrl(`/sessions/${sess.id}/config`), {
      method: "PATCH",
      headers: { "content-type": "application/json", "x-test-user": "user-4" },
      body: JSON.stringify({
        personaId: persona.id,
        refImageBase64: "AQID",
      }),
    });
    assert.equal(b64PatchRes.status, 200);
    const b64VideoPatch = mockState.configPatches
      .slice(-2)
      .map((p) => p.body as { ref_image_base64?: string; ref_image_url?: string })
      .find((b) => b.ref_image_base64 === "AQID");
    assert.ok(b64VideoPatch);
    assert.equal(b64VideoPatch.ref_image_base64, "AQID");
    assert.equal(b64VideoPatch.ref_image_url, undefined);

    await fetch(apiUrl(`/sessions/${sess.id}`), {
      method: "DELETE",
      headers: { "x-test-user": "user-4" },
    });
  });

  test("5. WebRTC signaling (/sessions/:id/webrtc/*) proxies SDP/ICE with engine TURN creds and removes /ws", async () => {
    await setupDone;
    const pngBytes = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10, 5, 6, 7, 8]);
    const imgAsset = await uploadAsset("user-5", "ref_image", pngBytes, "webrtc.png", "image/png");
    const created = (await (
      await fetch(apiUrl("/sessions"), {
        method: "POST",
        headers: { "content-type": "application/json", "x-test-user": "user-5" },
        body: JSON.stringify({ modalities: ["voice", "video"] }),
      })
    ).json()) as { id: string; connection: { token: string } };
    await waitForReadySession("user-5", created.id);

    // Legacy WebSocket relay route is completely removed (404)
    const legacyWsRes = await fetch(apiUrl(`/sessions/${created.id}/ws`), {
      headers: { "x-test-user": "user-5" },
    });
    assert.equal(legacyWsRes.status, 404);

    // POST /sessions/:id/webrtc/offer resolves asset IDs and injects engine-role TURN creds
    const beforeOfferCount = mockState.webrtcOffers.length;
    const offerRes = await fetch(apiUrl(`/sessions/${created.id}/webrtc/offer`), {
      method: "POST",
      headers: { "content-type": "application/json", "x-test-user": "user-5" },
      body: JSON.stringify({
        sdp: "v=0\r\no=- 1 1 IN IP4 127.0.0.1\r\ns=-\r\nt=0 0\r\n",
        config: {
          prompt: "neon samurai",
          refImageAssetId: imgAsset.id,
        },
      }),
    });
    assert.equal(offerRes.status, 201);
    const answerJson = (await offerRes.json()) as {
      peer_id: string;
      type: string;
      sdp: string;
      voice_active: boolean;
      video_active: boolean;
    };
    assert.equal(answerJson.type, "answer");
    assert.equal(answerJson.voice_active, true);
    assert.equal(answerJson.video_active, true);

    const forwardedEntry = mockState.webrtcOffers[beforeOfferCount]!;
    const forwardedOffer = forwardedEntry.body as {
      sdp: string;
      ice_servers: Array<IceServerConfig>;
      config?: { prompt?: string; ref_image_url?: string };
    };
    assert.equal(forwardedOffer.ice_servers.length, 2);
    assert.match(forwardedOffer.ice_servers[1]?.username ?? "", /:engine$/);
    assert.equal(forwardedOffer.config?.prompt, "neon samurai");
    assert.ok(forwardedOffer.config?.ref_image_url?.includes(imgAsset.id));

    // Verify webrtcOffer mints a full session-TTL JWT (not a 120s short-lived token)
    const offerJwt = (forwardedEntry.auth ?? "").replace(/^Bearer\s+/i, "");
    const jwtPayload = JSON.parse(
      Buffer.from(offerJwt.split(".")[1] ?? "", "base64url").toString("utf8"),
    ) as { iat: number; exp: number };
    assert.ok(
      jwtPayload.exp - jwtPayload.iat >= 600,
      `Expected peer JWT TTL >= 600s, got ${jwtPayload.exp - jwtPayload.iat}s`,
    );

    // POST /sessions/:id/webrtc/ice forwards trickle candidate
    const iceRes = await fetch(apiUrl(`/sessions/${created.id}/webrtc/ice`), {
      method: "POST",
      headers: { "content-type": "application/json", "x-test-user": "user-5" },
      body: JSON.stringify({
        peer_id: answerJson.peer_id,
        candidate: "candidate:1 1 UDP 2122252543 127.0.0.1 54321 typ host",
        sdp_mline_index: 0,
        sdp_mid: "0",
      }),
    });
    assert.equal(iceRes.status, 200);
    assert.deepEqual(await iceRes.json(), { ok: true });
    assert.equal(mockState.webrtcIce.length, 1);

    // POST /sessions/:id/webrtc/ice-restart renegotiates in place with fresh engine TURN creds
    const restartRes = await fetch(apiUrl(`/sessions/${created.id}/webrtc/ice-restart`), {
      method: "POST",
      headers: { "content-type": "application/json", "x-test-user": "user-5" },
      body: JSON.stringify({
        peer_id: answerJson.peer_id,
        sdp: "v=0\r\no=- 1 2 IN IP4 127.0.0.1\r\ns=-\r\nt=0 0\r\n",
      }),
    });
    assert.equal(restartRes.status, 200);
    const restartJson = (await restartRes.json()) as {
      peer_id: string;
      type: string;
      sdp: string;
    };
    assert.equal(restartJson.peer_id, answerJson.peer_id);
    assert.equal(restartJson.type, "answer");
    const forwardedRestart = mockState.webrtcIceRestarts.at(-1)!.body as {
      peer_id: string;
      ice_servers: Array<IceServerConfig>;
    };
    assert.equal(forwardedRestart.peer_id, answerJson.peer_id);
    assert.match(forwardedRestart.ice_servers[1]?.username ?? "", /:engine$/);

    // POST /sessions/:id/webrtc/ice-servers refreshes client-role ICE servers
    const iceServersRes = await fetch(apiUrl(`/sessions/${created.id}/webrtc/ice-servers`), {
      method: "POST",
      headers: { "x-test-user": "user-5" },
    });
    assert.equal(iceServersRes.status, 200);
    const iceServersJson = (await iceServersRes.json()) as {
      iceServers: Array<IceServerConfig>;
      expiresAt: string;
    };
    assert.equal(iceServersJson.iceServers.length, 2);
    assert.match(iceServersJson.iceServers[1]?.username ?? "", /:client$/);
    assert.ok(iceServersJson.expiresAt);

    // DELETE /sessions/:id/webrtc/:peerId tears down peer on engine
    const closeRes = await fetch(
      apiUrl(`/sessions/${created.id}/webrtc/${encodeURIComponent(answerJson.peer_id)}`),
      {
        method: "DELETE",
        headers: { "x-test-user": "user-5" },
      },
    );
    assert.equal(closeRes.status, 200);
    assert.deepEqual(await closeRes.json(), { ok: true });
    assert.equal(mockState.webrtcCloses.at(-1)?.peerId, answerJson.peer_id);

    // Auth & isolation guards
    const unauthOffer = await fetch(apiUrl(`/sessions/${created.id}/webrtc/offer`), {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ sdp: "v=0\r\n" }),
    });
    assert.equal(unauthOffer.status, 401);

    const wrongUserOffer = await fetch(apiUrl(`/sessions/${created.id}/webrtc/offer`), {
      method: "POST",
      headers: { "content-type": "application/json", "x-test-user": "user-1" },
      body: JSON.stringify({ sdp: "v=0\r\n" }),
    });
    assert.equal(wrongUserOffer.status, 404);

    // Unreachable engine -> 502 Bad Gateway
    await Effect.runPromise(
      instanceStoreRef!.create({
        id: "sess-unreachable",
        userId: "user-6",
        personaId: null,
        status: "ready",
        modalities: ["voice"],
        provider: "local",
        providerInstanceId: "mock-unreachable",
        gpuType: "RTX PRO 6000 WS",
        image: "metamorph-engine:latest",
        hourlyRateUsd: 1,
        httpUrl: "http://127.0.0.1:1",
        tlsSupported: false,
        webhookSecret: "sec-unreach",
        idleTimeoutS: 120,
        disconnectTimeoutS: 30,
        maxDurationS: 7200,
        initialPrompt: null,
        refImageAssetId: null,
        refAudioAssetId: null,
      }),
    );
    const badGatewayRes = await fetch(apiUrl("/sessions/sess-unreachable/webrtc/offer"), {
      method: "POST",
      headers: { "content-type": "application/json", "x-test-user": "user-6" },
      body: JSON.stringify({ sdp: "v=0\r\n" }),
    });
    assert.equal(badGatewayRes.status, 502);

    // Stop user-5 session -> subsequent WebRTC offer & ice-servers yield 409 Conflict
    await fetch(apiUrl(`/sessions/${created.id}`), {
      method: "DELETE",
      headers: { "x-test-user": "user-5" },
    });
    const stoppedOfferRes = await fetch(apiUrl(`/sessions/${created.id}/webrtc/offer`), {
      method: "POST",
      headers: { "content-type": "application/json", "x-test-user": "user-5" },
      body: JSON.stringify({ sdp: "v=0\r\n" }),
    });
    assert.equal(stoppedOfferRes.status, 409);

    const stoppedIceRes = await fetch(apiUrl(`/sessions/${created.id}/webrtc/ice-servers`), {
      method: "POST",
      headers: { "x-test-user": "user-5" },
    });
    assert.equal(stoppedIceRes.status, 409);
  });

  test("6. Signed lifecycle webhooks, validation guards, stop & usage summary", async () => {
    await setupDone;
    const sess = (await (
      await fetch(apiUrl("/sessions"), {
        method: "POST",
        headers: { "content-type": "application/json", "x-test-user": "user-7" },
        body: JSON.stringify({ modalities: ["voice"] }),
      })
    ).json()) as { id: string };
    await waitForReadySession("user-7", sess.id);

    const record = await Effect.runPromise(instanceStoreRef!.getById(sess.id));
    assert.ok(record);

    // Unknown instanceId -> 404
    const missingHook = await fetch(apiUrl("/internal/webhooks/engine/does-not-exist"), {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ event: "connected", instance_id: "does-not-exist", timestamp: 1 }),
    });
    assert.equal(missingHook.status, 404);

    // Unsigned webhook -> 401
    const noSig = await fetch(apiUrl(`/internal/webhooks/engine/${record.id}`), {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ event: "connected", instance_id: record.id, timestamp: 1 }),
    });
    assert.equal(noSig.status, 401);

    // Signed webhook with mismatched event.instance_id -> 401
    const mismatchBody = new TextEncoder().encode(
      JSON.stringify({ event: "connected", instance_id: "wrong-id", timestamp: 1 }),
    );
    const mismatchSig = await Effect.runPromise(
      signWebhookPayload(mismatchBody, record.webhookSecret).pipe(Effect.provide(NodeCrypto.layer)),
    );
    const mismatchRes = await fetch(apiUrl(`/internal/webhooks/engine/${record.id}`), {
      method: "POST",
      headers: { "content-type": "application/json", "x-metamorph-signature": mismatchSig },
      body: mismatchBody,
    });
    assert.equal(mismatchRes.status, 401);

    // Valid signed 'connected' webhook -> active
    const connBody = new TextEncoder().encode(
      JSON.stringify({
        event: "connected",
        instance_id: record.id,
        timestamp: 2,
        user_id: "user-7",
      }),
    );
    const connSig = await Effect.runPromise(
      signWebhookPayload(connBody, record.webhookSecret).pipe(Effect.provide(NodeCrypto.layer)),
    );
    const connRes = await fetch(apiUrl(`/internal/webhooks/engine/${record.id}`), {
      method: "POST",
      headers: { "content-type": "application/json", "x-metamorph-signature": connSig },
      body: connBody,
    });
    assert.equal(connRes.status, 200);
    assert.equal(((await connRes.json()) as { status: string }).status, "active");

    // DELETE /sessions/:id calls shutdown + terminates the provider pod
    const beforeShutdowns = mockState.shutdownCalls;
    const stopRes = await fetch(apiUrl(`/sessions/${sess.id}`), {
      method: "DELETE",
      headers: { "x-test-user": "user-7" },
    });
    assert.equal(stopRes.status, 200);
    assert.equal(((await stopRes.json()) as { status: string }).status, "stopped");
    assert.equal(mockState.shutdownCalls, beforeShutdowns + 1);
    assert.ok(terminatedPods.includes(`mock-pod-${sess.id}`));

    // Subsequent webhook on already-terminal session is idempotent (keeps stopped)
    const lateRes = await fetch(apiUrl(`/internal/webhooks/engine/${record.id}`), {
      method: "POST",
      headers: { "content-type": "application/json", "x-metamorph-signature": connSig },
      body: connBody,
    });
    assert.equal(lateRes.status, 200);
    assert.equal(((await lateRes.json()) as { status: string }).status, "stopped");

    // Usage summary reflects stopped session for user-7
    const usageRes = await fetch(apiUrl("/usage/summary"), {
      headers: { "x-test-user": "user-7" },
    });
    assert.equal(usageRes.status, 200);
    const usageJson = (await usageRes.json()) as {
      totalSessions: number;
      activeSessionCount: number;
      byProvider: Record<string, { sessions: number }>;
    };
    assert.equal(usageJson.totalSessions, 1);
    assert.equal(usageJson.activeSessionCount, 0);
    assert.equal(usageJson.byProvider["local"]?.sessions, 1);

    // Voice-only session with dual-modality persona omits video initialConfig
    const voicePersonaRes = await fetch(apiUrl("/personas"), {
      method: "POST",
      headers: { "content-type": "application/json", "x-test-user": "user-8" },
      body: JSON.stringify({
        name: "Dual For User8",
        modalities: ["voice", "video"],
        prompt: "Neon suit",
      }),
    });
    assert.equal(voicePersonaRes.status, 201);
    const voicePersona = (await voicePersonaRes.json()) as { id: string };

    const webrtcCreate = await fetch(apiUrl("/sessions"), {
      method: "POST",
      headers: { "content-type": "application/json", "x-test-user": "user-8" },
      body: JSON.stringify({ modalities: ["voice"], personaId: voicePersona.id }),
    });
    assert.equal(webrtcCreate.status, 201);
    const webrtcSession = (await webrtcCreate.json()) as {
      id: string;
      connection: { mode: string; signalingUrl: string };
      initialConfig: { prompt: string | null; refImageUrl: string | null };
    };
    assert.equal(webrtcSession.connection.mode, "webrtc");
    assert.match(webrtcSession.connection.signalingUrl, /\/sessions\/[^/]+\/webrtc$/);
    assert.equal(webrtcSession.initialConfig.prompt, null);
    assert.equal(webrtcSession.initialConfig.refImageUrl, null);

    const badModToken = await fetch(apiUrl(`/sessions/${webrtcSession.id}/token`), {
      method: "POST",
      headers: { "content-type": "application/json", "x-test-user": "user-8" },
      body: JSON.stringify({ modalities: ["video"] }),
    });
    assert.equal(badModToken.status, 403);

    const rec2 = await Effect.runPromise(instanceStoreRef!.getById(webrtcSession.id));
    const shutBody = new TextEncoder().encode(
      JSON.stringify({
        event: "shutting_down",
        instance_id: webrtcSession.id,
        timestamp: 3,
        user_id: "user-8",
        reason: "idle",
      }),
    );
    const shutSig = await Effect.runPromise(
      signWebhookPayload(shutBody, rec2!.webhookSecret).pipe(Effect.provide(NodeCrypto.layer)),
    );
    const shutRes = await fetch(apiUrl(`/internal/webhooks/engine/${webrtcSession.id}`), {
      method: "POST",
      headers: { "content-type": "application/json", "x-metamorph-signature": shutSig },
      body: shutBody,
    });
    assert.equal(shutRes.status, 200);
    assert.equal(((await shutRes.json()) as { status: string }).status, "stopped");
  });

  test("derives preferredRegions and regional TURN servers from cf-ipcountry header and allows explicit preferredRegions override", async () => {
    await setupDone;

    // 1) Session created with cf-ipcountry: NG -> prefers NG + EU GPU hubs and EU TURN host
    const geoCreate = await fetch(apiUrl("/sessions"), {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-test-user": "user-8",
        "cf-ipcountry": "NG",
      },
      body: JSON.stringify({ modalities: ["voice"] }),
    });
    assert.equal(geoCreate.status, 201);
    const geoSess = (await geoCreate.json()) as {
      id: string;
      connection: { iceServers: ReadonlyArray<IceServerConfig> };
    };
    const regions = provisionedPreferredRegions.get(geoSess.id);
    assert.ok(regions && regions.length > 1);
    assert.equal(regions[0], "NG");
    assert.ok(regions.includes("DE"));
    assert.ok(
      geoSess.connection.iceServers.some((srv) =>
        srv.urls.some((u) => u.includes("turn-eu.example.test")),
      ),
    );

    // Wait for readiness watcher so we can test /webrtc/offer + /webrtc/ice-servers regional TURN
    const deadline = Date.now() + 2000;
    while (Date.now() < deadline) {
      const st = await fetch(apiUrl(`/sessions/${geoSess.id}`), {
        headers: { "x-test-user": "user-8", "cf-ipcountry": "NG" },
      });
      const body = (await st.json()) as { status: string };
      if (body.status === "ready") break;
      await new Promise((r) => setTimeout(r, 25));
    }

    const beforeOffers = mockState.webrtcOffers.length;
    const offerRes = await fetch(apiUrl(`/sessions/${geoSess.id}/webrtc/offer`), {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-test-user": "user-8",
        "cf-ipcountry": "NG",
      },
      body: JSON.stringify({ sdp: "v=0\r\nm=audio 9 UDP/TLS/RTP/SAVPF 111\r\n" }),
    });
    assert.equal(offerRes.status, 201);
    const forwardedOffer = mockState.webrtcOffers[beforeOffers]?.body as {
      ice_servers?: ReadonlyArray<IceServerConfig>;
    };
    assert.ok(
      forwardedOffer?.ice_servers?.some((srv) =>
        srv.urls.some((u) => u.includes("turn-eu.example.test")),
      ),
    );

    const iceRefresh = await fetch(apiUrl(`/sessions/${geoSess.id}/webrtc/ice-servers`), {
      method: "POST",
      headers: { "x-test-user": "user-8", "cf-ipcountry": "US" },
    });
    assert.equal(iceRefresh.status, 200);
    const refreshed = (await iceRefresh.json()) as { iceServers: ReadonlyArray<IceServerConfig> };
    assert.ok(
      refreshed.iceServers.some((srv) => srv.urls.some((u) => u.includes("turn-us.example.test"))),
    );

    // Stop session and verify explicit preferredRegions overrides cf-ipcountry
    const stopGeo = await fetch(apiUrl(`/sessions/${geoSess.id}`), {
      method: "DELETE",
      headers: { "x-test-user": "user-8" },
    });
    assert.equal(stopGeo.status, 200);

    const overrideCreate = await fetch(apiUrl("/sessions"), {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-test-user": "user-8",
        "cf-ipcountry": "DE",
      },
      body: JSON.stringify({ modalities: ["voice"], preferredRegions: ["us", "CA"] }),
    });
    assert.equal(overrideCreate.status, 201);
    const overrideSess = (await overrideCreate.json()) as { id: string };
    assert.deepEqual(provisionedPreferredRegions.get(overrideSess.id), ["US", "CA"]);

    const stopOverride = await fetch(apiUrl(`/sessions/${overrideSess.id}`), {
      method: "DELETE",
      headers: { "x-test-user": "user-8" },
    });
    assert.equal(stopOverride.status, 200);
  });
});
