import assert from "node:assert/strict";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { after, describe, test } from "node:test";

import { NodeCrypto, NodeHttpServer, NodeWS } from "@effect/platform-node";
import { FrameFlags, Track, VideoCodec, packFrame, unpackFrame } from "@metamorph/shared";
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
import { AssetRepository, PersonaRepository, UsageRepository } from "../src/repositories/index.ts";
import { AppRoutes } from "../src/server.ts";
import { AudioProcessor } from "../src/services/audio-processor.ts";
import { Auth, type AuthShape } from "../src/services/auth.ts";
import { EngineTokenService } from "../src/services/engine-tokens.ts";
import { ObjectStorage } from "../src/services/storage.ts";

interface MockEngineState {
  readonly configPatches: Array<{ readonly auth: string | undefined; readonly body: unknown }>;
  readonly multipartUploads: Array<{
    readonly auth: string | undefined;
    readonly bodyText: string;
  }>;
  shutdownCalls: number;
  readonly wsTextReceived: Array<string>;
  readonly wsBinarySeqs: Array<number>;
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

describe("Engine API, Orchestrator, Assets, Personas, SSE & WS Relay", () => {
  const mockState: MockEngineState = {
    configPatches: [],
    multipartUploads: [],
    shutdownCalls: 0,
    wsTextReceived: [],
    wsBinarySeqs: [],
  };

  let tokenServiceRef: EngineTokenService["Service"] | undefined;
  let mockEnginePort = 0;
  let apiPort = 0;
  const terminatedPods: Array<string> = [];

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

    res.writeHead(404);
    res.end();
  });

  const mockWss = new NodeWS.WebSocketServer({ noServer: true });
  mockEngineServer.on("upgrade", (req, socket, head) => {
    if ((req.url ?? "").startsWith("/ws/session")) {
      mockWss.handleUpgrade(req, socket, head, (ws) => {
        ws.on("message", async (data, isBinary) => {
          if (!isBinary) {
            const text = data.toString("utf8");
            mockState.wsTextReceived.push(text);
            const msg = JSON.parse(text) as { type?: string; token?: string };
            if (msg.type === "auth" && msg.token && tokenServiceRef) {
              const verified = await Effect.runPromise(
                tokenServiceRef.verifySessionToken(msg.token).pipe(Effect.result),
              );
              if (verified._tag === "Success") {
                ws.send(
                  JSON.stringify({
                    type: "auth_ok",
                    user_id: verified.success.sub,
                    instance_id: verified.success.aud,
                    authorized_modalities: verified.success.modalities,
                    enabled_modalities: ["voice", "video"],
                    assets: {
                      has_prompt: true,
                      has_ref_image: false,
                      has_ref_audio: false,
                      voice_ready: true,
                      video_ready: true,
                    },
                  }),
                );
                return;
              }
            }
            ws.send(JSON.stringify({ type: "error", message: "unauthorized" }));
            return;
          }

          const raw =
            data instanceof ArrayBuffer
              ? new Uint8Array(data)
              : Array.isArray(data)
                ? new Uint8Array(Buffer.concat(data))
                : new Uint8Array(data);
          const { header, payload } = unpackFrame(raw);
          mockState.wsBinarySeqs.push(header.seq);
          const echoed = packFrame({
            track: header.track,
            codec: header.codec,
            flags: header.flags,
            seq: header.seq + 1,
            ptsUs: header.ptsUs,
            payload,
          });
          ws.send(echoed, { binary: true });
        });
      });
    } else {
      socket.destroy();
    }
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
      provision: (req) =>
        Effect.succeed({
          provider: "local",
          providerInstanceId: `mock-pod-${req.instanceId}`,
          gpuType: "NVIDIA RTX 5090",
          hourlyRateUsd: 1.5,
          httpUrl: `http://127.0.0.1:${mockEnginePort}`,
          wsUrl: `ws://127.0.0.1:${mockEnginePort}/ws/session`,
          tlsSupported: false,
        }),
      getStatus: () =>
        Effect.succeed({
          status: "running",
          httpUrl: `http://127.0.0.1:${mockEnginePort}`,
          wsUrl: `ws://127.0.0.1:${mockEnginePort}/ws/session`,
          tlsSupported: false,
        }),
      terminate: (id) =>
        Effect.sync(() => {
          terminatedPods.push(id);
        }),
      listManaged: Effect.succeed([]),
    };

    const infraLayer = Layer.mergeAll(
      NodeCrypto.layer,
      FetchHttpClient.layer,
      NodeWS.layerWebSocketConstructor,
    );
    const baseServices = Layer.mergeAll(
      makeTestAuthLayer(),
      AudioProcessor.layerNoop,
      ObjectStorage.layerMemory({ baseUrl: "http://127.0.0.1:3001" }),
      EngineTokenService.layerEphemeral(),
      AssetRepository.layerMemory,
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
    mockWss.close();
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
        videoConfig: { num_inference_steps: 4, seed: 77 },
        audioConfig: { diffusion_steps: 24, cfg_rate: 0.65 },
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
        quality: "high",
      }),
    });
    assert.equal(createRes.status, 201);
    const session = (await createRes.json()) as {
      id: string;
      status: string;
      modalities: Array<string>;
      connection: { mode: string; wsUrl: string | null; token: string | null };
      initialConfig: {
        prompt: string | null;
        refImageUrl: string | null;
        video: { num_inference_steps?: number; seed?: number } | null;
        audio: { diffusion_steps?: number; cfg_rate?: number } | null;
      };
    };
    assert.deepEqual(session.modalities, ["voice", "video"]);
    assert.equal(session.connection.mode, "relay");
    assert.ok(session.connection.token);
    assert.match(session.connection.wsUrl!, /\/sessions\/[^/]+\/ws$/);
    assert.equal(session.initialConfig.prompt, "Updated cyberpunk suit");
    assert.ok(session.initialConfig.refImageUrl?.includes(imgAsset.id));
    assert.deepEqual(session.initialConfig.video, { num_inference_steps: 4, seed: 77 });
    assert.deepEqual(session.initialConfig.audio, { diffusion_steps: 24, cfg_rate: 0.65 });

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

    // GET /sessions/active and GET /sessions/:id preserve persona video/audio configs
    const activeRes = await fetch(apiUrl("/sessions/active"), {
      headers: { "x-test-user": "user-3" },
    });
    assert.equal(activeRes.status, 200);
    const activeJson = (await activeRes.json()) as typeof session;
    assert.equal(activeJson.status, "ready");
    assert.deepEqual(activeJson.initialConfig.video, { num_inference_steps: 4, seed: 77 });
    assert.deepEqual(activeJson.initialConfig.audio, { diffusion_steps: 24, cfg_rate: 0.65 });

    const getRes = await fetch(apiUrl(`/sessions/${session.id}`), {
      headers: { "x-test-user": "user-3" },
    });
    assert.equal(getRes.status, 200);
    const getJson = (await getRes.json()) as typeof session;
    assert.deepEqual(getJson.initialConfig.video, { num_inference_steps: 4, seed: 77 });
    assert.deepEqual(getJson.initialConfig.audio, { diffusion_steps: 24, cfg_rate: 0.65 });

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

  test("5. WebSocket relay (/sessions/:id/ws) preserves frames and enforces auth/status/upstream errors", async () => {
    await setupDone;
    const created = (await (
      await fetch(apiUrl("/sessions"), {
        method: "POST",
        headers: { "content-type": "application/json", "x-test-user": "user-5" },
        body: JSON.stringify({ modalities: ["voice", "video"] }),
      })
    ).json()) as { id: string; connection: { token: string } };
    await waitForReadySession("user-5", created.id);

    // Happy-path binary & JSON relay
    const wsUrl = `ws://127.0.0.1:${apiPort}/sessions/${created.id}/ws?token=${encodeURIComponent(created.connection.token)}`;
    const ws = new NodeWS.WebSocket(wsUrl);
    await new Promise<void>((resolve, reject) => {
      ws.once("open", () => resolve());
      ws.once("error", reject);
    });

    const authReplyPromise = new Promise<{ text: string; isBinary: boolean }>((resolve) => {
      ws.once("message", (data, isBinary) => {
        resolve({ text: data.toString("utf8"), isBinary });
      });
    });
    ws.send(JSON.stringify({ type: "auth", token: created.connection.token }));
    const authReply = await authReplyPromise;
    assert.equal(authReply.isBinary, false);
    const authJson = JSON.parse(authReply.text) as { type: string; user_id: string };
    assert.equal(authJson.type, "auth_ok");
    assert.equal(authJson.user_id, "user-5");

    const mediaPayload = new Uint8Array([0xaa, 0xbb, 0xcc, 0xdd]);
    const packed = packFrame({
      track: Track.VIDEO,
      codec: VideoCodec.H264_ANNEXB,
      flags: FrameFlags.KEYFRAME,
      seq: 7,
      ptsUs: 90_000n,
      payload: mediaPayload,
    });
    const binaryReplyPromise = new Promise<{ data: Uint8Array; isBinary: boolean }>((resolve) => {
      ws.once("message", (data, isBinary) => {
        const bytes =
          data instanceof ArrayBuffer
            ? new Uint8Array(data)
            : Array.isArray(data)
              ? new Uint8Array(Buffer.concat(data))
              : new Uint8Array(data);
        resolve({ data: bytes, isBinary });
      });
    });
    ws.send(packed, { binary: true });
    const binaryReply = await binaryReplyPromise;
    assert.equal(binaryReply.isBinary, true);
    const unpacked = unpackFrame(binaryReply.data);
    assert.equal(unpacked.header.seq, 8);
    assert.equal(unpacked.header.ptsUs, 90_000n);
    assert.deepEqual([...unpacked.payload], [...mediaPayload]);

    ws.close(1000, "done");
    await new Promise<void>((resolve) => ws.once("close", () => resolve()));

    // Error paths over HTTP before upgrade
    const unauthRes = await fetch(apiUrl(`/sessions/${created.id}/ws`));
    assert.equal(unauthRes.status, 401);

    const wrongUserRes = await fetch(apiUrl(`/sessions/${created.id}/ws`), {
      headers: { "x-test-user": "user-1" },
    });
    assert.equal(wrongUserRes.status, 404);

    // Seed an unreachable ready session -> 502 Bad Gateway
    await Effect.runPromise(
      instanceStoreRef!.create({
        id: "sess-unreachable",
        userId: "user-6",
        personaId: null,
        status: "ready",
        modalities: ["voice"],
        quality: "standard",
        provider: "local",
        providerInstanceId: "mock-unreachable",
        gpuType: "NVIDIA RTX 5090",
        image: "metamorph-engine:voice",
        hourlyRateUsd: 1,
        httpUrl: "http://127.0.0.1:1",
        wsUrl: "ws://127.0.0.1:1/ws/session",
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
    const badGatewayRes = await fetch(apiUrl("/sessions/sess-unreachable/ws"), {
      headers: { "x-test-user": "user-6" },
    });
    assert.equal(badGatewayRes.status, 502);

    // Stop user-5 session -> subsequent WS upgrade yields 409 Conflict
    await fetch(apiUrl(`/sessions/${created.id}`), {
      method: "DELETE",
      headers: { "x-test-user": "user-5" },
    });
    const stoppedWsRes = await fetch(
      apiUrl(`/sessions/${created.id}/ws?token=${encodeURIComponent(created.connection.token)}`),
    );
    assert.equal(stoppedWsRes.status, 409);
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

    const relayCreate = await fetch(apiUrl("/sessions"), {
      method: "POST",
      headers: { "content-type": "application/json", "x-test-user": "user-8" },
      body: JSON.stringify({ modalities: ["voice"], personaId: voicePersona.id }),
    });
    assert.equal(relayCreate.status, 201);
    const relaySession = (await relayCreate.json()) as {
      id: string;
      connection: { mode: string; wsUrl: string; relayWsUrl: string };
      initialConfig: { prompt: string | null; refImageUrl: string | null };
    };
    assert.equal(relaySession.connection.mode, "relay");
    assert.equal(relaySession.connection.wsUrl, relaySession.connection.relayWsUrl);
    assert.equal(relaySession.initialConfig.prompt, null);
    assert.equal(relaySession.initialConfig.refImageUrl, null);

    const badModToken = await fetch(apiUrl(`/sessions/${relaySession.id}/token`), {
      method: "POST",
      headers: { "content-type": "application/json", "x-test-user": "user-8" },
      body: JSON.stringify({ modalities: ["video"] }),
    });
    assert.equal(badModToken.status, 403);

    const rec2 = await Effect.runPromise(instanceStoreRef!.getById(relaySession.id));
    const shutBody = new TextEncoder().encode(
      JSON.stringify({
        event: "shutting_down",
        instance_id: relaySession.id,
        timestamp: 3,
        user_id: "user-8",
        reason: "idle",
      }),
    );
    const shutSig = await Effect.runPromise(
      signWebhookPayload(shutBody, rec2!.webhookSecret).pipe(Effect.provide(NodeCrypto.layer)),
    );
    const shutRes = await fetch(apiUrl(`/internal/webhooks/engine/${relaySession.id}`), {
      method: "POST",
      headers: { "content-type": "application/json", "x-metamorph-signature": shutSig },
      body: shutBody,
    });
    assert.equal(shutRes.status, 200);
    assert.equal(((await shutRes.json()) as { status: string }).status, "stopped");
  });
});
