import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { describe, test } from "node:test";

import { NodeCrypto, NodeHttpServer } from "@effect/platform-node";
import { Effect, Exit, Layer, Scope } from "effect";
import { FetchHttpClient, HttpRouter } from "effect/http";

import {
  OfflineColabManager,
  makeColabApiClient,
  makeOfflineColabManager,
  uuidToColabNbh,
  type ColabApiClientShape,
  type ColabAssignment,
} from "../src/offline/index.ts";
import {
  EngineClient,
  EngineOrchestrator,
  InstanceStore,
  OrchestratorConfig,
  OrchestratorEventBus,
  ProviderRegistry,
  defaultOrchestratorConfig,
  type GpuProvider,
} from "../src/orchestrator/index.ts";
import {
  AssetRepository,
  OfflineColabRuntimeRepository,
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

/** Minimal RFC 6455 single-frame text encoder/decoder for local Jupyter WS tests. */
function encodeWsTextFrame(text: string): Buffer {
  const payload = Buffer.from(text, "utf8");
  if (payload.length < 126) {
    return Buffer.concat([Buffer.from([0x81, payload.length]), payload]);
  }
  const header = Buffer.alloc(4);
  header[0] = 0x81;
  header[1] = 126;
  header.writeUInt16BE(payload.length, 2);
  return Buffer.concat([header, payload]);
}

function decodeWsClientFrame(buf: Buffer): string | null {
  if (buf.length < 6) return null;
  const masked = (buf[1]! & 0x80) !== 0;
  let len = buf[1]! & 0x7f;
  let offset = 2;
  if (len === 126) {
    if (buf.length < 8) return null;
    len = buf.readUInt16BE(2);
    offset = 4;
  } else if (len === 127) {
    if (buf.length < 14) return null;
    len = Number(buf.readBigUInt64BE(2));
    offset = 10;
  }
  if (!masked) return null;
  const maskKey = buf.subarray(offset, offset + 4);
  offset += 4;
  if (buf.length < offset + len) return null;
  const out = Buffer.alloc(len);
  for (let i = 0; i < len; i++) {
    out[i] = buf[offset + i]! ^ maskKey[i % 4]!;
  }
  return out.toString("utf8");
}

function makeTestAuthLayer() {
  const shape: AuthShape = {
    instance: {} as never,
    handler: () => Effect.succeed(new Response("unused", { status: 404 })),
    getSession: (headers: Headers) => {
      const uid = headers.get("x-test-user");
      if (!uid) return Effect.succeed(null);
      const now = new Date();
      return Effect.succeed({
        user: {
          id: uid,
          email: `${uid}@example.com`,
          name: uid,
          emailVerified: true,
          image: null,
          createdAt: now,
          updatedAt: now,
        },
        session: {
          id: `sess-${uid}`,
          userId: uid,
          token: `tok-${uid}`,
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

describe("Google Colab API client (OAuth refresh + tunnel REST + Jupyter WS)", () => {
  test("exchanges refresh token, assigns T4, runs kernel code over WS, and unassigns", async () => {
    let tokenCalls = 0;
    let assignPosts = 0;
    let unassignPosts = 0;
    let executedCode = "";
    let wsProxyTokenHeader = "";
    const activeAssignments = new Map<string, ColabAssignment>();

    const srv = createServer((req, res) => {
      const url = new URL(req.url ?? "/", "http://127.0.0.1");
      const chunks: Array<Buffer> = [];
      req.on("data", (c: Buffer) => chunks.push(c));
      req.on("end", () => {
        const bodyStr = Buffer.concat(chunks).toString("utf8");

        if (req.method === "POST" && url.pathname === "/oauth/token") {
          tokenCalls += 1;
          assert.match(bodyStr, /grant_type=refresh_token/);
          assert.match(bodyStr, /refresh_token=test-refresh-tok/);
          res.writeHead(200, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ access_token: "ya29.mock-access", expires_in: 3600 }));
          return;
        }

        if (url.pathname.startsWith("/tun/m/")) {
          assert.equal(req.headers["authorization"], "Bearer ya29.mock-access");
          assert.equal(req.headers["x-colab-client-agent"], "colab-cli");
          assert.equal(url.searchParams.get("authuser"), "0");
        }

        if (req.method === "GET" && url.pathname === "/tun/m/assign") {
          assert.equal(url.searchParams.get("accelerator"), "T4");
          assert.equal(url.searchParams.get("variant"), "GPU");
          res.writeHead(200, { "Content-Type": "application/json" });
          res.end(
            ")]}'\n" +
              JSON.stringify({
                acc: "T4",
                nbh: url.searchParams.get("nbh"),
                token: "xsrf-assign-123",
                variant: "GPU",
              }),
          );
          return;
        }

        if (req.method === "POST" && url.pathname === "/tun/m/assign") {
          assignPosts += 1;
          assert.equal(req.headers["x-goog-colab-token"], "xsrf-assign-123");
          const port = (srv.address() as AddressInfo).port;
          const assigned: ColabAssignment = {
            endpoint: "m-s-t4-ep1",
            accelerator: "T4",
            runtimeProxyInfo: {
              token: "proxy-tok-xyz",
              tokenExpiresInSeconds: 3600,
              url: `http://127.0.0.1:${port}`,
            },
          };
          activeAssignments.set(assigned.endpoint, assigned);
          res.writeHead(200, { "Content-Type": "application/json" });
          res.end(")]}'\n" + JSON.stringify(assigned));
          return;
        }

        if (req.method === "GET" && url.pathname === "/tun/m/assignments") {
          res.writeHead(200, { "Content-Type": "application/json" });
          res.end(
            ")]}'\n" + JSON.stringify({ assignments: Array.from(activeAssignments.values()) }),
          );
          return;
        }

        if (req.method === "GET" && url.pathname === "/tun/m/unassign/m-s-t4-ep1") {
          res.writeHead(200, { "Content-Type": "application/json" });
          res.end(")]}'\n" + JSON.stringify({ token: "xsrf-unassign-456" }));
          return;
        }

        if (req.method === "POST" && url.pathname === "/tun/m/unassign/m-s-t4-ep1") {
          unassignPosts += 1;
          assert.equal(req.headers["x-goog-colab-token"], "xsrf-unassign-456");
          activeAssignments.delete("m-s-t4-ep1");
          res.writeHead(200, { "Content-Type": "application/json" });
          res.end(")]}'\n{}");
          return;
        }

        if (req.method === "POST" && url.pathname === "/api/kernels") {
          assert.equal(req.headers["x-colab-runtime-proxy-token"], "proxy-tok-xyz");
          res.writeHead(201, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ id: "kernel-1", name: "python3", execution_state: "idle" }));
          return;
        }

        if (req.method === "GET" && url.pathname === "/api/kernels") {
          assert.equal(req.headers["x-colab-runtime-proxy-token"], "proxy-tok-xyz");
          res.writeHead(200, { "Content-Type": "application/json" });
          res.end(JSON.stringify([{ id: "kernel-1", name: "python3", execution_state: "idle" }]));
          return;
        }

        res.writeHead(404);
        res.end();
      });
    });

    const upgradedSockets = new Set<import("node:stream").Duplex>();
    srv.on("upgrade", (req, socket) => {
      upgradedSockets.add(socket);
      socket.on("close", () => upgradedSockets.delete(socket));
      wsProxyTokenHeader = String(req.headers["x-colab-runtime-proxy-token"] ?? "");
      const key = String(req.headers["sec-websocket-key"] ?? "");
      const accept = createHash("sha1")
        .update(`${key}258EAFA5-E914-47DA-95CA-C5AB0DC85B11`)
        .digest("base64");
      socket.write(
        "HTTP/1.1 101 Switching Protocols\r\n" +
          "Upgrade: websocket\r\n" +
          "Connection: Upgrade\r\n" +
          `Sec-WebSocket-Accept: ${accept}\r\n\r\n`,
      );
      socket.on("data", (buf: Buffer) => {
        const text = decodeWsClientFrame(buf);
        if (!text) return;
        const msg = JSON.parse(text) as {
          header: { msg_id: string };
          content: { code: string };
        };
        executedCode = msg.content.code;
        const msgId = msg.header.msg_id;
        socket.write(
          encodeWsTextFrame(
            JSON.stringify({
              msg_type: "stream",
              parent_header: { msg_id: msgId },
              content: { name: "stdout", text: "METAMORPH_COLAB_WORKER_STARTED pid=42\n" },
            }),
          ),
        );
        socket.write(
          encodeWsTextFrame(
            JSON.stringify({
              msg_type: "status",
              parent_header: { msg_id: msgId },
              content: { execution_state: "idle" },
            }),
          ),
        );
      });
    });

    await new Promise<void>((resolve) => srv.listen(0, "127.0.0.1", () => resolve()));
    const port = (srv.address() as AddressInfo).port;
    const base = `http://127.0.0.1:${port}`;

    try {
      assert.equal(uuidToColabNbh("12345678-1234-1234-1234-123456789abc").length, 44);

      const client = makeColabApiClient({
        refreshToken: "test-refresh-tok",
        tokenUri: `${base}/oauth/token`,
        colabDomain: base,
      });

      const assigned = await Effect.runPromise(
        client.assignRuntime({
          notebookHash: "12345678-1234-1234-1234-123456789abc",
          accelerator: "T4",
        }),
      );
      assert.equal(assigned.endpoint, "m-s-t4-ep1");
      assert.equal(assignPosts, 1);
      assert.equal(tokenCalls, 1);

      const listed = await Effect.runPromise(client.listAssignments());
      assert.equal(listed.length, 1);
      assert.equal(tokenCalls, 1); // cached access token reused

      const kernel = await Effect.runPromise(
        client.startKernel(assigned.runtimeProxyInfo.url, assigned.runtimeProxyInfo.token),
      );
      assert.equal(kernel.id, "kernel-1");

      const execRes = await Effect.runPromise(
        client.executeCode({
          proxyUrl: assigned.runtimeProxyInfo.url,
          proxyToken: assigned.runtimeProxyInfo.token,
          kernelId: kernel.id,
          code: "print('hello')",
        }),
      );
      assert.equal(wsProxyTokenHeader, "proxy-tok-xyz");
      assert.equal(executedCode, "print('hello')");
      assert.match(execRes.stdout, /METAMORPH_COLAB_WORKER_STARTED/);

      const kernels = await Effect.runPromise(
        client.listKernels(assigned.runtimeProxyInfo.url, assigned.runtimeProxyInfo.token),
      );
      assert.equal(kernels.length, 1);

      await Effect.runPromise(client.unassignRuntime(assigned.endpoint));
      assert.equal(unassignPosts, 1);
      const afterUnassign = await Effect.runPromise(client.listAssignments());
      assert.equal(afterUnassign.length, 0);
    } finally {
      for (const s of upgradedSockets) {
        s.destroy();
      }
      srv.closeAllConnections();
      await new Promise<void>((resolve) => srv.close(() => resolve()));
    }
  });
});

describe("OfflineColabManager scale-to-zero lifecycle + per-runtime worker auth", () => {
  test("auto-spins up on enqueue, reuses warm T4, unassigns after idle, and recovers preemption", async () => {
    const prevSecret = process.env["OFFLINE_WORKER_SECRET"];
    delete process.env["OFFLINE_WORKER_SECRET"]; // Prove zero static secret is needed!

    const probeServer = createServer();
    await new Promise<void>((resolve) => probeServer.listen(0, "127.0.0.1", () => resolve()));
    const apiPort = (probeServer.address() as AddressInfo).port;
    await new Promise<void>((resolve) => probeServer.close(() => resolve()));
    const baseUrl = `http://127.0.0.1:${apiPort}`;

    let assignCount = 0;
    let unassignCount = 0;
    let lastExecutedCode = "";
    const remoteRuntimes = new Map<string, ColabAssignment>();

    const mockColabClient: ColabApiClientShape = {
      listAssignments: () => Effect.succeed(Array.from(remoteRuntimes.values())),
      assignRuntime: ({ accelerator }) =>
        Effect.sync(() => {
          assignCount += 1;
          const endpoint = `m-s-t4-${assignCount}`;
          const assignment: ColabAssignment = {
            endpoint,
            accelerator,
            runtimeProxyInfo: {
              token: `proxy-${assignCount}`,
              tokenExpiresInSeconds: 3600,
              url: `https://mock-colab-${assignCount}.example.test`,
            },
          };
          remoteRuntimes.set(endpoint, assignment);
          return assignment;
        }),
      unassignRuntime: (endpoint) =>
        Effect.sync(() => {
          unassignCount += 1;
          remoteRuntimes.delete(endpoint);
        }),
      startKernel: () => Effect.succeed({ id: `k-${assignCount}`, name: "python3" }),
      listKernels: () => Effect.succeed([{ id: `k-${assignCount}`, executionState: "idle" }]),
      executeCode: ({ code }) =>
        Effect.sync(() => {
          lastExecutedCode = code;
          return { stdout: "METAMORPH_COLAB_WORKER_STARTED pid=100\n", stderr: "" };
        }),
    };

    const noopProvider: GpuProvider = {
      name: "local",
      provision: () => Effect.die("unused"),
      getStatus: () => Effect.die("unused"),
      terminate: () => Effect.void,
      listManaged: Effect.succeed([]),
    };

    const infraLayer = Layer.mergeAll(NodeCrypto.layer, FetchHttpClient.layer);
    const jobsLayer = OfflineJobRepository.layerMemory;
    const runtimesLayer = OfflineColabRuntimeRepository.layerMemory;

    const colabManagerLayer = Layer.effect(
      OfflineColabManager,
      Effect.gen(function* () {
        const jobs = yield* OfflineJobRepository;
        const runtimes = yield* OfflineColabRuntimeRepository;
        return makeOfflineColabManager({
          config: {
            enabled: true,
            accelerator: "T4",
            idleTimeoutS: 1,
            startupTimeoutS: 60,
            reconcileIntervalS: 15,
            apiPublicUrl: baseUrl,
            repoUrl: "https://github.com/nucleuseru/metamorph.git",
            gitRef: "development",
          },
          client: mockColabClient,
          jobs,
          runtimes,
        });
      }),
    );

    const baseServices = Layer.mergeAll(
      makeTestAuthLayer(),
      AudioProcessor.layerNoop,
      ObjectStorage.layerMemory({ baseUrl }),
      EngineTokenService.layerEphemeral(),
      TurnService.layerFrom({ host: "127.0.0.1", port: 3478, secret: "s", ttlSeconds: 3600 }),
      AssetRepository.layerMemory,
      jobsLayer,
      runtimesLayer,
      PersonaRepository.layerMemory,
      InstanceStore.layerMemory,
      OrchestratorConfig.layerFrom(defaultOrchestratorConfig),
      ProviderRegistry.layerFrom([noopProvider]),
      EngineClient.layer,
      OrchestratorEventBus.layer,
    ).pipe(Layer.provideMerge(infraLayer));

    const usageAndServices = UsageRepository.layerFromStore.pipe(Layer.provideMerge(baseServices));

    const services = Layer.mergeAll(EngineOrchestrator.layer, colabManagerLayer).pipe(
      Layer.provideMerge(usageAndServices),
    );

    const serverLayer = HttpRouter.serve(AppRoutes).pipe(
      Layer.provideMerge(services),
      Layer.provide(NodeHttpServer.layer(createServer, { host: "127.0.0.1", port: apiPort })),
    );

    const scope = Scope.makeUnsafe();
    try {
      const ctx = await Effect.runPromise(Layer.buildWithScope(serverLayer, scope));
      const manager = ctx.mapUnsafe.get(OfflineColabManager.key) as OfflineColabManager["Service"];
      const runtimesRepo = ctx.mapUnsafe.get(
        OfflineColabRuntimeRepository.key,
      ) as OfflineColabRuntimeRepository["Service"];

      // 0) Starts asleep at 0 runtimes
      const initialList = await fetch(`${baseUrl}/offline-jobs`, {
        headers: { "x-test-user": "u1" },
      });
      assert.equal(initialList.status, 200);
      const initialJson = (await initialList.json()) as {
        jobs: unknown[];
        worker: { enabled: boolean; status: string };
      };
      assert.equal(initialJson.worker.enabled, true);
      assert.equal(initialJson.worker.status, "idle");
      assert.equal(assignCount, 0);

      // 1) Create, upload, and enqueue Job 1 -> triggers automatic Colab T4 spin-up
      const create1 = await fetch(`${baseUrl}/offline-jobs`, {
        method: "POST",
        headers: { "Content-Type": "application/json", "x-test-user": "u1" },
        body: JSON.stringify({
          mode: "video_only",
          prompt: "turn into cyberpunk",
          sourceFilename: "clip1.mp4",
          sourceMimeType: "video/mp4",
          sourceByteSize: 100,
        }),
      });
      assert.equal(create1.status, 201);
      const { job: job1, uploadUrl: uploadUrl1 } = (await create1.json()) as {
        job: { id: string };
        uploadUrl: string;
      };
      await fetch(uploadUrl1, {
        method: "PUT",
        headers: { "Content-Type": "video/mp4" },
        body: Buffer.from("fake-mp4-1"),
      });

      const enq1 = await fetch(`${baseUrl}/offline-jobs/${job1.id}/enqueue`, {
        method: "POST",
        headers: { "x-test-user": "u1" },
      });
      assert.equal(enq1.status, 200);

      // Ensure reconcile completes (notifyJobQueued forks; await reconcileOnce deterministically)
      await Effect.runPromise(manager.reconcileOnce);
      assert.equal(assignCount, 1);
      assert.match(lastExecutedCode, /metamorph_bootstrap\.py/);

      const activeRt = await Effect.runPromise(runtimesRepo.getActive());
      assert.ok(activeRt);
      assert.equal(activeRt.endpoint, "m-s-t4-1");
      assert.equal(activeRt.status, "starting");

      // 2) Worker authenticates with its per-runtime secret (no static OFFLINE_WORKER_SECRET!)
      const claim1 = await fetch(`${baseUrl}/internal/offline-worker/claim`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${activeRt.workerSecret}`,
        },
        body: JSON.stringify({ worker_id: "colab-m-s-t4-1" }),
      });
      assert.equal(claim1.status, 200);
      const claimed1 = (await claim1.json()) as { job_id: string; output_upload_url: string };
      assert.equal(claimed1.job_id, job1.id);

      const runningRt = await Effect.runPromise(runtimesRepo.getActive());
      assert.equal(runningRt?.status, "running");

      // Upload output and complete Job 1
      await fetch(claimed1.output_upload_url, {
        method: "PUT",
        headers: { "Content-Type": "video/mp4" },
        body: Buffer.from("rendered-mp4-1"),
      });
      const complete1 = await fetch(`${baseUrl}/internal/offline-worker/jobs/${job1.id}/complete`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${activeRt.workerSecret}`,
        },
        body: JSON.stringify({
          worker_id: "colab-m-s-t4-1",
          output_byte_size: 14,
          orientation: "portrait",
          duration_s: 4.0,
        }),
      });
      assert.equal(complete1.status, 200);

      // 3) Enqueue Job 2 immediately while T4 is warm -> reuses existing runtime (assignCount stays 1!)
      const create2 = await fetch(`${baseUrl}/offline-jobs`, {
        method: "POST",
        headers: { "Content-Type": "application/json", "x-test-user": "u1" },
        body: JSON.stringify({
          mode: "video_only",
          prompt: "second edit",
          sourceFilename: "clip2.mp4",
          sourceMimeType: "video/mp4",
        }),
      });
      const { job: job2, uploadUrl: uploadUrl2 } = (await create2.json()) as {
        job: { id: string };
        uploadUrl: string;
      };
      await fetch(uploadUrl2, {
        method: "PUT",
        headers: { "Content-Type": "video/mp4" },
        body: Buffer.from("fake-mp4-2"),
      });
      await fetch(`${baseUrl}/offline-jobs/${job2.id}/enqueue`, {
        method: "POST",
        headers: { "x-test-user": "u1" },
      });
      await Effect.runPromise(manager.reconcileOnce);
      assert.equal(assignCount, 1);

      // Claim + complete Job 2
      const claim2 = await fetch(`${baseUrl}/internal/offline-worker/claim`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${activeRt.workerSecret}`,
        },
        body: JSON.stringify({ worker_id: "colab-m-s-t4-1" }),
      });
      assert.equal(claim2.status, 200);
      const claimed2 = (await claim2.json()) as { output_upload_url: string };
      await fetch(claimed2.output_upload_url, {
        method: "PUT",
        headers: { "Content-Type": "video/mp4" },
        body: Buffer.from("rendered-mp4-2"),
      });
      await fetch(`${baseUrl}/internal/offline-worker/jobs/${job2.id}/complete`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${activeRt.workerSecret}`,
        },
        body: JSON.stringify({ worker_id: "colab-m-s-t4-1", output_byte_size: 14 }),
      });

      // 4) Queue is now empty; empty poll returns 204 and does NOT reset idle timer
      const emptyPoll = await fetch(`${baseUrl}/internal/offline-worker/claim`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${activeRt.workerSecret}`,
        },
        body: JSON.stringify({ worker_id: "colab-m-s-t4-1" }),
      });
      assert.equal(emptyPoll.status, 204);

      // Wait > idleTimeoutS (1s) and reconcile -> automatically unassigns T4!
      await new Promise((resolve) => setTimeout(resolve, 1150));
      await Effect.runPromise(manager.reconcileOnce);
      assert.equal(unassignCount, 1);
      assert.equal(await Effect.runPromise(runtimesRepo.getActive()), null);

      // Stopped runtime's secret now receives 410 Gone so worker exits cleanly
      const gonePoll = await fetch(`${baseUrl}/internal/offline-worker/claim`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${activeRt.workerSecret}`,
        },
        body: JSON.stringify({ worker_id: "colab-m-s-t4-1" }),
      });
      assert.equal(gonePoll.status, 410);

      // 5) Enqueue Job 3 -> spins up a fresh T4, then simulate external Colab preemption -> auto-recovers!
      const create3 = await fetch(`${baseUrl}/offline-jobs`, {
        method: "POST",
        headers: { "Content-Type": "application/json", "x-test-user": "u1" },
        body: JSON.stringify({
          mode: "video_only",
          prompt: "third edit",
          sourceFilename: "clip3.mp4",
          sourceMimeType: "video/mp4",
        }),
      });
      const { job: job3, uploadUrl: uploadUrl3 } = (await create3.json()) as {
        job: { id: string };
        uploadUrl: string;
      };
      await fetch(uploadUrl3, {
        method: "PUT",
        headers: { "Content-Type": "video/mp4" },
        body: Buffer.from("fake-mp4-3"),
      });
      await fetch(`${baseUrl}/offline-jobs/${job3.id}/enqueue`, {
        method: "POST",
        headers: { "x-test-user": "u1" },
      });
      await Effect.runPromise(manager.reconcileOnce);
      assert.equal(assignCount, 2);

      // Simulate Google reclaiming m-s-t4-2 externally
      remoteRuntimes.delete("m-s-t4-2");
      await Effect.runPromise(manager.reconcileOnce);
      assert.equal(assignCount, 3); // Replacement T4 automatically spun up!

      // 6) Simulate fatal bootstrap error callback -> immediately unassigns m-s-t4-3 and records lastError
      const rt3 = await Effect.runPromise(runtimesRepo.getActive());
      assert.ok(rt3);
      assert.equal(rt3.endpoint, "m-s-t4-3");
      const errRes = await fetch(`${baseUrl}/internal/offline-worker/runtime-error`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${rt3.workerSecret}`,
        },
        body: JSON.stringify({
          worker_id: "colab-m-s-t4-3",
          error_message: "git clone failed: authentication required",
        }),
      });
      assert.equal(errRes.status, 200);
      assert.equal(unassignCount, 2);
      assert.equal(await Effect.runPromise(runtimesRepo.getActive()), null);

      const finalSummary = await Effect.runPromise(manager.getWorkerSummary());
      assert.equal(finalSummary.status, "idle");
      assert.equal(finalSummary.lastError, "git clone failed: authentication required");
    } finally {
      await Effect.runPromise(Scope.close(scope, Exit.void));
      if (prevSecret === undefined) delete process.env["OFFLINE_WORKER_SECRET"];
      else process.env["OFFLINE_WORKER_SECRET"] = prevSecret;
    }
  });
});
