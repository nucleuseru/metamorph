import assert from "node:assert/strict";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, test } from "node:test";

import { Effect, Layer } from "effect";
import { HttpClient, HttpClientResponse } from "effect/http";

import { defaultOrchestratorConfig } from "../../src/orchestrator/config.ts";
import { makeProviderRegistry } from "../../src/orchestrator/provider.ts";
import {
  buildColabBootstrapPython,
  type ColabLogEntry,
  makeColabProvider,
  resolveColabCredentials,
} from "../../src/orchestrator/providers/colab.ts";
import { makeVastAiProvider } from "../../src/orchestrator/providers/vastai.ts";
import { resolveHardwareProfile } from "../../src/orchestrator/sizing.ts";

const makeEffectMockHttpClient = (
  handler: (req: {
    readonly method: string;
    readonly url: string;
    readonly bodyText: string;
    readonly headers: Record<string, string>;
  }) => Promise<Response> | Response,
) =>
  Layer.succeed(
    HttpClient.HttpClient,
    HttpClient.make((request) =>
      Effect.promise(async () => {
        let bodyText = "";
        if (request.body._tag === "Uint8Array") {
          bodyText = new TextDecoder().decode(request.body.body);
        }
        const headers: Record<string, string> = {};
        for (const [k, v] of Object.entries(request.headers)) {
          if (typeof v === "string") headers[k.toLowerCase()] = v;
        }
        const res = await handler({ method: request.method, url: request.url, bodyText, headers });
        return HttpClientResponse.fromWeb(request, res);
      }),
    ),
  );

function makeFakeJupyterWebSocketFactory(options: {
  readonly tunnelUrl: string;
  readonly capturedCodes: Array<string>;
}) {
  return (_url: string): WebSocket => {
    const target = new EventTarget();
    const fakeWs = {
      readyState: 0,
      addEventListener: target.addEventListener.bind(target),
      removeEventListener: target.removeEventListener.bind(target),
      close: () => {
        fakeWs.readyState = 3;
        target.dispatchEvent(new Event("close"));
      },
      send: (raw: string) => {
        const msg = JSON.parse(raw) as {
          header: { msg_id: string };
          content: { code: string };
        };
        options.capturedCodes.push(msg.content.code);
        queueMicrotask(() => {
          const streamPayload = JSON.stringify({
            parent_header: { msg_id: msg.header.msg_id },
            msg_type: "stream",
            content: {
              name: "stdout",
              text: `Starting...\nMETAMORPH_TUNNEL_URL=${options.tunnelUrl}\n`,
            },
          });
          target.dispatchEvent(new MessageEvent("message", { data: streamPayload }));
        });
      },
    };
    queueMicrotask(() => {
      fakeWs.readyState = 1;
      target.dispatchEvent(new Event("open"));
    });
    return fakeWs as unknown as WebSocket;
  };
}

function parseBootstrapConfig(code: string): {
  readonly mode: string;
  readonly port: number;
  readonly repoUrl: string;
  readonly joyomniWheelUrl: string;
  readonly joyomniWheelUploadUrl: string;
  readonly voiceModelsUrl: string;
  readonly voiceModelsUploadUrl: string;
  readonly venvCacheUrl: string;
  readonly venvCacheUploadUrl: string;
  readonly env: Readonly<Record<string, string>>;
} {
  const match = /CFG = json\.loads\(("(?:[^"\\]|\\.)*")\)/.exec(code);
  assert.ok(match && match[1], "Expected serialized CFG payload in bootstrap code");
  return JSON.parse(JSON.parse(match[1]) as string) as ReturnType<typeof parseBootstrapConfig>;
}

function emitKernelStream(
  state: { readonly target: EventTarget; readonly msgId: string },
  name: "stdout" | "stderr",
  text: string,
) {
  state.target.dispatchEvent(
    new MessageEvent("message", {
      data: JSON.stringify({
        parent_header: { msg_id: state.msgId },
        msg_type: "stream",
        content: { name, text },
      }),
    }),
  );
}

describe("ColabProvider", () => {
  test("resolveColabCredentials reads explicit OAuth env vars and falls back to ADC JSON", () => {
    const explicit = resolveColabCredentials({
      oauthClientId: "cid",
      oauthClientSecret: "csec",
      oauthRefreshToken: "rtok",
    });
    assert.deepEqual(explicit, {
      clientId: "cid",
      clientSecret: "csec",
      refreshToken: "rtok",
    });

    const dir = mkdtempSync(join(tmpdir(), "colab-adc-"));
    try {
      const adcPath = join(dir, "adc.json");
      writeFileSync(
        adcPath,
        JSON.stringify({
          client_id: "adc-id",
          client_secret: "adc-secret",
          refresh_token: "adc-refresh",
        }),
      );
      const fromAdc = resolveColabCredentials({ credentialsPath: adcPath });
      assert.deepEqual(fromAdc, {
        clientId: "adc-id",
        clientSecret: "adc-secret",
        refreshToken: "adc-refresh",
      });
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  test("voice provision allocates T4, polls LRO, caches OAuth token, and resolves Quick Tunnel URL", async () => {
    let tokenCalls = 0;
    let operationPolls = 0;
    let runtimeCreateUrl = "";
    let runtimeCreateBody: Record<string, unknown> | null = null;
    const capturedCodes: Array<string> = [];

    const clientLayer = makeEffectMockHttpClient(({ method, url, bodyText }) => {
      if (method === "POST" && url === "https://oauth2.googleapis.com/token") {
        tokenCalls += 1;
        return new Response(JSON.stringify({ access_token: "ya29.test", expires_in: 3600 }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      if (method === "POST" && url.includes("/v1beta/runtimes?")) {
        runtimeCreateUrl = url;
        runtimeCreateBody = JSON.parse(bodyText) as Record<string, unknown>;
        return new Response(JSON.stringify({ name: "operations/op-1", done: false }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      if (method === "GET" && url.endsWith("/v1/operations/op-1")) {
        operationPolls += 1;
        return new Response(
          JSON.stringify({
            name: "operations/op-1",
            done: true,
            response: {
              name: "runtimes/metamorph-voice-1",
              connectionInfo: {
                url: "https://colab-proxy.example.com",
                token: "proxy-secret",
              },
            },
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }
      if (method === "POST" && url === "https://colab-proxy.example.com/api/kernels") {
        return new Response(JSON.stringify({ id: "kernel-1" }), {
          status: 201,
          headers: { "content-type": "application/json" },
        });
      }
      if (method === "GET" && url.endsWith("/v1beta/runtimes/metamorph-voice-1")) {
        return new Response(JSON.stringify({ name: "runtimes/metamorph-voice-1" }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      return new Response("not found", { status: 404 });
    });

    await Effect.runPromise(
      Effect.gen(function* () {
        const colab = yield* makeColabProvider({
          oauthClientId: "cid",
          oauthClientSecret: "csec",
          oauthRefreshToken: "rtok",
          repoUrl: "https://github.com/acme/metamorph.git",
          operationPollIntervalMs: 10,
          createWebSocket: makeFakeJupyterWebSocketFactory({
            tunnelUrl: "https://voice-test.trycloudflare.com",
            capturedCodes,
          }),
        });

        const hw = resolveHardwareProfile({
          modalities: ["voice"],
          quality: "standard",
          config: defaultOrchestratorConfig,
        });

        const provisioned = yield* colab.provision({
          instanceId: "Voice_1!",
          userId: "user-1",
          modalities: ["voice"],
          quality: "standard",
          hardware: hw,
          env: { ENGINE_INSTANCE_ID: "Voice_1!", ENGINE_ENABLE_VOICE: "true" },
        });

        assert.equal(provisioned.provider, "colab");
        assert.equal(provisioned.providerInstanceId, "runtimes/metamorph-voice-1");
        assert.equal(provisioned.gpuType, "Colab T4");
        assert.equal(provisioned.tlsSupported, true);
        assert.equal(provisioned.httpUrl, null);
        assert.equal(new URL(runtimeCreateUrl).searchParams.get("runtimeId"), "metamorph-voice-1");
        assert.deepEqual(runtimeCreateBody, {
          runtimeSpec: { variant: "VARIANT_GPU", accelerator: "T4", shape: "SHAPE_STANDARD" },
        });
        assert.equal(operationPolls, 1);
        assert.equal(tokenCalls, 1);

        // Wait briefly for the background Jupyter bootstrap fiber to finish
        for (let i = 0; i < 20; i++) {
          const status = yield* colab.getStatus(provisioned.providerInstanceId);
          if (status.status === "running") {
            assert.equal(status.httpUrl, "https://voice-test.trycloudflare.com");
            assert.equal(status.wsUrl, "wss://voice-test.trycloudflare.com/ws/session");
            assert.equal(status.tlsSupported, true);
            break;
          }
          yield* Effect.sleep(10);
        }

        const finalStatus = yield* colab.getStatus(provisioned.providerInstanceId);
        assert.equal(finalStatus.status, "running");
        assert.equal(tokenCalls, 1);
        assert.equal(capturedCodes.length, 1);
        const cfg = parseBootstrapConfig(capturedCodes[0]!);
        assert.equal(cfg.mode, "voice");
        assert.equal(cfg.env["ENGINE_ENABLE_VOICE"], "true");
      }).pipe(Effect.provide(clientLayer)),
    );
  });

  test("video provision allocates G4 and passes cache URLs and env into bootstrap", async () => {
    let runtimeCreateBody: Record<string, unknown> | null = null;
    const capturedCodes: Array<string> = [];

    const clientLayer = makeEffectMockHttpClient(({ method, url, bodyText }) => {
      if (method === "POST" && url === "https://oauth2.googleapis.com/token") {
        return new Response(JSON.stringify({ access_token: "ya29.test", expires_in: 3600 }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      if (method === "POST" && url.includes("/v1beta/runtimes?")) {
        runtimeCreateBody = JSON.parse(bodyText) as Record<string, unknown>;
        return new Response(
          JSON.stringify({
            name: "operations/op-g4",
            done: true,
            response: {
              name: "runtimes/metamorph-video-1",
              connectionInfo: {
                url: "https://g4-proxy.example.com",
                token: "g4-token",
              },
            },
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }
      if (method === "POST" && url === "https://g4-proxy.example.com/api/kernels") {
        return new Response(JSON.stringify({ id: "kernel-g4" }), {
          status: 201,
          headers: { "content-type": "application/json" },
        });
      }
      if (method === "GET" && url.endsWith("/v1beta/runtimes/metamorph-video-1")) {
        return new Response(JSON.stringify({ name: "runtimes/metamorph-video-1" }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      return new Response("not found", { status: 404 });
    });

    await Effect.runPromise(
      Effect.gen(function* () {
        const colab = yield* makeColabProvider({
          oauthClientId: "cid",
          oauthClientSecret: "csec",
          oauthRefreshToken: "rtok",
          repoUrl: "https://github.com/acme/metamorph.git",
          resolveCacheUrl: (key) => {
            if (key === "engine-cache/voice-models/v1.tar.gz") {
              return Effect.succeed({ downloadUrl: "https://s3.example.com/voice-models.tar.gz" });
            }
            if (key === "engine-cache/venv/full-py312-cu128-v1.tar.zst") {
              return Effect.succeed({ downloadUrl: "https://s3.example.com/full-venv.tar.zst" });
            }
            if (key === "engine-cache/wheels/joyomni_ops-sm120a-py312-cu128.whl") {
              return Effect.succeed({ uploadUrl: "https://s3.example.com/wheel-put" });
            }
            return Effect.succeed({ uploadUrl: "https://s3.example.com/g4-compile-put" });
          },
          createWebSocket: makeFakeJupyterWebSocketFactory({
            tunnelUrl: "https://g4-test.trycloudflare.com",
            capturedCodes,
          }),
        });

        const hw = resolveHardwareProfile({
          modalities: ["voice", "video"],
          quality: "standard",
          config: defaultOrchestratorConfig,
        });

        const provisioned = yield* colab.provision({
          instanceId: "video-1",
          userId: "user-1",
          modalities: ["voice", "video"],
          quality: "standard",
          hardware: hw,
          env: {
            ENGINE_INSTANCE_ID: "video-1",
          },
        });

        assert.equal(provisioned.gpuType, "Colab G4 (RTX PRO 6000)");
        assert.deepEqual(runtimeCreateBody, {
          runtimeSpec: { variant: "VARIANT_GPU", accelerator: "G4", shape: "SHAPE_STANDARD" },
        });

        for (let i = 0; i < 20; i++) {
          const status = yield* colab.getStatus(provisioned.providerInstanceId);
          if (status.status === "running") break;
          yield* Effect.sleep(10);
        }

        assert.equal(capturedCodes.length, 1);
        const cfg = parseBootstrapConfig(capturedCodes[0]!);
        assert.equal(cfg.mode, "full");
        assert.equal(cfg.voiceModelsUrl, "https://s3.example.com/voice-models.tar.gz");
        assert.equal(cfg.venvCacheUrl, "https://s3.example.com/full-venv.tar.zst");
        assert.equal(cfg.joyomniWheelUploadUrl, "https://s3.example.com/wheel-put");
        assert.equal(
          cfg.env["ENGINE_VIDEO_COMPILE_CACHE_UPLOAD_URL"],
          "https://s3.example.com/g4-compile-put",
        );
      }).pipe(Effect.provide(clientLayer)),
    );
  });

  test("maps 412/429 quota errors to NoCapacityError and fails over to Vast.ai", async () => {
    const clientLayer = makeEffectMockHttpClient(({ method, url }) => {
      if (method === "POST" && url === "https://oauth2.googleapis.com/token") {
        return new Response(JSON.stringify({ access_token: "ya29.test", expires_in: 3600 }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      if (method === "POST" && url.includes("/v1beta/runtimes?")) {
        return new Response(JSON.stringify({ error: { code: 8, message: "RESOURCE_EXHAUSTED" } }), {
          status: 429,
          headers: { "content-type": "application/json" },
        });
      }
      if (method === "POST" && url.endsWith("/bundles/")) {
        return new Response(
          JSON.stringify({
            offers: [{ id: 901, gpu_name: "RTX 5090", gpu_ram: 32000, dph_total: 0.7 }],
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }
      if (method === "PUT" && url.endsWith("/asks/901/")) {
        return new Response(JSON.stringify({ success: true, new_contract: 55501 }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      return new Response("not found", { status: 404 });
    });

    await Effect.runPromise(
      Effect.gen(function* () {
        const colab = yield* makeColabProvider({
          oauthClientId: "cid",
          oauthClientSecret: "csec",
          oauthRefreshToken: "rtok",
          repoUrl: "https://github.com/acme/metamorph.git",
        });
        const vastai = yield* makeVastAiProvider({ apiKey: "vast_test" });
        const registry = makeProviderRegistry([colab, vastai]);
        const hw = resolveHardwareProfile({
          modalities: ["video"],
          quality: "standard",
          config: defaultOrchestratorConfig,
        });

        const provisioned = yield* registry.provisionWithFailover({
          instanceId: "failover-1",
          userId: "user-1",
          modalities: ["video"],
          quality: "standard",
          hardware: hw,
          env: {},
        });

        assert.equal(provisioned.provider, "vastai");
        assert.equal(provisioned.providerInstanceId, "55501");
      }).pipe(Effect.provide(clientLayer)),
    );
  });

  test("listManaged filters strictly to runtimes/metamorph-* and terminate ignores 404", async () => {
    const deletedUrls: Array<string> = [];
    const clientLayer = makeEffectMockHttpClient(({ method, url }) => {
      if (method === "POST" && url === "https://oauth2.googleapis.com/token") {
        return new Response(JSON.stringify({ access_token: "ya29.test", expires_in: 3600 }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      if (method === "GET" && url.endsWith("/v1beta/runtimes")) {
        return new Response(
          JSON.stringify({
            runtimes: [
              { name: "runtimes/user-personal-notebook" },
              { name: "runtimes/metamorph-sess-abc" },
            ],
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }
      if (method === "DELETE" && url.includes("/v1beta/runtimes/")) {
        deletedUrls.push(url);
        return new Response("not found", { status: 404 });
      }
      return new Response("not found", { status: 404 });
    });

    await Effect.runPromise(
      Effect.gen(function* () {
        const colab = yield* makeColabProvider({
          oauthClientId: "cid",
          oauthClientSecret: "csec",
          oauthRefreshToken: "rtok",
          repoUrl: "https://github.com/acme/metamorph.git",
        });

        const managed = yield* colab.listManaged;
        assert.equal(managed.length, 1);
        assert.equal(managed[0]?.providerInstanceId, "runtimes/metamorph-sess-abc");
        assert.equal(managed[0]?.instanceId, "sess-abc");

        yield* colab.terminate("runtimes/metamorph-sess-abc");
        assert.equal(deletedUrls.length, 1);
        assert.match(deletedUrls[0]!, /\/v1beta\/runtimes\/metamorph-sess-abc$/);
      }).pipe(Effect.provide(clientLayer)),
    );
  });

  test("streams chunked bootstrap and engine logs to onLog, handles post-tunnel close, and closes on terminate", async () => {
    const script = buildColabBootstrapPython({
      mode: "voice",
      repoUrl: "https://github.com/acme/metamorph.git",
      venvCacheUrl: "https://s3.example.com/voice-venv.tar.zst",
      venvCacheUploadUrl: "https://s3.example.com/voice-venv-put",
      env: { ENGINE_INSTANCE_ID: "log-1" },
    });
    assert.match(script, /--venv-cache-url/);
    assert.match(script, /--venv-cache-upload-url/);
    const parsed = parseBootstrapConfig(script);
    assert.equal(parsed.venvCacheUrl, "https://s3.example.com/voice-venv.tar.zst");
    assert.equal(parsed.venvCacheUploadUrl, "https://s3.example.com/voice-venv-put");
    assert.match(script, /PYTHONUNBUFFERED/);
    assert.match(script, /def run_logged\(/);
    assert.match(script, /def tail_engine_log\(/);
    assert.ok(
      script.indexOf("tunnel_url = start_tunnel(cf_bin)") <
        script.indexOf("repo_dir = clone_repo()"),
      "Expected cloudflared tunnel to start before repo clone",
    );
    assert.match(script, /vendor\/seed-vc/);
    assert.ok(!script.includes("JoyAI-Video-Edit"), "Voice mode should skip JoyAI submodule");

    const logs: Array<ColabLogEntry> = [];
    const targets: Array<{
      target: EventTarget;
      msgId: string;
      closed: boolean;
      readyState: number;
    }> = [];

    const makeControllableWsFactory = () => {
      return (_url: string): WebSocket => {
        const target = new EventTarget();
        const state = { target, msgId: "", closed: false, readyState: 0 };
        targets.push(state);
        const fakeWs = {
          get readyState() {
            return state.readyState;
          },
          addEventListener: target.addEventListener.bind(target),
          removeEventListener: target.removeEventListener.bind(target),
          close: () => {
            if (state.closed) return;
            state.closed = true;
            state.readyState = 3;
            target.dispatchEvent(new Event("close"));
          },
          send: (raw: string) => {
            const msg = JSON.parse(raw) as { header: { msg_id: string } };
            state.msgId = msg.header.msg_id;
          },
        };
        queueMicrotask(() => {
          state.readyState = 1;
          target.dispatchEvent(new Event("open"));
        });
        return fakeWs as unknown as WebSocket;
      };
    };

    const clientLayer = makeEffectMockHttpClient(({ method, url }) => {
      if (method === "POST" && url === "https://oauth2.googleapis.com/token") {
        return new Response(JSON.stringify({ access_token: "ya29.test", expires_in: 3600 }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      if (method === "POST" && url.includes("/v1beta/runtimes?")) {
        return new Response(
          JSON.stringify({
            name: "operations/op-log",
            done: true,
            response: {
              name: "runtimes/metamorph-log-1",
              connectionInfo: { url: "https://log-proxy.example.com", token: "tok" },
            },
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }
      if (method === "POST" && url === "https://log-proxy.example.com/api/kernels") {
        return new Response(JSON.stringify({ id: "kernel-log" }), {
          status: 201,
          headers: { "content-type": "application/json" },
        });
      }
      if (method === "GET" && url.includes("/v1beta/runtimes/metamorph-log-")) {
        return new Response(JSON.stringify({ name: "runtimes/metamorph-log-1" }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      if (method === "DELETE" && url.includes("/v1beta/runtimes/")) {
        return new Response("", { status: 200 });
      }
      return new Response("not found", { status: 404 });
    });

    await Effect.runPromise(
      Effect.gen(function* () {
        const colab = yield* makeColabProvider({
          oauthClientId: "cid",
          oauthClientSecret: "csec",
          oauthRefreshToken: "rtok",
          repoUrl: "https://github.com/acme/metamorph.git",
          onLog: (entry) => logs.push(entry),
          createWebSocket: makeControllableWsFactory(),
        });

        const hw = resolveHardwareProfile({
          modalities: ["voice"],
          quality: "standard",
          config: defaultOrchestratorConfig,
        });

        // Case A: chunked stdout/stderr, post-tunnel [engine] logs, and clean WS close
        const p1 = yield* colab.provision({
          instanceId: "log-1",
          userId: "user-1",
          modalities: ["voice"],
          quality: "standard",
          hardware: hw,
          env: {},
        });

        for (let i = 0; i < 20 && (!targets[0] || !targets[0].msgId); i++) {
          yield* Effect.sleep(5);
        }
        const ws1 = targets[0]!;
        assert.ok(ws1.msgId);

        emitKernelStream(ws1, "stdout", "[+0.1s] Starting ");
        emitKernelStream(ws1, "stdout", "git clone...\r\n");
        emitKernelStream(ws1, "stderr", "warning: shallow ");
        emitKernelStream(ws1, "stderr", "clone\n");
        emitKernelStream(
          ws1,
          "stdout",
          "METAMORPH_TUNNEL_URL=https://logs-test.trycloudflare.com\n",
        );

        const stRunning = yield* colab.getStatus(p1.providerInstanceId);
        assert.equal(stRunning.status, "running");
        assert.equal(ws1.closed, false);

        // WebSocket stays open and continues forwarding [engine] logs
        emitKernelStream(ws1, "stdout", "[engine] Loading Seed-VC weights...\n");
        emitKernelStream(ws1, "stdout", "[engine] Voice block latency: avg=180ms\n");

        // Closing WS after tunnel URL must not mark runtime failed
        ws1.readyState = 3;
        ws1.target.dispatchEvent(new Event("close"));
        yield* Effect.sleep(10);
        const stStillRunning = yield* colab.getStatus(p1.providerInstanceId);
        assert.equal(stStillRunning.status, "running");

        assert.deepEqual(
          logs.map((l) => [l.stream, l.line]),
          [
            ["stdout", "[+0.1s] Starting git clone..."],
            ["stderr", "warning: shallow clone"],
            ["stdout", "METAMORPH_TUNNEL_URL=https://logs-test.trycloudflare.com"],
            ["stdout", "[engine] Loading Seed-VC weights..."],
            ["stdout", "[engine] Voice block latency: avg=180ms"],
          ],
        );

        // Case B: terminate() closes an open log-tailing WebSocket cleanly
        const p2 = yield* colab.provision({
          instanceId: "log-2",
          userId: "user-1",
          modalities: ["voice"],
          quality: "standard",
          hardware: hw,
          env: {},
        });

        for (let i = 0; i < 20 && (!targets[1] || !targets[1].msgId); i++) {
          yield* Effect.sleep(5);
        }
        const ws2 = targets[1]!;
        emitKernelStream(
          ws2,
          "stdout",
          "METAMORPH_TUNNEL_URL=https://logs-test-2.trycloudflare.com\n",
        );
        assert.equal(ws2.closed, false);

        yield* colab.terminate(p2.providerInstanceId);
        yield* Effect.sleep(10);
        assert.equal(ws2.closed, true);
      }).pipe(Effect.provide(clientLayer)),
    );
  });
});
