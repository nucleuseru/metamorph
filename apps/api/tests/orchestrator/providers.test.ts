import assert from "node:assert/strict";
import { describe, test } from "node:test";

import { Effect, Layer } from "effect";
import { HttpClient, HttpClientResponse } from "effect/http";

import { defaultOrchestratorConfig } from "../../src/orchestrator/config.ts";
import { makeProviderRegistry } from "../../src/orchestrator/provider.ts";
import {
  extractVastCountryCode,
  makeVastAiProvider,
  scoreVastOffer,
} from "../../src/orchestrator/providers/vastai.ts";
import { resolveHardwareProfile } from "../../src/orchestrator/sizing.ts";
import { MachineTelemetryStore } from "../../src/orchestrator/telemetry.ts";

const makeEffectMockHttpClient = (
  handler: (req: {
    readonly method: string;
    readonly url: string;
    readonly bodyText: string;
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
        const res = await handler({ method: request.method, url: request.url, bodyText });
        return HttpClientResponse.fromWeb(request, res);
      }),
    ),
  );

function getGteThreshold(
  body: Record<string, unknown> | undefined,
  field: string,
): number | undefined {
  return (body?.[field] as { readonly gte?: number } | undefined)?.gte;
}

describe("GPU providers & failover", () => {
  test("Vast.ai provider searches qualified GPU bundles, rents ask, injects cache URL, and resolves HostPort", async () => {
    const searchBodies: Array<Record<string, unknown>> = [];
    let putAskEnv: Record<string, string> | undefined;
    const clientLayer = makeEffectMockHttpClient(({ method, url, bodyText }) => {
      if (method === "POST" && url.endsWith("/bundles/")) {
        if (bodyText) {
          searchBodies.push(JSON.parse(bodyText) as Record<string, unknown>);
        }
        return new Response(
          JSON.stringify({
            offers: [{ id: 901, gpu_name: "RTX PRO 6000 WS", gpu_ram: 97887, dph_total: 1.85 }],
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }
      if (method === "PUT" && url.endsWith("/asks/901/")) {
        const body = JSON.parse(bodyText) as { env?: Record<string, string> };
        putAskEnv = body.env;
        return new Response(JSON.stringify({ success: true, new_contract: 77711 }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      if (method === "GET" && url.endsWith("/instances/77711/")) {
        return new Response(
          JSON.stringify({
            instances: {
              id: 77711,
              label: "metamorph-inst-2",
              actual_status: "running",
              public_ipaddr: "203.0.113.10",
              ports: {
                "8000/tcp": [{ HostIp: "0.0.0.0", HostPort: "45123" }],
              },
            },
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }
      return new Response("not found", { status: 404 });
    });

    await Effect.runPromise(
      Effect.gen(function* () {
        const vastai = yield* makeVastAiProvider({
          apiKey: "vast_test",
          resolveCacheUrl: (key) => {
            assert.equal(key, "engine-cache/compile/rtx-pro-6000-ws-1248x720.tar.zst");
            return Effect.succeed({
              downloadUrl:
                "https://s3.example.com/engine-cache/compile/rtx-pro-6000-ws-1248x720.tar.zst",
            });
          },
        });
        const registry = makeProviderRegistry([vastai]);
        const hw = resolveHardwareProfile({
          modalities: ["video"],
          quality: "standard",
          config: defaultOrchestratorConfig,
        });

        const provisioned = yield* registry.provisionWithFailover({
          instanceId: "inst-2",
          userId: "user-2",
          modalities: ["video"],
          quality: "standard",
          hardware: hw,
          env: {},
        });

        assert.deepEqual(searchBodies[0]?.["gpu_name"], {
          in: ["RTX PRO 6000 WS", "RTX PRO 6000 S", "RTX PRO 6000 Max-Q", "RTX PRO 6000"],
        });
        assert.ok(searchBodies[0]?.["compute_cap"]);
        assert.ok(searchBodies[0]?.["inet_down"]);
        assert.ok(searchBodies[0]?.["cpu_ram"]);
        assert.equal(provisioned.provider, "vastai");
        assert.equal(provisioned.providerInstanceId, "77711");
        assert.equal(provisioned.hourlyRateUsd, 1.85);
        assert.equal(provisioned.tlsSupported, false);
        assert.equal(provisioned.httpUrl, null);
        assert.equal(
          putAskEnv?.["ENGINE_VIDEO_COMPILE_CACHE_URL"],
          "https://s3.example.com/engine-cache/compile/rtx-pro-6000-ws-1248x720.tar.zst",
        );

        const status = yield* vastai.getStatus("77711");
        assert.equal(status.status, "running");
        assert.equal(status.httpUrl, "http://203.0.113.10:45123");
        assert.equal(status.tlsSupported, false);
      }).pipe(Effect.provide(clientLayer)),
    );
  });

  test("Vast.ai voice uses voice thresholds and relaxes bandwidth/CPU RAM filters once when strict search is empty", async () => {
    const searchBodies: Array<Record<string, unknown>> = [];
    let bundleCalls = 0;
    const clientLayer = makeEffectMockHttpClient(({ method, url, bodyText }) => {
      if (method === "POST" && url.endsWith("/bundles/")) {
        bundleCalls += 1;
        if (bodyText) {
          searchBodies.push(JSON.parse(bodyText) as Record<string, unknown>);
        }
        if (bundleCalls === 1) {
          return new Response(JSON.stringify({ offers: [] }), {
            status: 200,
            headers: { "content-type": "application/json" },
          });
        }
        return new Response(
          JSON.stringify({
            offers: [{ id: 902, gpu_name: "RTX 4090", gpu_ram: 24000, dph_total: 0.42 }],
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }
      if (method === "PUT" && url.endsWith("/asks/902/")) {
        return new Response(JSON.stringify({ success: true, new_contract: 88822 }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      return new Response("not found", { status: 404 });
    });

    await Effect.runPromise(
      Effect.gen(function* () {
        const vastai = yield* makeVastAiProvider({
          apiKey: "vast_test",
          resolveCacheUrl: (key) => {
            assert.equal(key, "engine-cache/compile/rtx-pro-6000-ws-1248x720.tar.zst");
            return Effect.succeed({
              downloadUrl:
                "https://s3.example.com/engine-cache/compile/rtx-pro-6000-ws-1248x720.tar.zst",
            });
          },
        });
        const registry = makeProviderRegistry([vastai]);
        const voiceHw = resolveHardwareProfile({
          modalities: ["voice"],
          quality: "standard",
          config: defaultOrchestratorConfig,
        });

        const provisioned = yield* registry.provisionWithFailover({
          instanceId: "inst-voice",
          userId: "user-voice",
          modalities: ["voice"],
          quality: "standard",
          hardware: voiceHw,
          env: {},
        });

        assert.equal(bundleCalls, 2);
        assert.equal(searchBodies[0]?.["limit"], 256);
        assert.equal(searchBodies[0]?.["gpu_name"], undefined);
        assert.equal("geolocation" in (searchBodies[0] ?? {}), false);
        assert.equal("geolocation" in (searchBodies[1] ?? {}), false);
        assert.deepEqual(searchBodies[0]?.["gpu_ram"], { gte: 4000, lte: 24000 });
        assert.deepEqual(searchBodies[1]?.["gpu_ram"], { gte: 4000, lte: 24000 });
        assert.ok(
          (getGteThreshold(searchBodies[1], "inet_down") ?? Infinity) <
            (getGteThreshold(searchBodies[0], "inet_down") ?? 0),
        );
        assert.ok(
          (getGteThreshold(searchBodies[1], "inet_up") ?? Infinity) <
            (getGteThreshold(searchBodies[0], "inet_up") ?? 0),
        );
        assert.ok(
          (getGteThreshold(searchBodies[1], "disk_bw") ?? Infinity) <
            (getGteThreshold(searchBodies[0], "disk_bw") ?? 0),
        );
        assert.equal(
          getGteThreshold(searchBodies[1], "cpu_ram"),
          getGteThreshold(searchBodies[0], "cpu_ram"),
        );
        assert.equal(
          getGteThreshold(searchBodies[1], "compute_cap"),
          getGteThreshold(searchBodies[0], "compute_cap"),
        );
        assert.equal(provisioned.providerInstanceId, "88822");
      }).pipe(Effect.provide(clientLayer)),
    );
  });

  test("Vast.ai falls through global relaxed tiers preserving cpu_ram before base fallback", async () => {
    const searchBodies: Array<Record<string, unknown>> = [];
    let bundleCalls = 0;
    const clientLayer = makeEffectMockHttpClient(({ method, url, bodyText }) => {
      if (method === "POST" && url.endsWith("/bundles/")) {
        bundleCalls += 1;
        if (bodyText) {
          searchBodies.push(JSON.parse(bodyText) as Record<string, unknown>);
        }
        if (bundleCalls === 1) {
          return new Response(
            JSON.stringify({
              offers: [{ id: 901, gpu_name: "RTX PRO 6000 S", gpu_ram: 97887, dph_total: 1.9 }],
            }),
            { status: 200, headers: { "content-type": "application/json" } },
          );
        }
        if (bundleCalls === 2) {
          return new Response(JSON.stringify({ offers: [] }), {
            status: 200,
            headers: { "content-type": "application/json" },
          });
        }
        return new Response(
          JSON.stringify({
            offers: [{ id: 903, gpu_name: "RTX PRO 6000 S", gpu_ram: 97887, dph_total: 1.95 }],
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }
      if (method === "PUT" && url.endsWith("/asks/901/")) {
        return new Response("already rented", { status: 409 });
      }
      if (method === "PUT" && url.endsWith("/asks/903/")) {
        return new Response(JSON.stringify({ success: true, new_contract: 99933 }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      return new Response("not found", { status: 404 });
    });

    await Effect.runPromise(
      Effect.gen(function* () {
        const vastai = yield* makeVastAiProvider({
          apiKey: "vast_test",
          resolveCacheUrl: (key) => {
            assert.equal(key, "engine-cache/compile/rtx-pro-6000-s-1248x720.tar.zst");
            return Effect.succeed({
              downloadUrl:
                "https://s3.example.com/engine-cache/compile/rtx-pro-6000-s-1248x720.tar.zst",
            });
          },
        });
        const registry = makeProviderRegistry([vastai]);
        const videoHw = resolveHardwareProfile({
          modalities: ["video"],
          quality: "standard",
          config: defaultOrchestratorConfig,
        });

        const provisioned = yield* registry.provisionWithFailover({
          instanceId: "inst-video-409",
          userId: "user-video",
          modalities: ["video"],
          quality: "standard",
          hardware: videoHw,
          env: {},
        });

        // Tiers: 1=strict global, 2=relaxed BW global (preserving cpu_ram), 3=base global
        assert.equal(bundleCalls, 3);
        for (const body of searchBodies) {
          assert.equal("geolocation" in body, false);
        }
        assert.ok(
          (getGteThreshold(searchBodies[1], "inet_down") ?? Infinity) <
            (getGteThreshold(searchBodies[0], "inet_down") ?? 0),
        );
        assert.ok(
          (getGteThreshold(searchBodies[1], "disk_bw") ?? Infinity) <
            (getGteThreshold(searchBodies[0], "disk_bw") ?? 0),
        );
        assert.equal(
          getGteThreshold(searchBodies[1], "cpu_ram"),
          getGteThreshold(searchBodies[0], "cpu_ram"),
        );
        assert.equal("cpu_ram" in (searchBodies[2] ?? {}), false);
        assert.equal(
          getGteThreshold(searchBodies[2], "compute_cap"),
          getGteThreshold(searchBodies[0], "compute_cap"),
        );
        assert.equal(provisioned.providerInstanceId, "99933");
      }).pipe(Effect.provide(clientLayer)),
    );
  });

  test("Vast.ai honors custom minComputeCap override", async () => {
    const searchBodies: Array<Record<string, unknown>> = [];
    const clientLayer = makeEffectMockHttpClient(({ method, url, bodyText }) => {
      if (method === "POST" && url.endsWith("/bundles/")) {
        if (bodyText) {
          searchBodies.push(JSON.parse(bodyText) as Record<string, unknown>);
        }
        return new Response(
          JSON.stringify({
            offers: [{ id: 904, gpu_name: "RTX 2080 Ti", gpu_ram: 11000, dph_total: 0.19 }],
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }
      if (method === "PUT" && url.endsWith("/asks/904/")) {
        return new Response(JSON.stringify({ success: true, new_contract: 66604 }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      return new Response("not found", { status: 404 });
    });

    await Effect.runPromise(
      Effect.gen(function* () {
        const vastai = yield* makeVastAiProvider({
          apiKey: "vast_test",
          minComputeCap: 750,
          minInetDownMbps: 250,
          minInetUpMbps: 150,
        });
        const registry = makeProviderRegistry([vastai]);
        const voiceHw = resolveHardwareProfile({
          modalities: ["voice"],
          quality: "standard",
          config: defaultOrchestratorConfig,
        });

        const provisioned = yield* registry.provisionWithFailover({
          instanceId: "inst-voice-custom-cc",
          userId: "user-voice",
          modalities: ["voice"],
          quality: "standard",
          hardware: voiceHw,
          env: {},
        });

        assert.deepEqual(searchBodies[0]?.["compute_cap"], { gte: 750 });
        assert.deepEqual(searchBodies[0]?.["inet_down"], { gte: 250 });
        assert.deepEqual(searchBodies[0]?.["inet_up"], { gte: 150 });
        assert.equal(provisioned.providerInstanceId, "66604");
      }).pipe(Effect.provide(clientLayer)),
    );
  });

  test("Vast.ai rents fast, reliable video offers ahead of slightly cheaper slow hosts", async () => {
    const rentedIds: Array<string> = [];
    const clientLayer = makeEffectMockHttpClient(({ method, url }) => {
      if (method === "POST" && url.endsWith("/bundles/")) {
        return new Response(
          JSON.stringify({
            offers: [
              {
                id: 1,
                gpu_name: "RTX 5090",
                gpu_ram: 32607,
                dph_total: 0.72,
                inet_down: 500,
                inet_up: 100,
                disk_bw: 400,
                dlperf: 90,
                pcie_bw: 12,
                cpu_ram: 48 * 1024,
                reliability: 0.95,
                duration: 3600,
              },
              {
                id: 2,
                gpu_name: "RTX 5090",
                gpu_ram: 32607,
                dph_total: 0.82,
                inet_down: 2500,
                inet_up: 500,
                disk_bw: 3000,
                dlperf: 145,
                gpu_mem_bw: 1790,
                pcie_bw: 28,
                cpu_ram: 96 * 1024,
                cpu_cores_effective: 16,
                reliability: 0.998,
                duration: 86400,
                static_ip: true,
              },
            ],
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }
      if (method === "PUT" && url.includes("/asks/")) {
        const id = url.split("/asks/")[1]?.replace("/", "") ?? "";
        rentedIds.push(id);
        return new Response(JSON.stringify({ success: true, new_contract: 9002 }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      return new Response("not found", { status: 404 });
    });

    await Effect.runPromise(
      Effect.gen(function* () {
        const vastai = yield* makeVastAiProvider({ apiKey: "vast_test" });
        const hw = resolveHardwareProfile({
          modalities: ["video"],
          quality: "standard",
          config: defaultOrchestratorConfig,
        });
        const provisioned = yield* vastai.provision({
          instanceId: "inst-rank-vid",
          userId: "user-1",
          modalities: ["video"],
          quality: "standard",
          hardware: hw,
          env: {},
        });
        assert.deepEqual(rentedIds, ["2"]);
        assert.equal(provisioned.providerInstanceId, "9002");
      }).pipe(Effect.provide(clientLayer)),
    );
  });

  test("Vast.ai rents cost-efficient reliable voice offers ahead of overpriced GPUs", async () => {
    const rentedIds: Array<string> = [];
    const clientLayer = makeEffectMockHttpClient(({ method, url }) => {
      if (method === "POST" && url.endsWith("/bundles/")) {
        return new Response(
          JSON.stringify({
            offers: [
              {
                id: 11,
                gpu_name: "H100 SXM",
                gpu_ram: 81920,
                dph_total: 2.1,
                inet_down: 5000,
                inet_up: 2000,
                dlperf: 240,
                cpu_cores_effective: 32,
                cpu_ram: 256 * 1024,
                reliability: 0.999,
                duration: 86400,
              },
              {
                id: 10,
                gpu_name: "RTX 3090",
                gpu_ram: 24576,
                dph_total: 0.16,
                inet_down: 600,
                inet_up: 250,
                dlperf: 42,
                cpu_cores_effective: 8,
                cpu_ram: 32 * 1024,
                reliability: 0.995,
                duration: 86400,
              },
            ],
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }
      if (method === "PUT" && url.includes("/asks/")) {
        const id = url.split("/asks/")[1]?.replace("/", "") ?? "";
        rentedIds.push(id);
        return new Response(JSON.stringify({ success: true, new_contract: 9010 }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      return new Response("not found", { status: 404 });
    });

    await Effect.runPromise(
      Effect.gen(function* () {
        const vastai = yield* makeVastAiProvider({ apiKey: "vast_test" });
        const hw = resolveHardwareProfile({
          modalities: ["voice"],
          quality: "standard",
          config: defaultOrchestratorConfig,
        });
        const provisioned = yield* vastai.provision({
          instanceId: "inst-rank-voice",
          userId: "user-1",
          modalities: ["voice"],
          quality: "standard",
          hardware: hw,
          env: {},
        });
        assert.deepEqual(rentedIds, ["10"]);
        assert.equal(provisioned.providerInstanceId, "9010");
      }).pipe(Effect.provide(clientLayer)),
    );
  });

  test("Vast.ai skips offers on the same machine_id after 409 and strictly targets RTX PRO 6000 for 720p video", async () => {
    const searchBodies: Array<Record<string, unknown>> = [];
    const rentedOfferIds: Array<string> = [];
    const clientLayer = makeEffectMockHttpClient(({ method, url, bodyText }) => {
      if (method === "POST" && url.endsWith("/bundles/")) {
        if (bodyText) {
          searchBodies.push(JSON.parse(bodyText) as Record<string, unknown>);
        }
        return new Response(
          JSON.stringify({
            offers: [
              {
                id: 1001,
                machine_id: 55,
                gpu_name: "RTX PRO 6000 WS",
                gpu_ram: 97887,
                dph_total: 1.78,
                inet_down: 2000,
                inet_up: 500,
                disk_bw: 2500,
                reliability: 0.995,
              },
              {
                id: 1002,
                machine_id: 55,
                gpu_name: "RTX PRO 6000 WS",
                gpu_ram: 97887,
                dph_total: 1.79,
                inet_down: 2000,
                inet_up: 500,
                disk_bw: 2500,
                reliability: 0.995,
              },
              {
                id: 1003,
                machine_id: 77,
                gpu_name: "RTX PRO 6000 S",
                gpu_ram: 97887,
                dph_total: 1.85,
                inet_down: 1800,
                inet_up: 450,
                disk_bw: 2000,
                reliability: 0.99,
              },
            ],
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }
      if (method === "PUT" && url.includes("/asks/")) {
        const id = url.split("/asks/")[1]?.replace("/", "") ?? "";
        rentedOfferIds.push(id);
        if (id === "1001") {
          return new Response("machine busy", { status: 409 });
        }
        return new Response(JSON.stringify({ success: true, new_contract: 55503 }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      return new Response("not found", { status: 404 });
    });

    await Effect.runPromise(
      Effect.gen(function* () {
        const vastai = yield* makeVastAiProvider({ apiKey: "vast_test" });
        const registry = makeProviderRegistry([vastai]);
        const highVideoHw = resolveHardwareProfile({
          modalities: ["voice", "video"],
          quality: "high",
          config: defaultOrchestratorConfig,
        });

        const provisioned = yield* registry.provisionWithFailover({
          instanceId: "inst-high-vid",
          userId: "user-1",
          modalities: ["voice", "video"],
          quality: "high",
          hardware: highVideoHw,
          env: {},
        });

        assert.deepEqual(searchBodies[0]?.["gpu_name"], {
          in: ["RTX PRO 6000 WS", "RTX PRO 6000 S", "RTX PRO 6000 Max-Q", "RTX PRO 6000"],
        });
        assert.deepEqual(searchBodies[0]?.["gpu_ram"], { gte: 96000 });
        assert.deepEqual(rentedOfferIds, ["1001", "1003"]);
        assert.equal(provisioned.providerInstanceId, "55503");
      }).pipe(Effect.provide(clientLayer)),
    );
  });

  test("Vast.ai fails with NoCapacityError when no RTX PRO 6000 is available (no fallback to other GPUs)", async () => {
    const searchBodies: Array<Record<string, unknown>> = [];
    const clientLayer = makeEffectMockHttpClient(({ method, url, bodyText }) => {
      if (method === "POST" && url.endsWith("/bundles/")) {
        if (bodyText) {
          searchBodies.push(JSON.parse(bodyText) as Record<string, unknown>);
        }
        return new Response(JSON.stringify({ offers: [] }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      return new Response("not found", { status: 404 });
    });

    await Effect.runPromise(
      Effect.gen(function* () {
        const vastai = yield* makeVastAiProvider({ apiKey: "vast_test" });
        const videoHw = resolveHardwareProfile({
          modalities: ["video"],
          quality: "standard",
          config: defaultOrchestratorConfig,
        });

        const outcome = yield* Effect.result(
          vastai.provision({
            instanceId: "inst-no-pro6000",
            userId: "user-1",
            modalities: ["video"],
            quality: "standard",
            hardware: videoHw,
            env: {},
          }),
        );

        assert.equal(outcome._tag, "Failure");
        assert.equal(outcome.failure._tag, "NoCapacityError");
        assert.match(outcome.failure.message, /RTX PRO 6000/);
        assert.ok(searchBodies.length >= 2);
        for (const body of searchBodies) {
          assert.deepEqual(body["gpu_name"], {
            in: ["RTX PRO 6000 WS", "RTX PRO 6000 S", "RTX PRO 6000 Max-Q", "RTX PRO 6000"],
          });
        }
      }).pipe(Effect.provide(clientLayer)),
    );
  });

  test("Vast.ai favors previously selected machines for the same image, including via targeted machine_id lookup", async () => {
    const searchBodies: Array<Record<string, unknown>> = [];
    const rentedOfferIds: Array<string> = [];
    let provisionRound = 0;

    const clientLayer = makeEffectMockHttpClient(({ method, url, bodyText }) => {
      if (method === "POST" && url.endsWith("/bundles/")) {
        const body = JSON.parse(bodyText) as Record<string, unknown>;
        searchBodies.push(body);

        // Targeted lookup for cached machines
        if (body["machine_id"]) {
          return new Response(
            JSON.stringify({
              offers: [
                {
                  id: 2001,
                  machine_id: 501,
                  gpu_name: "RTX 5090",
                  gpu_ram: 32607,
                  dph_total: 0.88,
                  inet_down: 2000,
                  inet_up: 450,
                  disk_bw: 2500,
                  dlperf: 140,
                  gpu_mem_bw: 1790,
                  pcie_bw: 24,
                  cpu_ram: 96 * 1024,
                  cpu_cores_effective: 16,
                  reliability: 0.995,
                  duration: 86400,
                  static_ip: true,
                },
              ],
            }),
            { status: 200, headers: { "content-type": "application/json" } },
          );
        }

        if (provisionRound === 1) {
          return new Response(
            JSON.stringify({
              offers: [
                {
                  id: 2001,
                  machine_id: 501,
                  gpu_name: "RTX 5090",
                  gpu_ram: 32607,
                  dph_total: 0.82,
                  inet_down: 2000,
                  inet_up: 450,
                  disk_bw: 2500,
                  dlperf: 140,
                  gpu_mem_bw: 1790,
                  pcie_bw: 24,
                  cpu_ram: 96 * 1024,
                  cpu_cores_effective: 16,
                  reliability: 0.995,
                  duration: 86400,
                  static_ip: true,
                },
              ],
            }),
            { status: 200, headers: { "content-type": "application/json" } },
          );
        }

        // Round 2 general search returns a slightly cheaper uncached machine (502),
        // omitting cached machine 501 so the provider must query machine_id in [501].
        return new Response(
          JSON.stringify({
            offers: [
              {
                id: 2002,
                machine_id: 502,
                gpu_name: "RTX 5090",
                gpu_ram: 32607,
                dph_total: 0.78,
                inet_down: 2000,
                inet_up: 450,
                disk_bw: 2500,
                dlperf: 140,
                gpu_mem_bw: 1790,
                pcie_bw: 24,
                cpu_ram: 96 * 1024,
                cpu_cores_effective: 16,
                reliability: 0.995,
                duration: 86400,
                static_ip: true,
              },
            ],
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }

      if (method === "PUT" && url.includes("/asks/")) {
        const id = url.split("/asks/")[1]?.replace("/", "") ?? "";
        rentedOfferIds.push(id);
        return new Response(JSON.stringify({ success: true, new_contract: Number(id) + 10000 }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      return new Response("not found", { status: 404 });
    });

    await Effect.runPromise(
      Effect.gen(function* () {
        const vastai = yield* makeVastAiProvider({ apiKey: "vast_test" });
        const videoHw = resolveHardwareProfile({
          modalities: ["video"],
          quality: "standard",
          config: defaultOrchestratorConfig,
        });

        provisionRound = 1;
        yield* vastai.provision({
          instanceId: "inst-cache-1",
          userId: "user-1",
          modalities: ["video"],
          quality: "standard",
          hardware: videoHw,
          env: {},
        });

        provisionRound = 2;
        yield* vastai.provision({
          instanceId: "inst-cache-2",
          userId: "user-1",
          modalities: ["video"],
          quality: "standard",
          hardware: videoHw,
          env: {},
        });

        assert.deepEqual(rentedOfferIds, ["2001", "2001"]);
        assert.ok(
          searchBodies.some(
            (body) => JSON.stringify(body["machine_id"]) === JSON.stringify({ in: [501] }),
          ),
        );
      }).pipe(Effect.provide(clientLayer)),
    );
  });

  test("scoreVastOffer boosts cached machines without allowing overpriced degraded hosts to beat better ones", () => {
    const videoHw = resolveHardwareProfile({
      modalities: ["video"],
      quality: "standard",
      config: defaultOrchestratorConfig,
    });
    const req = {
      instanceId: "inst-score",
      userId: "user-1",
      modalities: ["video"] as const,
      quality: "standard" as const,
      hardware: videoHw,
      env: {},
    };

    const goodUncached = scoreVastOffer(
      {
        id: 1,
        machine_id: 10,
        gpu_name: "RTX 5090",
        gpu_ram: 32607,
        dph_total: 0.72,
        inet_down: 2500,
        inet_up: 500,
        disk_bw: 3000,
        dlperf: 145,
        gpu_mem_bw: 1790,
        pcie_bw: 28,
        cpu_ram: 96 * 1024,
        cpu_cores_effective: 16,
        reliability: 0.998,
        duration: 86400,
        static_ip: true,
      },
      req,
      { cachedMachineIds: new Set([20]) },
    );

    const overpricedSlowCached = scoreVastOffer(
      {
        id: 2,
        machine_id: 20,
        gpu_name: "RTX 5090",
        gpu_ram: 32607,
        dph_total: 2.8,
        inet_down: 500,
        inet_up: 100,
        disk_bw: 400,
        dlperf: 80,
        pcie_bw: 12,
        cpu_ram: 48 * 1024,
        reliability: 0.95,
        duration: 3600,
      },
      req,
      { cachedMachineIds: new Set([20]) },
    );

    const overpricedIdenticalCached = scoreVastOffer(
      {
        id: 3,
        machine_id: 20,
        gpu_name: "RTX 5090",
        gpu_ram: 32607,
        dph_total: 2.0,
        inet_down: 2500,
        inet_up: 500,
        disk_bw: 3000,
        dlperf: 145,
        gpu_mem_bw: 1790,
        pcie_bw: 28,
        cpu_ram: 96 * 1024,
        cpu_cores_effective: 16,
        reliability: 0.998,
        duration: 86400,
        static_ip: true,
      },
      req,
      { cachedMachineIds: new Set([20]) },
    );

    assert.equal(goodUncached.cached, false);
    assert.equal(overpricedSlowCached.cached, true);
    assert.equal(overpricedIdenticalCached.cached, true);
    assert.ok(goodUncached.total > overpricedSlowCached.total);
    assert.ok(goodUncached.total > overpricedIdenticalCached.total);
  });

  test("scoreVastOffer is globally neutral by default while preferring fast NVMe voice hosts over slow SATA hosts", () => {
    const voiceHw = resolveHardwareProfile({
      modalities: ["voice"],
      quality: "standard",
      config: defaultOrchestratorConfig,
    });
    const req = {
      instanceId: "inst-voice-score",
      userId: "user-1",
      modalities: ["voice"] as const,
      quality: "standard" as const,
      hardware: voiceHw,
      env: {},
    };

    const slowSata = scoreVastOffer(
      {
        id: 1,
        machine_id: 156872,
        gpu_name: "RTX 3070",
        gpu_ram: 8192,
        dph_total: 0.083,
        inet_down: 584,
        inet_up: 620,
        disk_bw: 257,
        cpu_cores_effective: 12,
        cpu_ghz: 2.2,
        reliability: 0.9954,
        duration: 7_600_000,
        geolocation: "Hanoi, VN",
      },
      req,
    );

    const fastNvmeDe = scoreVastOffer(
      {
        id: 2,
        machine_id: 99901,
        gpu_name: "RTX 4060",
        gpu_ram: 8192,
        dph_total: 0.11,
        inet_down: 2000,
        inet_up: 500,
        disk_bw: 2500,
        cpu_cores_effective: 8,
        cpu_ghz: 3.4,
        reliability: 0.996,
        duration: 86400,
        hosting_type: 1,
        geolocation: "Frankfurt, DE",
      },
      req,
    );

    const fastNvmeUs = scoreVastOffer(
      {
        id: 3,
        machine_id: 99902,
        gpu_name: "RTX 4060",
        gpu_ram: 8192,
        dph_total: 0.11,
        inet_down: 2000,
        inet_up: 500,
        disk_bw: 2500,
        cpu_cores_effective: 8,
        cpu_ghz: 3.4,
        reliability: 0.996,
        duration: 86400,
        hosting_type: 1,
        geolocation: "Virginia, US",
      },
      req,
    );

    assert.equal(slowSata.inPreferredRegion, false);
    assert.equal(fastNvmeDe.inPreferredRegion, false);
    assert.equal(fastNvmeDe.total, fastNvmeUs.total);
    assert.ok(fastNvmeDe.imagePullS < slowSata.imagePullS / 2);
    assert.ok(fastNvmeDe.total > slowSata.total);
  });

  test("scoreVastOffer penalizes 49GB ingress-cost traps and disk bottlenecks on RTX 5090 full offers", () => {
    const videoHw = resolveHardwareProfile({
      modalities: ["voice", "video"],
      quality: "standard",
      config: defaultOrchestratorConfig,
    });
    const req = {
      instanceId: "inst-full-score",
      userId: "user-1",
      modalities: ["voice", "video"] as const,
      quality: "standard" as const,
      hardware: videoHw,
      env: {},
    };

    const ingressTrap = scoreVastOffer(
      {
        id: 1,
        gpu_name: "RTX 5090",
        gpu_ram: 32607,
        dph_total: 0.5,
        inet_down: 2000,
        inet_up: 500,
        inet_down_cost: 0.02,
        disk_bw: 2500,
        pcie_bw: 24,
        reliability: 0.995,
        duration: 86400,
        geolocation: "Frankfurt, DE",
      },
      req,
    );

    const cleanFastEu = scoreVastOffer(
      {
        id: 2,
        gpu_name: "RTX 5090",
        gpu_ram: 32607,
        dph_total: 0.75,
        inet_down: 2000,
        inet_up: 500,
        inet_down_cost: 0,
        disk_bw: 2500,
        pcie_bw: 24,
        reliability: 0.995,
        duration: 86400,
        geolocation: "Frankfurt, DE",
      },
      req,
    );

    const diskBottlenecked = scoreVastOffer(
      {
        id: 3,
        gpu_name: "RTX 5090",
        gpu_ram: 32607,
        dph_total: 0.75,
        inet_down: 3000,
        inet_up: 500,
        inet_down_cost: 0,
        disk_bw: 200,
        pcie_bw: 12,
        reliability: 0.995,
        duration: 86400,
        geolocation: "Frankfurt, DE",
      },
      req,
    );

    // 53.7 GB * $0.02/GB = $1.074 upfront pushes 1h effective cost well above the $0.75/hr host
    assert.ok(ingressTrap.estimatedSessionCostUsd > cleanFastEu.estimatedSessionCostUsd + 0.5);
    assert.ok(cleanFastEu.total > ingressTrap.total);

    // Slow disk bottlenecks 49 GB write + load even with higher inet_down
    assert.ok(diskBottlenecked.estimatedStartupS > cleanFastEu.estimatedStartupS * 1.5);
    assert.ok(cleanFastEu.total > diskBottlenecked.total);
  });

  test("extractVastCountryCode parses ISO-2 country codes from Vast.ai geolocation strings", () => {
    assert.equal(extractVastCountryCode("Frankfurt, DE"), "DE");
    assert.equal(extractVastCountryCode("Hanoi, VN"), "VN");
    assert.equal(extractVastCountryCode("nl"), "NL");
    assert.equal(extractVastCountryCode(" "), null);
    assert.equal(extractVastCountryCode(null), null);
    assert.equal(extractVastCountryCode(undefined), null);
  });

  test("scoreVastOffer blends measured pull/warmup speeds and enforces host/machine failure cooldown", () => {
    const voiceHw = resolveHardwareProfile({
      modalities: ["voice"],
      quality: "standard",
      config: defaultOrchestratorConfig,
    });
    const req = {
      instanceId: "inst-telemetry-score",
      userId: "user-1",
      modalities: ["voice"] as const,
      quality: "standard" as const,
      hardware: voiceHw,
      env: {},
    };
    const baseOffer = {
      id: 1,
      machine_id: 400,
      host_id: 900,
      gpu_name: "RTX 4060",
      gpu_ram: 8192,
      dph_total: 0.1,
      inet_down: 2000,
      inet_up: 500,
      disk_bw: 2500,
      reliability: 0.996,
      duration: 86400,
      geolocation: "Frankfurt, DE",
    };
    const nowMs = Date.UTC(2026, 11, 17, 3, 0, 0);

    const baseline = scoreVastOffer(baseOffer, req, { nowMs });

    // Host claims 2000 Mbps / 2500 MB/s, but observed cold pull was 200s
    const observedSlow = scoreVastOffer(baseOffer, req, {
      nowMs,
      machineStats: {
        provider: "vastai",
        machineId: "400",
        image: voiceHw.image,
        hostId: "900",
        geolocation: "Frankfurt, DE",
        imageCached: false,
        avgImagePullS: 200,
        avgVoiceWarmupS: 12,
        avgVideoWarmupS: null,
        successCount: 1,
        failureCount: 0,
        consecutiveFailures: 0,
        lastSuccessAt: new Date(nowMs - 60_000),
        lastFailureAt: null,
        lastFailureReason: null,
        updatedAt: new Date(nowMs - 60_000),
      },
    });

    // Sibling machine on the same host had 2 consecutive failures 5 minutes ago
    const hostCooldown = scoreVastOffer({ ...baseOffer, id: 2, machine_id: 401 }, req, {
      nowMs,
      hostReputation: {
        hostId: "900",
        successCount: 0,
        failureCount: 2,
        consecutiveFailures: 2,
        lastFailureAt: new Date(nowMs - 5 * 60_000),
      },
    });

    assert.ok(observedSlow.imagePullS > 150);
    assert.ok(baseline.total > observedSlow.total);
    assert.equal(hostCooldown.telemetryMult, 2.2);
    assert.ok(baseline.total > hostCooldown.total);

    // Under unified image, voice warmup (10s) must NOT pollute a video session's 49 GB model download estimate,
    // while imageCached=true IS shared across modalities.
    const videoHw = resolveHardwareProfile({
      modalities: ["video"],
      quality: "standard",
      config: defaultOrchestratorConfig,
    });
    const videoReq = {
      instanceId: "inst-video-shared-img",
      userId: "user-1",
      modalities: ["video"] as const,
      quality: "standard" as const,
      hardware: videoHw,
      env: {},
    };
    const videoOffer = {
      ...baseOffer,
      gpu_name: "RTX 5090",
      gpu_ram: 32607,
      dph_total: 0.78,
    };
    const videoUncached = scoreVastOffer(videoOffer, videoReq, { nowMs });
    const videoAfterVoiceCached = scoreVastOffer(videoOffer, videoReq, {
      nowMs,
      machineStats: {
        provider: "vastai",
        machineId: "400",
        image: videoHw.image,
        hostId: "900",
        geolocation: "Frankfurt, DE",
        imageCached: true,
        avgImagePullS: 28,
        avgVoiceWarmupS: 9,
        avgVideoWarmupS: null,
        successCount: 1,
        failureCount: 0,
        consecutiveFailures: 0,
        lastSuccessAt: new Date(nowMs - 60_000),
        lastFailureAt: null,
        lastFailureReason: null,
        updatedAt: new Date(nowMs - 60_000),
      },
    });
    assert.equal(videoAfterVoiceCached.cached, true);
    assert.equal(videoAfterVoiceCached.imagePullS, 5);
    // Still includes full 49 GB model download + load (not pulled down to 9s voice warmup!)
    assert.ok(videoAfterVoiceCached.estimatedStartupS > 300);
    assert.ok(videoAfterVoiceCached.estimatedStartupS < videoUncached.estimatedStartupS);
  });

  test("Vast.ai with MachineTelemetryStore confirms cache only after running/ready, persists across restarts, and avoids failing hosts", async () => {
    const searchBodies: Array<Record<string, unknown>> = [];
    const rentedOfferIds: Array<string> = [];
    let round = 1;

    const clientLayer = makeEffectMockHttpClient(({ method, url, bodyText }) => {
      if (method === "POST" && url.endsWith("/bundles/")) {
        const body = JSON.parse(bodyText) as Record<string, unknown>;
        searchBodies.push(body);

        if (body["machine_id"]) {
          return new Response(
            JSON.stringify({
              offers: [
                {
                  id: 3001,
                  machine_id: 701,
                  host_id: 801,
                  gpu_name: "RTX 4060",
                  gpu_ram: 8192,
                  dph_total: 0.12,
                  inet_down: 2000,
                  inet_up: 400,
                  disk_bw: 2500,
                  reliability: 0.996,
                  duration: 86400,
                  geolocation: "Frankfurt, DE",
                },
              ],
            }),
            { status: 200, headers: { "content-type": "application/json" } },
          );
        }

        if (round === 1) {
          return new Response(
            JSON.stringify({
              offers: [
                {
                  id: 3001,
                  machine_id: 701,
                  host_id: 801,
                  gpu_name: "RTX 4060",
                  gpu_ram: 8192,
                  dph_total: 0.1,
                  inet_down: 2000,
                  inet_up: 400,
                  disk_bw: 2500,
                  reliability: 0.996,
                  duration: 86400,
                  geolocation: "Frankfurt, DE",
                },
              ],
            }),
            { status: 200, headers: { "content-type": "application/json" } },
          );
        }

        if (round === 2) {
          // Unconfirmed machine 701 should NOT trigger targeted machine_id lookup yet
          return new Response(
            JSON.stringify({
              offers: [
                {
                  id: 3002,
                  machine_id: 702,
                  host_id: 802,
                  gpu_name: "RTX 4060",
                  gpu_ram: 8192,
                  dph_total: 0.1,
                  inet_down: 2000,
                  inet_up: 400,
                  disk_bw: 2500,
                  reliability: 0.996,
                  duration: 86400,
                  geolocation: "Frankfurt, DE",
                },
              ],
            }),
            { status: 200, headers: { "content-type": "application/json" } },
          );
        }

        // Round 3 & 4: offer 3002 (uncached) vs 3001 (confirmed cached via targeted lookup / failure test)
        return new Response(
          JSON.stringify({
            offers: [
              {
                id: 3002,
                machine_id: 702,
                host_id: 802,
                gpu_name: "RTX 4060",
                gpu_ram: 8192,
                dph_total: 0.1,
                inet_down: 2000,
                inet_up: 400,
                disk_bw: 2500,
                reliability: 0.996,
                duration: 86400,
                geolocation: "Frankfurt, DE",
              },
              {
                id: 3003,
                machine_id: 703,
                host_id: 803,
                gpu_name: "RTX 4060",
                gpu_ram: 8192,
                dph_total: 0.11,
                inet_down: 2000,
                inet_up: 400,
                disk_bw: 2500,
                reliability: 0.996,
                duration: 86400,
                geolocation: "Frankfurt, DE",
              },
            ],
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }

      if (method === "PUT" && url.includes("/asks/")) {
        const id = url.split("/asks/")[1]?.replace("/", "") ?? "";
        rentedOfferIds.push(id);
        return new Response(JSON.stringify({ success: true, new_contract: Number(id) + 50000 }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      return new Response("not found", { status: 404 });
    });

    await Effect.runPromise(
      Effect.gen(function* () {
        const telemetry = yield* MachineTelemetryStore;
        const voiceHw = resolveHardwareProfile({
          modalities: ["voice"],
          quality: "standard",
          config: defaultOrchestratorConfig,
        });

        const vast1 = yield* makeVastAiProvider({ apiKey: "vast_test", telemetry });
        round = 1;
        const p1 = yield* vast1.provision({
          instanceId: "inst-t1",
          userId: "user-1",
          modalities: ["voice"],
          quality: "standard",
          hardware: voiceHw,
          env: {},
        });
        assert.equal(p1.providerMachineId, "701");
        assert.equal(p1.providerHostId, "801");

        // Round 2 before machine 701 is confirmed running/ready: must NOT lookup machine_id=[701]
        round = 2;
        yield* vast1.provision({
          instanceId: "inst-t2",
          userId: "user-1",
          modalities: ["voice"],
          quality: "standard",
          hardware: voiceHw,
          env: {},
        });
        assert.equal(
          searchBodies.some((body) => "machine_id" in body),
          false,
        );

        // Confirm machine 701 completed pull + warmup, then instantiate a FRESH provider (API restart)
        yield* telemetry.recordImagePullCompleted({
          provider: "vastai",
          machineId: "701",
          hostId: "801",
          image: voiceHw.image,
          imagePullS: 25,
        });
        yield* telemetry.recordStartupReady({
          provider: "vastai",
          machineId: "701",
          hostId: "801",
          image: voiceHw.image,
          warmupS: 10,
          enableVideo: false,
        });

        const vastAfterRestart = yield* makeVastAiProvider({ apiKey: "vast_test", telemetry });
        round = 3;
        yield* vastAfterRestart.provision({
          instanceId: "inst-t3",
          userId: "user-1",
          modalities: ["voice"],
          quality: "standard",
          hardware: voiceHw,
          env: {},
        });
        assert.ok(
          searchBodies.some(
            (body) => JSON.stringify(body["machine_id"]) === JSON.stringify({ in: [701] }),
          ),
        );
        assert.equal(rentedOfferIds[2], "3001");

        // Record failure on machine 701 & host 802 -> should avoid both and pick 3003 (machine 703)
        yield* telemetry.recordStartupFailure({
          provider: "vastai",
          machineId: "701",
          hostId: "801",
          image: voiceHw.image,
          reason: "startup_timeout",
          beforeRunning: true,
        });
        yield* telemetry.recordStartupFailure({
          provider: "vastai",
          machineId: "702",
          hostId: "802",
          image: voiceHw.image,
          reason: "startup_failed",
          beforeRunning: false,
        });

        round = 4;
        yield* vastAfterRestart.provision({
          instanceId: "inst-t4",
          userId: "user-1",
          modalities: ["voice"],
          quality: "standard",
          hardware: voiceHw,
          env: {},
        });
        assert.equal(rentedOfferIds[3], "3003");
      }).pipe(Effect.provide(Layer.merge(clientLayer, MachineTelemetryStore.layerMemory))),
    );
  });

  test("Vast.ai stop and start handle running, stopped, 409 unavailable, and success=false responses", async () => {
    const putPayloads: Array<{ readonly url: string; readonly body: Record<string, unknown> }> = [];
    const clientLayer = makeEffectMockHttpClient(({ method, url, bodyText }) => {
      if (method === "PUT" && url.includes("/instances/")) {
        const body = JSON.parse(bodyText) as Record<string, unknown>;
        putPayloads.push({ url, body });
        if (url.endsWith("/instances/555/")) {
          return new Response(JSON.stringify({ success: true }), {
            status: 200,
            headers: { "content-type": "application/json" },
          });
        }
        if (url.endsWith("/instances/556/")) {
          return new Response("gpu busy", { status: 409 });
        }
        if (url.endsWith("/instances/557/")) {
          return new Response(JSON.stringify({ success: false, msg: "no gpu free" }), {
            status: 200,
            headers: { "content-type": "application/json" },
          });
        }
      }
      return new Response("not found", { status: 404 });
    });

    await Effect.runPromise(
      Effect.gen(function* () {
        const vastai = yield* makeVastAiProvider({ apiKey: "vast_test" });

        yield* vastai.stop("555");
        const okStart = yield* vastai.start("555", { sessionId: "sess-reclaimed" });
        const conflictStart = yield* vastai.start("556", { sessionId: "sess-busy" });
        const rejectedStart = yield* vastai.start("557", { sessionId: "sess-rejected" });

        assert.deepEqual(putPayloads[0]?.body, { state: "stopped" });
        assert.deepEqual(putPayloads[1]?.body, {
          state: "running",
          label: "metamorph-sess-reclaimed",
        });
        assert.deepEqual(okStart, { started: true });
        assert.equal(conflictStart.started, false);
        assert.match(conflictStart.reason ?? "", /409/);
        assert.deepEqual(rejectedStart, { started: false, reason: "no gpu free" });
      }).pipe(Effect.provide(clientLayer)),
    );
  });

  test("Vast.ai prioritizes per-request preferredRegions over static config and falls back globally when empty", async () => {
    const searchBodies: Array<Record<string, unknown>> = [];
    const rentedOfferIds: Array<string> = [];
    let allowRegionalOffers = true;

    const clientLayer = makeEffectMockHttpClient(({ method, url, bodyText }) => {
      if (method === "POST" && url.includes("/bundles/")) {
        const body = JSON.parse(bodyText) as Record<string, unknown>;
        searchBodies.push(body);
        const geoFilter = body["geolocation"] as { in?: string[] } | undefined;
        if (geoFilter?.in) {
          if (!allowRegionalOffers) {
            return new Response(JSON.stringify({ offers: [] }), {
              status: 200,
              headers: { "content-type": "application/json" },
            });
          }
          return new Response(
            JSON.stringify({
              offers: [
                {
                  id: 7101,
                  machine_id: 9101,
                  host_id: 8101,
                  gpu_name: "RTX 4060",
                  gpu_ram: 8192,
                  dph_total: 0.14,
                  inet_down: 2000,
                  inet_up: 400,
                  disk_bw: 2500,
                  reliability: 0.996,
                  duration: 86400,
                  geolocation: "Frankfurt, DE",
                },
              ],
            }),
            { status: 200, headers: { "content-type": "application/json" } },
          );
        }
        return new Response(
          JSON.stringify({
            offers: [
              {
                id: 7202,
                machine_id: 9202,
                host_id: 8202,
                gpu_name: "RTX 4060",
                gpu_ram: 8192,
                dph_total: 0.1,
                inet_down: 2000,
                inet_up: 400,
                disk_bw: 2500,
                reliability: 0.996,
                duration: 86400,
                geolocation: "Virginia, US",
              },
            ],
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }

      if (method === "PUT" && url.includes("/asks/")) {
        const id = url.split("/asks/")[1]?.replace("/", "") ?? "";
        rentedOfferIds.push(id);
        return new Response(JSON.stringify({ success: true, new_contract: Number(id) + 1000 }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      return new Response("not found", { status: 404 });
    });

    await Effect.runPromise(
      Effect.gen(function* () {
        const vastai = yield* makeVastAiProvider({
          apiKey: "vast_test",
          preferredRegions: ["US"],
        });
        const voiceHw = resolveHardwareProfile({
          modalities: ["voice"],
          quality: "standard",
          config: defaultOrchestratorConfig,
        });

        // 1) Per-request EU preferredRegions overrides static ["US"] and rents regional DE offer
        allowRegionalOffers = true;
        const p1 = yield* vastai.provision({
          instanceId: "inst-geo-1",
          userId: "user-1",
          modalities: ["voice"],
          quality: "standard",
          hardware: voiceHw,
          env: {},
          preferredRegions: ["de", "NL", "XX"],
        });
        assert.deepEqual(searchBodies[0]?.["geolocation"], { in: ["DE", "NL"] });
        assert.equal(rentedOfferIds[0], "7101");
        assert.equal(p1.providerGeolocation, "Frankfurt, DE");

        // 2) When regional tiers return zero offers, transparently falls back to global search
        searchBodies.length = 0;
        allowRegionalOffers = false;
        const p2 = yield* vastai.provision({
          instanceId: "inst-geo-2",
          userId: "user-1",
          modalities: ["voice"],
          quality: "standard",
          hardware: voiceHw,
          env: {},
          preferredRegions: ["SG"],
        });
        assert.deepEqual(searchBodies[0]?.["geolocation"], { in: ["SG"] });
        assert.ok(searchBodies.some((b) => !("geolocation" in b)));
        assert.equal(rentedOfferIds[1], "7202");
        assert.equal(p2.providerGeolocation, "Virginia, US");
      }).pipe(Effect.provide(clientLayer)),
    );
  });
});
