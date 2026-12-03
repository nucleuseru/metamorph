import assert from "node:assert/strict";
import { describe, test } from "node:test";

import { Effect, Layer } from "effect";
import { HttpClient, HttpClientResponse } from "effect/http";

import { defaultOrchestratorConfig } from "../src/config.ts";
import { makeProviderRegistry } from "../src/provider.ts";
import { estimateOfferSessionCostUsd, makeVastAiProvider } from "../src/providers/vastai.ts";
import { DEFAULT_VOICE_SUPPORTED_GPUS, resolveHardwareProfile } from "../src/sizing.ts";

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

describe("GPU providers & failover", () => {
  test("Vast.ai provider searches RTX 5090 bundles, rents ask, resolves dynamic HostPort, and supports failover", async () => {
    const searchBodies: Array<Record<string, unknown>> = [];
    const clientLayer = makeEffectMockHttpClient(({ method, url, bodyText }) => {
      if (method === "POST" && url.endsWith("/bundles/")) {
        if (bodyText) {
          searchBodies.push(JSON.parse(bodyText) as Record<string, unknown>);
        }
        return new Response(
          JSON.stringify({
            offers: [{ id: 901, gpu_name: "RTX 5090", gpu_ram: 32000, dph_total: 0.85 }],
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }
      if (method === "PUT" && url.endsWith("/asks/901/")) {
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
        const vastai = yield* makeVastAiProvider({ apiKey: "vast_test" });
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

        assert.deepEqual(searchBodies[0]?.["gpu_name"], { eq: "RTX 5090" });
        assert.deepEqual(searchBodies[0]?.["compute_cap"], { gte: 800 });
        assert.deepEqual(searchBodies[0]?.["disk_space"], { gte: 60 });
        assert.deepEqual(searchBodies[0]?.["inet_down_cost"], { lte: 0.005 });
        assert.deepEqual(searchBodies[0]?.["inet_up_cost"], { lte: 0.005 });
        assert.equal("inet_down" in (searchBodies[0] ?? {}), false);
        assert.equal("inet_up" in (searchBodies[0] ?? {}), false);
        assert.deepEqual(searchBodies[0]?.["pcie_bw"], { gte: 12 });
        assert.deepEqual(searchBodies[0]?.["cpu_ram"], { gte: 48 * 1024 });
        assert.equal(provisioned.provider, "vastai");
        assert.equal(provisioned.providerInstanceId, "77711");
        assert.equal(provisioned.hourlyRateUsd, 0.85);
        assert.equal(provisioned.tlsSupported, false);
        assert.equal(provisioned.httpUrl, null);

        const status = yield* vastai.getStatus("77711");
        assert.equal(status.status, "running");
        assert.equal(status.httpUrl, "http://203.0.113.10:45123");
        assert.equal(status.wsUrl, "ws://203.0.113.10:45123/ws/session");
        assert.equal(status.tlsSupported, false);
      }).pipe(Effect.provide(clientLayer)),
    );
  });

  test("Vast.ai voice uses supported GPU allowlist, 6GB disk, and falls back to base query when cpu_ram search is empty", async () => {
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
        const vastai = yield* makeVastAiProvider({ apiKey: "vast_test" });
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
        assert.deepEqual(searchBodies[0]?.["gpu_name"], { in: [...DEFAULT_VOICE_SUPPORTED_GPUS] });
        assert.deepEqual(searchBodies[0]?.["disk_space"], { gte: 6 });
        assert.deepEqual(searchBodies[0]?.["inet_down_cost"], { lte: 0.005 });
        assert.deepEqual(searchBodies[0]?.["inet_up_cost"], { lte: 0.005 });
        assert.deepEqual(searchBodies[0]?.["compute_cap"], { gte: 800 });
        assert.equal("inet_down" in (searchBodies[0] ?? {}), false);
        assert.equal("inet_up" in (searchBodies[0] ?? {}), false);
        assert.deepEqual(searchBodies[0]?.["cpu_ram"], { gte: 16 * 1024 });
        assert.equal("pcie_bw" in (searchBodies[0] ?? {}), false);
        // Tier 2 drops soft cpu_ram filter while keeping GPU allowlist, disk, cost cap, and compute_cap floors intact
        assert.deepEqual(searchBodies[1]?.["gpu_name"], { in: [...DEFAULT_VOICE_SUPPORTED_GPUS] });
        assert.deepEqual(searchBodies[1]?.["disk_space"], { gte: 6 });
        assert.deepEqual(searchBodies[1]?.["compute_cap"], { gte: 800 });
        assert.equal("cpu_ram" in (searchBodies[1] ?? {}), false);
        assert.equal("pcie_bw" in (searchBodies[1] ?? {}), false);
        assert.equal(provisioned.providerInstanceId, "88822");
      }).pipe(Effect.provide(clientLayer)),
    );
  });

  test("Vast.ai falls through to relaxed tiers preserving cpu_ram before base when strict offers fail with 409", async () => {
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
              offers: [{ id: 901, gpu_name: "RTX 5090", gpu_ram: 32000, dph_total: 0.9 }],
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
            offers: [{ id: 903, gpu_name: "RTX 5090", gpu_ram: 32000, dph_total: 0.95 }],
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
        const vastai = yield* makeVastAiProvider({ apiKey: "vast_test" });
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

        assert.equal(bundleCalls, 3);
        assert.deepEqual(searchBodies[0]?.["pcie_bw"], { gte: 12 });
        assert.deepEqual(searchBodies[0]?.["cpu_ram"], { gte: 48 * 1024 });
        assert.equal("pcie_bw" in (searchBodies[1] ?? {}), false);
        assert.deepEqual(searchBodies[1]?.["cpu_ram"], { gte: 48 * 1024 });
        assert.equal("cpu_ram" in (searchBodies[2] ?? {}), false);
        assert.equal("pcie_bw" in (searchBodies[2] ?? {}), false);
        assert.equal("inet_down" in (searchBodies[2] ?? {}), false);
        assert.equal("inet_up" in (searchBodies[2] ?? {}), false);
        assert.deepEqual(searchBodies[2]?.["compute_cap"], { gte: 800 });
        assert.equal(provisioned.providerInstanceId, "99933");
      }).pipe(Effect.provide(clientLayer)),
    );
  });

  test("Vast.ai honors custom minComputeCap and maxInetCostPerTbUsd overrides", async () => {
    const searchBodies: Array<Record<string, unknown>> = [];
    const clientLayer = makeEffectMockHttpClient(({ method, url, bodyText }) => {
      if (method === "POST" && url.endsWith("/bundles/")) {
        if (bodyText) {
          searchBodies.push(JSON.parse(bodyText) as Record<string, unknown>);
        }
        return new Response(
          JSON.stringify({
            offers: [{ id: 904, gpu_name: "RTX 3060", gpu_ram: 12000, dph_total: 0.19 }],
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
          maxInetCostPerTbUsd: 2.5,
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
        assert.deepEqual(searchBodies[0]?.["inet_down_cost"], { lte: 0.0025 });
        assert.deepEqual(searchBodies[0]?.["inet_up_cost"], { lte: 0.0025 });
        assert.equal("inet_down" in (searchBodies[0] ?? {}), false);
        assert.equal("inet_up" in (searchBodies[0] ?? {}), false);
        assert.equal(provisioned.providerInstanceId, "66604");
      }).pipe(Effect.provide(clientLayer)),
    );
  });

  test("Vast.ai ranks offers by effective session cost rather than raw dph_total", async () => {
    let rentedOfferId: string | undefined;
    const clientLayer = makeEffectMockHttpClient(({ method, url }) => {
      if (method === "POST" && url.endsWith("/bundles/")) {
        return new Response(
          JSON.stringify({
            offers: [
              // Lower dph_total ($0.30/hr), but $5/TB inet + slow 100 Mbps download -> higher effective session cost
              {
                id: 910,
                gpu_name: "RTX 5090",
                gpu_ram: 32000,
                dph_total: 0.3,
                inet_down_cost: 0.005,
                inet_up_cost: 0.005,
                inet_down: 100,
                reliability: 0.99,
              },
              // Slightly higher dph_total ($0.40/hr), but free internet + 1000 Mbps download -> lower effective session cost
              {
                id: 911,
                gpu_name: "RTX 5090",
                gpu_ram: 32000,
                dph_total: 0.4,
                inet_down_cost: 0,
                inet_up_cost: 0,
                inet_down: 1000,
                reliability: 0.98,
              },
            ],
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }
      if (method === "PUT" && url.includes("/asks/")) {
        rentedOfferId = url.split("/asks/")[1]?.replace(/\/$/, "");
        return new Response(JSON.stringify({ success: true, new_contract: 55511 }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      return new Response("not found", { status: 404 });
    });

    const slowExpensiveNetCost = estimateOfferSessionCostUsd(
      { dph_total: 0.3, inet_down_cost: 0.005, inet_up_cost: 0.005, inet_down: 100 },
      { enableVideo: true },
    );
    const fastFreeNetCost = estimateOfferSessionCostUsd(
      { dph_total: 0.4, inet_down_cost: 0, inet_up_cost: 0, inet_down: 1000 },
      { enableVideo: true },
    );
    assert.ok(fastFreeNetCost < slowExpensiveNetCost);

    await Effect.runPromise(
      Effect.gen(function* () {
        const vastai = yield* makeVastAiProvider({ apiKey: "vast_test" });
        const registry = makeProviderRegistry([vastai]);
        const videoHw = resolveHardwareProfile({
          modalities: ["video"],
          quality: "standard",
          config: defaultOrchestratorConfig,
        });

        const provisioned = yield* registry.provisionWithFailover({
          instanceId: "inst-effective-cost",
          userId: "user-video",
          modalities: ["video"],
          quality: "standard",
          hardware: videoHw,
          env: {},
        });

        assert.equal(rentedOfferId, "911");
        assert.equal(provisioned.providerInstanceId, "55511");
      }).pipe(Effect.provide(clientLayer)),
    );
  });
});
