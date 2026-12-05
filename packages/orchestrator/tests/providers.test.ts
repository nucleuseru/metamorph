import assert from "node:assert/strict";
import { describe, test } from "node:test";

import { Effect, Layer } from "effect";
import { HttpClient, HttpClientResponse } from "effect/http";

import { defaultOrchestratorConfig } from "../src/config.ts";
import { makeProviderRegistry } from "../src/provider.ts";
import { makeVastAiProvider, scoreVastOffer } from "../src/providers/vastai.ts";
import { resolveHardwareProfile } from "../src/sizing.ts";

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
          modality: "video",
          quality: "standard",
          config: defaultOrchestratorConfig,
        });

        const provisioned = yield* registry.provisionWithFailover({
          instanceId: "inst-2",
          userId: "user-2",
          modality: "video",
          quality: "standard",
          hardware: hw,
          env: {},
        });

        assert.deepEqual(searchBodies[0]?.["gpu_name"], { eq: "RTX 5090" });
        assert.deepEqual(searchBodies[0]?.["compute_cap"], { gte: 800 });
        assert.deepEqual(searchBodies[0]?.["inet_down"], { gte: 1000 });
        assert.deepEqual(searchBodies[0]?.["inet_up"], { gte: 300 });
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
        const vastai = yield* makeVastAiProvider({ apiKey: "vast_test" });
        const registry = makeProviderRegistry([vastai]);
        const voiceHw = resolveHardwareProfile({
          modality: "voice",
          quality: "standard",
          config: defaultOrchestratorConfig,
        });

        const provisioned = yield* registry.provisionWithFailover({
          instanceId: "inst-voice",
          userId: "user-voice",
          modality: "voice",
          quality: "standard",
          hardware: voiceHw,
          env: {},
        });

        assert.equal(bundleCalls, 2);
        assert.deepEqual(searchBodies[0]?.["compute_cap"], { gte: 800 });
        assert.deepEqual(searchBodies[0]?.["inet_down"], { gte: 1000 });
        assert.deepEqual(searchBodies[0]?.["inet_up"], { gte: 200 });
        assert.deepEqual(searchBodies[0]?.["cpu_ram"], { gte: 16 * 1024 });
        assert.equal("pcie_bw" in (searchBodies[0] ?? {}), false);
        // Tier 2 relaxes bandwidth/PCIe to hard floors while keeping cpu_ram and compute_cap floors intact
        assert.deepEqual(searchBodies[1]?.["compute_cap"], { gte: 800 });
        assert.deepEqual(searchBodies[1]?.["inet_down"], { gte: 500 });
        assert.deepEqual(searchBodies[1]?.["inet_up"], { gte: 50 });
        assert.equal("pcie_bw" in (searchBodies[1] ?? {}), false);
        assert.deepEqual(searchBodies[1]?.["cpu_ram"], { gte: 16 * 1024 });
        assert.equal(provisioned.providerInstanceId, "88822");
      }).pipe(Effect.provide(clientLayer)),
    );
  });

  test("Vast.ai falls through to relaxed tiers preserving cpu_ram when strict offers fail with 409", async () => {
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
          modality: "video",
          quality: "standard",
          config: defaultOrchestratorConfig,
        });

        const provisioned = yield* registry.provisionWithFailover({
          instanceId: "inst-video-409",
          userId: "user-video",
          modality: "video",
          quality: "standard",
          hardware: videoHw,
          env: {},
        });

        assert.equal(bundleCalls, 3);
        assert.deepEqual(searchBodies[0]?.["inet_down"], { gte: 1000 });
        assert.deepEqual(searchBodies[0]?.["inet_up"], { gte: 300 });
        assert.deepEqual(searchBodies[0]?.["cpu_ram"], { gte: 48 * 1024 });
        assert.deepEqual(searchBodies[1]?.["inet_down"], { gte: 500 });
        assert.deepEqual(searchBodies[1]?.["inet_up"], { gte: 100 });
        assert.deepEqual(searchBodies[1]?.["cpu_ram"], { gte: 48 * 1024 });
        assert.equal("cpu_ram" in (searchBodies[2] ?? {}), false);
        assert.deepEqual(searchBodies[2]?.["inet_down"], { gte: 500 });
        assert.deepEqual(searchBodies[2]?.["inet_up"], { gte: 100 });
        assert.deepEqual(searchBodies[2]?.["compute_cap"], { gte: 800 });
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
          modality: "voice",
          quality: "standard",
          config: defaultOrchestratorConfig,
        });

        const provisioned = yield* registry.provisionWithFailover({
          instanceId: "inst-voice-custom-cc",
          userId: "user-voice",
          modality: "voice",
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

  test("scoreVastOffer ranks fast, reliable video offers above slightly cheaper slow hosts", () => {
    const videoHw = resolveHardwareProfile({
      modality: "video",
      quality: "standard",
      config: defaultOrchestratorConfig,
    });
    const req = {
      instanceId: "inst-score-vid",
      userId: "user-1",
      modality: "video" as const,
      quality: "standard" as const,
      hardware: videoHw,
      env: {},
    };

    const cheapSlow = scoreVastOffer(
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
      req,
    );

    const slightlyPricierFast = scoreVastOffer(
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
      req,
    );

    assert.ok(
      slightlyPricierFast.total > cheapSlow.total,
      `Expected fast reliable video offer (${slightlyPricierFast.total}) > cheap slow (${cheapSlow.total})`,
    );
  });

  test("scoreVastOffer ranks cost-efficient reliable voice offers above overpriced GPUs", () => {
    const voiceHw = resolveHardwareProfile({
      modality: "voice",
      quality: "standard",
      config: defaultOrchestratorConfig,
    });
    const req = {
      instanceId: "inst-score-voice",
      userId: "user-1",
      modality: "voice" as const,
      quality: "standard" as const,
      hardware: voiceHw,
      env: {},
    };

    const cheapReliable = scoreVastOffer(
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
      req,
    );

    const expensiveOverkill = scoreVastOffer(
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
      req,
    );

    assert.ok(
      cheapReliable.total > expensiveOverkill.total,
      `Expected cheap reliable voice offer (${cheapReliable.total}) > expensive H100 (${expensiveOverkill.total})`,
    );
  });

  test("Vast.ai skips offers on the same machine_id after 409 and avoids impossible 48GB RTX 5090 filter", async () => {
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
                gpu_name: "RTX 6000 Ada",
                gpu_ram: 49152,
                dph_total: 0.95,
                inet_down: 2000,
                inet_up: 500,
                disk_bw: 2500,
                reliability: 0.995,
              },
              {
                id: 1002,
                machine_id: 55,
                gpu_name: "RTX 6000 Ada",
                gpu_ram: 49152,
                dph_total: 0.96,
                inet_down: 2000,
                inet_up: 500,
                disk_bw: 2500,
                reliability: 0.995,
              },
              {
                id: 1003,
                machine_id: 77,
                gpu_name: "RTX PRO 6000",
                gpu_ram: 98304,
                dph_total: 1.15,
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
        const vastai = yield* makeVastAiProvider({
          apiKey: "vast_test",
          preferredGeolocations: ["US"],
        });
        const registry = makeProviderRegistry([vastai]);
        const highVideoHw = resolveHardwareProfile({
          modality: "video",
          quality: "high",
          config: defaultOrchestratorConfig,
        });

        const provisioned = yield* registry.provisionWithFailover({
          instanceId: "inst-high-vid",
          userId: "user-1",
          modality: "video",
          quality: "high",
          hardware: highVideoHw,
          env: {},
        });

        assert.equal("gpu_name" in (searchBodies[0] ?? {}), false);
        assert.deepEqual(searchBodies[0]?.["gpu_ram"], { gte: 48000 });
        assert.deepEqual(rentedOfferIds, ["1001", "1003"]);
        assert.equal(provisioned.providerInstanceId, "55503");
      }).pipe(Effect.provide(clientLayer)),
    );
  });
});
