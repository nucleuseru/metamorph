import { Effect, Schema } from "effect";
import { HttpClient, HttpClientRequest } from "effect/http";

import { NoCapacityError, ProviderUnavailableError } from "../errors.ts";
import {
  decodeProviderJson,
  mapProviderHttpError,
  normalizeGpuCacheSlug,
  type CacheUrlResolver,
  type GpuProvider,
  type ManagedProviderInstance,
  type ProviderInstanceStatus,
  type ProvisionRequest,
  type ProvisionedInstance,
} from "../provider.ts";

export interface VastAiConfig {
  readonly apiKey: string;
  readonly baseUrl?: string | undefined;
  readonly maxPricePerHrUsd?: number | undefined;
  readonly minInetDownMbps?: number | undefined;
  readonly minInetUpMbps?: number | undefined;
  readonly minPcieBwGbps?: number | undefined;
  readonly minCpuRamGb?: number | undefined;
  readonly minComputeCap?: number | undefined;
  readonly resolveCacheUrl?: CacheUrlResolver | undefined;
}

const VastOffer = Schema.Struct({
  id: Schema.Int,
  machine_id: Schema.optionalKey(Schema.NullOr(Schema.Int)),
  gpu_name: Schema.optionalKey(Schema.String),
  gpu_ram: Schema.optionalKey(Schema.Finite),
  dph_total: Schema.optionalKey(Schema.Finite),
  dlperf: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  gpu_mem_bw: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  pcie_bw: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  cpu_ram: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  cpu_cores_effective: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  disk_bw: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  inet_down: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  inet_up: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  inet_down_cost: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  inet_up_cost: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  storage_cost: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  reliability: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  duration: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  static_ip: Schema.optionalKey(Schema.NullOr(Schema.Boolean)),
});

export type VastOfferInfo = typeof VastOffer.Type;

const VastSearchResponse = Schema.Struct({
  offers: Schema.Array(VastOffer),
});

const VastCreateResponse = Schema.Struct({
  success: Schema.optionalKey(Schema.Boolean),
  new_contract: Schema.Int,
});

const VastPortMapping = Schema.Struct({
  HostPort: Schema.Union([Schema.String, Schema.Int]),
});

const VastInstance = Schema.Struct({
  id: Schema.Int,
  label: Schema.optionalKey(Schema.NullOr(Schema.String)),
  actual_status: Schema.optionalKey(Schema.NullOr(Schema.String)),
  public_ipaddr: Schema.optionalKey(Schema.NullOr(Schema.String)),
  start_date: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  ports: Schema.optionalKey(
    Schema.NullOr(Schema.Record(Schema.String, Schema.Array(VastPortMapping))),
  ),
});

const VastShowInstanceResponse = Schema.Union([
  VastInstance,
  Schema.Struct({ instances: VastInstance }),
]);

const VastListInstancesResponse = Schema.Struct({
  instances: Schema.Array(VastInstance),
});

const decodeVastSearch = Schema.decodeUnknownEffect(VastSearchResponse);
const decodeVastCreate = Schema.decodeUnknownEffect(VastCreateResponse);
const decodeVastShow = Schema.decodeUnknownEffect(VastShowInstanceResponse);
const decodeVastList = Schema.decodeUnknownEffect(VastListInstancesResponse);

const METAMORPH_LABEL_PREFIX = "metamorph-";

const mapVastStatus = (rawStatus: string | null | undefined): ProviderInstanceStatus["status"] => {
  const s = rawStatus?.toLowerCase();
  if (s === "running") return "running";
  if (s === "stopped") return "stopped";
  if (s === "exited" || s === "offline" || s === "unknown") return "failed";
  return "provisioning";
};

const extractVastEndpoints = (inst: typeof VastInstance.Type) => {
  const ip = inst.public_ipaddr?.trim();
  const portEntry = inst.ports?.["8000/tcp"]?.[0];
  if (!ip || !portEntry) {
    return { httpUrl: null, wsUrl: null };
  }
  const hostPort = String(portEntry.HostPort);
  return {
    httpUrl: `http://${ip}:${hostPort}`,
    wsUrl: `ws://${ip}:${hostPort}/ws/session`,
  };
};

const extractInstanceIdFromLabel = (label: string | null | undefined): string | null => {
  if (!label || !label.startsWith(METAMORPH_LABEL_PREFIX)) return null;
  const suffix = label.slice(METAMORPH_LABEL_PREFIX.length).trim();
  return suffix === "" ? null : suffix;
};

const MAX_CACHED_MACHINES_PER_IMAGE = 32;

const clamp01 = (value: number): number => Math.max(0, Math.min(1, value));

const logNorm = (value: number | null | undefined, target: number, fallback = 0.35): number =>
  value != null && Number.isFinite(value) && value > 0
    ? clamp01(Math.log1p(value) / Math.log1p(target))
    : fallback;

const costCurve = (effectiveDphUsd: number, pivotUsd: number): number =>
  1 / (1 + Math.max(0, effectiveDphUsd) / pivotUsd);

export interface ScoreVastOfferOptions {
  readonly cachedMachineIds?: ReadonlySet<number> | undefined;
}

/**
 * Scores a Vast.ai offer using modality-weighted effective cost (without max-price caps),
 * I/O, compute, reliability, and an affinity bonus for machines with a cached Docker image.
 */
export const scoreVastOffer = (
  offer: VastOfferInfo,
  request: ProvisionRequest,
  options: ScoreVastOfferOptions = {},
): { readonly total: number; readonly effectiveDphUsd: number; readonly cached: boolean } => {
  const storagePerHr = ((offer.storage_cost ?? 0) * request.hardware.diskGb) / 730;
  const netPerHr =
    (offer.inet_down_cost ?? 0) * (request.hardware.enableVideo ? 25 : 3) +
    (offer.inet_up_cost ?? 0) * (request.hardware.enableVideo ? 1.0 : 0.12);
  const effectiveDphUsd = (offer.dph_total ?? 2.0) + storagePerHr + netPerHr;
  const cached =
    offer.machine_id != null && (options.cachedMachineIds?.has(offer.machine_id) ?? false);

  const relNorm =
    offer.reliability != null && Number.isFinite(offer.reliability)
      ? clamp01((offer.reliability - 0.9) / 0.1)
      : 0.5;
  const reliability =
    0.6 * relNorm + 0.25 * logNorm(offer.duration, 14400, 0.4) + 0.15 * (offer.static_ip ? 1 : 0.5);

  if (request.hardware.enableVideo) {
    const cost = costCurve(effectiveDphUsd, 0.75);
    const network =
      0.72 * (0.65 * logNorm(offer.inet_down, 2500) + 0.35 * logNorm(offer.disk_bw, 3000)) +
      0.28 * logNorm(offer.inet_up, 500);
    const compute = clamp01(
      0.5 * logNorm(offer.dlperf, 150) +
        0.3 * logNorm(offer.gpu_mem_bw, 1800) +
        0.2 *
          (0.5 * logNorm(offer.pcie_bw, 32) +
            0.35 * logNorm(offer.cpu_ram, 96 * 1024) +
            0.15 * logNorm(offer.cpu_cores_effective, 16)),
    );
    const baseScore = clamp01(0.3 * cost + 0.34 * network + 0.22 * compute + 0.14 * reliability);
    return {
      total: baseScore + (cached ? 0.05 : 0),
      effectiveDphUsd,
      cached,
    };
  }

  const cost = costCurve(effectiveDphUsd, 0.15);
  const network = 0.5 * logNorm(offer.inet_down, 300) + 0.5 * logNorm(offer.inet_up, 100);
  const compute =
    0.5 * logNorm(offer.dlperf, 25) +
    0.3 * logNorm(offer.cpu_cores_effective, 6) +
    0.2 * logNorm(offer.cpu_ram, 16 * 1024);
  const baseScore = clamp01(0.45 * cost + 0.25 * reliability + 0.15 * network + 0.15 * compute);
  return {
    total: baseScore + (cached ? 0.08 : 0),
    effectiveDphUsd,
    cached,
  };
};

/** Builds a Vast.ai REST v0 `GpuProvider` using the provided Effect `HttpClient`. */
export const makeVastAiProvider = Effect.fn("makeVastAiProvider")(function* (config: VastAiConfig) {
  const baseUrl = (config.baseUrl ?? "https://console.vast.ai/api/v0").replace(/\/+$/, "");
  const baseClient = yield* HttpClient.HttpClient;
  const client = baseClient.pipe(
    HttpClient.mapRequest((req) =>
      req.pipe(
        HttpClientRequest.prependUrl(baseUrl),
        HttpClientRequest.bearerToken(config.apiKey),
        HttpClientRequest.acceptJson,
      ),
    ),
  );

  // In-memory LRU set of previously selected machine IDs per Docker image for cache affinity.
  const cachedMachinesByImage = new Map<string, Set<number>>();
  const recordCachedMachine = (image: string, machineId: number): void => {
    let machines = cachedMachinesByImage.get(image);
    if (!machines) {
      machines = new Set<number>();
      cachedMachinesByImage.set(image, machines);
    }
    machines.delete(machineId);
    machines.add(machineId);
    while (machines.size > MAX_CACHED_MACHINES_PER_IMAGE) {
      const oldest = machines.values().next().value;
      if (oldest === undefined) break;
      machines.delete(oldest);
    }
  };

  const provision: GpuProvider["provision"] = Effect.fn("VastAiProvider.provision")(function* (
    request: ProvisionRequest,
  ) {
    const baseSearchQuery: Record<string, unknown> = {
      limit: 64,
      type: "on-demand",
      order: [["dph_total", "asc"]],
      rentable: { eq: true },
      rented: { eq: false },
      num_gpus: { eq: 1 },
      gpu_ram: { gte: request.hardware.minVramGb * 1000 },
      cuda_max_good: { gte: Number(request.hardware.minCudaVersion) },
      direct_port_count: { gte: 1 },
      disk_space: { gte: request.hardware.diskGb },
      reliability: { gte: 0.95 },
      duration: { gte: 3600 },
      verified: { eq: true },
    };
    const minComputeCap = config.minComputeCap ?? request.hardware.minComputeCap;
    if (minComputeCap > 0) {
      baseSearchQuery["compute_cap"] = { gte: minComputeCap };
    }
    if (request.hardware.gpuName) {
      baseSearchQuery["gpu_name"] = { eq: request.hardware.gpuName };
    }
    if (config.maxPricePerHrUsd !== undefined) {
      baseSearchQuery["dph_total"] = { lte: config.maxPricePerHrUsd };
    }

    const minInetDownMbps = config.minInetDownMbps ?? (request.hardware.enableVideo ? 1000 : 300);
    const defaultFloorDown = request.hardware.enableVideo ? 500 : 100;
    const floorInetDownMbps = minInetDownMbps > 0 ? Math.min(minInetDownMbps, defaultFloorDown) : 0;
    const minInetUpMbps = config.minInetUpMbps ?? (request.hardware.enableVideo ? 300 : 100);
    const defaultFloorUp = request.hardware.enableVideo ? 100 : 50;
    const floorInetUpMbps = minInetUpMbps > 0 ? Math.min(minInetUpMbps, defaultFloorUp) : 0;
    if (floorInetDownMbps > 0) baseSearchQuery["inet_down"] = { gte: floorInetDownMbps };
    if (floorInetUpMbps > 0) baseSearchQuery["inet_up"] = { gte: floorInetUpMbps };

    const strictQuery: Record<string, unknown> = { ...baseSearchQuery };
    const relaxedBwQuery: Record<string, unknown> = { ...baseSearchQuery };
    const minPcieBwGbps = config.minPcieBwGbps ?? (request.hardware.enableVideo ? 12 : undefined);
    const minCpuRamGb = config.minCpuRamGb ?? (request.hardware.enableVideo ? 48 : 16);
    const maxVramGb = request.hardware.maxVramGb;

    let hasBwFilters = false;
    let hasCpuRamFilter = false;
    let hasMaxVramFilter = false;
    if (minInetDownMbps > floorInetDownMbps) {
      strictQuery["inet_down"] = { gte: minInetDownMbps };
      hasBwFilters = true;
    }
    if (minInetUpMbps > floorInetUpMbps) {
      strictQuery["inet_up"] = { gte: minInetUpMbps };
      hasBwFilters = true;
    }
    if (minPcieBwGbps !== undefined && minPcieBwGbps > 0) {
      strictQuery["pcie_bw"] = { gte: minPcieBwGbps };
      hasBwFilters = true;
    }
    if (minCpuRamGb > 0) {
      strictQuery["cpu_ram"] = { gte: minCpuRamGb * 1024 };
      relaxedBwQuery["cpu_ram"] = { gte: minCpuRamGb * 1024 };
      hasCpuRamFilter = true;
    }
    if (maxVramGb !== undefined && maxVramGb >= request.hardware.minVramGb) {
      const boundedGpuRam = {
        gte: request.hardware.minVramGb * 1000,
        lte: maxVramGb * 1000,
      };
      strictQuery["gpu_ram"] = boundedGpuRam;
      relaxedBwQuery["gpu_ram"] = boundedGpuRam;
      hasMaxVramFilter = true;
    }

    const searchTiers: Array<Record<string, unknown>> = [strictQuery];
    if (hasBwFilters && (hasCpuRamFilter || hasMaxVramFilter)) searchTiers.push(relaxedBwQuery);
    if (hasBwFilters || hasCpuRamFilter || hasMaxVramFilter) searchTiers.push(baseSearchQuery);

    const searchBundles = Effect.fn("VastAiProvider.searchBundles")(function* (
      query: Record<string, unknown>,
    ) {
      const searchResp = yield* HttpClientRequest.post("/bundles/").pipe(
        HttpClientRequest.bodyJsonUnsafe(query),
        client.execute,
        Effect.mapError(mapProviderHttpError("vastai", "Vast.ai POST /bundles/")),
      );
      return yield* decodeProviderJson(
        "vastai",
        "Vast.ai POST /bundles/",
        searchResp,
        decodeVastSearch,
      );
    });

    const cachedMachineIds = cachedMachinesByImage.get(request.hardware.image);
    const envMap: Record<string, string> = { "-p 8000:8000": "1", ...request.env };
    const triedOfferIds = new Set<number>();
    const failedMachineIds = new Set<number>();
    let searchedCachedMachines = false;
    let anyOffersSeen = false;
    let lastMsg = "Failed to rent any Vast.ai offer.";

    for (const tierQuery of searchTiers) {
      const searchData = yield* searchBundles(tierQuery);
      const candidateOffers: Array<VastOfferInfo> = [...searchData.offers];

      if (!searchedCachedMachines && cachedMachineIds && cachedMachineIds.size > 0) {
        const hasCachedOffer = candidateOffers.some(
          (offer) => offer.machine_id != null && cachedMachineIds.has(offer.machine_id),
        );
        searchedCachedMachines = true;
        if (!hasCachedOffer) {
          const cachedData = yield* searchBundles({
            ...tierQuery,
            machine_id: { in: [...cachedMachineIds] },
          }).pipe(Effect.orElseSucceed(() => ({ offers: [] as ReadonlyArray<VastOfferInfo> })));
          const seenIds = new Set(candidateOffers.map((offer) => offer.id));
          for (const offer of cachedData.offers) {
            if (!seenIds.has(offer.id)) {
              candidateOffers.push(offer);
              seenIds.add(offer.id);
            }
          }
        }
      }

      if (candidateOffers.length > 0) anyOffersSeen = true;

      const ranked = candidateOffers
        .filter(
          (offer) =>
            !triedOfferIds.has(offer.id) &&
            (offer.machine_id == null || !failedMachineIds.has(offer.machine_id)),
        )
        .map((offer) => ({ offer, score: scoreVastOffer(offer, request, { cachedMachineIds }) }))
        .sort((a, b) => {
          if (Math.abs(b.score.total - a.score.total) > 1e-6) {
            return b.score.total - a.score.total;
          }
          const dphDiff =
            (a.offer.dph_total ?? Number.POSITIVE_INFINITY) -
            (b.offer.dph_total ?? Number.POSITIVE_INFINITY);
          return dphDiff !== 0 ? dphDiff : a.offer.id - b.offer.id;
        });

      for (const { offer, score } of ranked.slice(0, 5)) {
        if (offer.machine_id != null && failedMachineIds.has(offer.machine_id)) continue;
        triedOfferIds.add(offer.id);

        const offerEnv = { ...envMap };
        if (
          request.hardware.enableVideo &&
          config.resolveCacheUrl &&
          !offerEnv["ENGINE_VIDEO_COMPILE_CACHE_URL"]
        ) {
          const gpuSlug = normalizeGpuCacheSlug(offer.gpu_name ?? "unknown");
          const compileRes = yield* config.resolveCacheUrl(
            `engine-cache/compile/${gpuSlug}.tar.zst`,
            "application/zstd",
          );
          if (compileRes.downloadUrl) {
            offerEnv["ENGINE_VIDEO_COMPILE_CACHE_URL"] = compileRes.downloadUrl;
          } else if (compileRes.uploadUrl) {
            offerEnv["ENGINE_VIDEO_COMPILE_CACHE_UPLOAD_URL"] = compileRes.uploadUrl;
          }
        }

        const createResp = yield* HttpClientRequest.put(`/asks/${offer.id}/`).pipe(
          HttpClientRequest.bodyJsonUnsafe({
            image: request.hardware.image,
            disk: request.hardware.diskGb,
            runtype: "args",
            label: `${METAMORPH_LABEL_PREFIX}${request.instanceId}`,
            cancel_unavail: true,
            env: offerEnv,
          }),
          client.execute,
          Effect.mapError(mapProviderHttpError("vastai", `Vast.ai PUT /asks/${offer.id}/`)),
        );

        if (createResp.status === 400 || createResp.status === 404 || createResp.status === 409) {
          if (offer.machine_id != null) failedMachineIds.add(offer.machine_id);
          const text = yield* createResp.text.pipe(Effect.orElseSucceed(() => ""));
          lastMsg = `Vast.ai offer ${offer.id} unavailable (HTTP ${createResp.status}): ${text}`;
          continue;
        }

        const created = yield* decodeProviderJson(
          "vastai",
          `Vast.ai PUT /asks/${offer.id}/`,
          createResp,
          decodeVastCreate,
        );

        if (offer.machine_id != null) {
          recordCachedMachine(request.hardware.image, offer.machine_id);
        }

        yield* Effect.logDebug(
          `Selected Vast.ai offer ${offer.id} (${offer.gpu_name ?? "unknown"}, machine=${offer.machine_id ?? "unknown"}, cached=${score.cached}, $${score.effectiveDphUsd.toFixed(3)}/hr eff, score=${score.total.toFixed(3)})`,
        );

        return {
          provider: "vastai",
          providerInstanceId: String(created.new_contract),
          gpuType: offer.gpu_name ?? "vastai-gpu",
          hourlyRateUsd: offer.dph_total ?? null,
          httpUrl: null,
          wsUrl: null,
          tlsSupported: false,
        } satisfies ProvisionedInstance;
      }
    }

    return yield* new NoCapacityError({
      modality: request.hardware.enableVideo ? "video" : "voice",
      quality: request.quality,
      attemptedProviders: ["vastai"],
      message: anyOffersSeen
        ? lastMsg
        : request.hardware.gpuName
          ? `No Vast.ai offers found for ${request.hardware.gpuName} with >=${request.hardware.minVramGb}GB VRAM and CUDA >=${request.hardware.minCudaVersion}.`
          : `No Vast.ai offers found with >=${request.hardware.minVramGb}GB VRAM and CUDA >=${request.hardware.minCudaVersion}.`,
    });
  });

  const getStatus: GpuProvider["getStatus"] = Effect.fn("VastAiProvider.getStatus")(function* (
    providerInstanceId: string,
  ) {
    const resp = yield* client
      .get(`/instances/${encodeURIComponent(providerInstanceId)}/`)
      .pipe(
        Effect.mapError(
          mapProviderHttpError("vastai", `Vast.ai GET /instances/${providerInstanceId}/`),
        ),
      );

    if (resp.status === 404) {
      return {
        status: "terminated" as const,
        httpUrl: null,
        wsUrl: null,
        tlsSupported: false,
        reason: "not_found",
      };
    }

    const parsed = yield* decodeProviderJson(
      "vastai",
      `Vast.ai GET /instances/${providerInstanceId}/`,
      resp,
      decodeVastShow,
    );
    const inst = "instances" in parsed ? parsed.instances : parsed;
    const status = mapVastStatus(inst.actual_status);
    const endpoints = extractVastEndpoints(inst);

    return {
      status,
      httpUrl: status === "terminated" ? null : endpoints.httpUrl,
      wsUrl: status === "terminated" ? null : endpoints.wsUrl,
      tlsSupported: false,
      reason: inst.actual_status ?? undefined,
    };
  });

  const terminate: GpuProvider["terminate"] = Effect.fn("VastAiProvider.terminate")(function* (
    providerInstanceId: string,
  ) {
    const resp = yield* client
      .del(`/instances/${encodeURIComponent(providerInstanceId)}/`)
      .pipe(
        Effect.mapError(
          mapProviderHttpError("vastai", `Vast.ai DELETE /instances/${providerInstanceId}/`),
        ),
      );
    if (resp.status === 404 || (resp.status >= 200 && resp.status < 300)) {
      return;
    }
    return yield* new ProviderUnavailableError({
      provider: "vastai",
      message: `Vast.ai DELETE /instances/${providerInstanceId}/ returned HTTP ${resp.status}`,
      retryable: resp.status === 429 || resp.status >= 500,
    });
  });

  const listManaged: GpuProvider["listManaged"] = Effect.gen(function* () {
    const resp = yield* client
      .get("/instances/")
      .pipe(Effect.mapError(mapProviderHttpError("vastai", "Vast.ai GET /instances/")));
    const parsed = yield* decodeProviderJson(
      "vastai",
      "Vast.ai GET /instances/",
      resp,
      decodeVastList,
    );

    const managed: Array<ManagedProviderInstance> = [];
    for (const inst of parsed.instances) {
      const instanceId = extractInstanceIdFromLabel(inst.label);
      if (instanceId === null) continue;
      managed.push({
        provider: "vastai",
        providerInstanceId: String(inst.id),
        instanceId,
        status: mapVastStatus(inst.actual_status),
        createdAtMs: inst.start_date != null ? Math.round(inst.start_date * 1000) : null,
      });
    }
    return managed;
  }).pipe(Effect.withSpan("VastAiProvider.listManaged"));

  return {
    name: "vastai",
    provision,
    getStatus,
    terminate,
    listManaged,
  } satisfies GpuProvider;
});
