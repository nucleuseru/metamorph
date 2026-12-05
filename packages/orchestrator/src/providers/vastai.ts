import { Effect, Schema } from "effect";
import { HttpClient, HttpClientRequest } from "effect/http";

import { NoCapacityError, ProviderUnavailableError } from "../errors.ts";
import type {
  GpuProvider,
  ManagedProviderInstance,
  ProviderInstanceStatus,
  ProvisionRequest,
  ProvisionedInstance,
} from "../provider.ts";

export interface VastAiConfig {
  readonly apiKey: string;
  readonly baseUrl?: string | undefined;
  readonly maxPricePerHrUsd?: number | undefined;
  readonly minReliability?: number | undefined;
  readonly verifiedOnly?: boolean | undefined;
  /** Preferred minimum host download bandwidth in Mb/s (default: 1000 for video and voice; hard floor: 500). */
  readonly minInetDownMbps?: number | undefined;
  /** Preferred minimum host upload bandwidth in Mb/s (defaults: 300 video, 200 voice; hard floors: 100 video, 50 voice). */
  readonly minInetUpMbps?: number | undefined;
  /** Minimum PCIe bandwidth in GB/s (defaults: 12 video, unset voice). */
  readonly minPcieBwGbps?: number | undefined;
  /** Minimum host system RAM in GiB (defaults: 48 video, 16 voice). */
  readonly minCpuRamGb?: number | undefined;
  /** Minimum CUDA compute capability * 100 (default: 800 for Ampere sm_80+, required by PyTorch cu128 and native BF16). */
  readonly minComputeCap?: number | undefined;
  /** Minimum remaining rental duration in seconds (default: 3600). Set to 0 to disable. */
  readonly minDurationSec?: number | undefined;
  /** Optional preferred country/region substrings (case-insensitive) matched against Vast.ai `geolocation`. */
  readonly preferredGeolocations?: ReadonlyArray<string> | undefined;
  /** Maximum number of candidate offers fetched per search tier for local scoring (default: 64). */
  readonly offerPoolLimit?: number | undefined;
  /** Optional HTTPS/WSS reverse proxy base URL if Vast instances sit behind a TLS gateway. */
  readonly tlsProxyBaseUrl?: string | undefined;
}

const VastOffer = Schema.Struct({
  id: Schema.Int,
  machine_id: Schema.optionalKey(Schema.NullOr(Schema.Int)),
  host_id: Schema.optionalKey(Schema.NullOr(Schema.Int)),
  gpu_name: Schema.optionalKey(Schema.String),
  gpu_ram: Schema.optionalKey(Schema.Finite),
  dph_total: Schema.optionalKey(Schema.Finite),
  dlperf: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  total_flops: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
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
  compute_cap: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  cuda_max_good: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  driver_version: Schema.optionalKey(Schema.NullOr(Schema.String)),
  geolocation: Schema.optionalKey(Schema.NullOr(Schema.String)),
  static_ip: Schema.optionalKey(Schema.NullOr(Schema.Boolean)),
  direct_port_count: Schema.optionalKey(Schema.NullOr(Schema.Int)),
});

export type VastOfferInfo = typeof VastOffer.Type;

export interface VastOfferScoreBreakdown {
  readonly total: number;
  readonly effectiveDphUsd: number;
  readonly cost: number;
  readonly compute: number;
  readonly network: number;
  readonly reliability: number;
  readonly region: number;
}

const VastSearchResponse = Schema.Struct({
  offers: Schema.Array(VastOffer),
});

const VastCreateResponse = Schema.Struct({
  success: Schema.optionalKey(Schema.Boolean),
  new_contract: Schema.Int,
});

const VastPortMapping = Schema.Struct({
  HostIp: Schema.optionalKey(Schema.String),
  HostPort: Schema.Union([Schema.String, Schema.Int]),
});

const VastInstance = Schema.Struct({
  id: Schema.Int,
  label: Schema.optionalKey(Schema.NullOr(Schema.String)),
  actual_status: Schema.optionalKey(Schema.NullOr(Schema.String)),
  public_ipaddr: Schema.optionalKey(Schema.NullOr(Schema.String)),
  dph_total: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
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

const extractVastEndpoints = (
  inst: typeof VastInstance.Type,
  tlsProxyBaseUrl: string | undefined,
): {
  readonly httpUrl: string | null;
  readonly wsUrl: string | null;
  readonly tlsSupported: boolean;
} => {
  if (tlsProxyBaseUrl) {
    const cleanBase = tlsProxyBaseUrl.replace(/\/+$/, "");
    const wsBase = cleanBase.replace(/^http(s?):\/\//i, "ws$1://");
    return {
      httpUrl: `${cleanBase}/${inst.id}`,
      wsUrl: `${wsBase}/${inst.id}/ws/session`,
      tlsSupported: true,
    };
  }
  const ip = inst.public_ipaddr?.trim();
  const portEntry = inst.ports?.["8000/tcp"]?.[0];
  if (!ip || !portEntry) {
    return { httpUrl: null, wsUrl: null, tlsSupported: false };
  }
  const hostPort = String(portEntry.HostPort);
  return {
    httpUrl: `http://${ip}:${hostPort}`,
    wsUrl: `ws://${ip}:${hostPort}/ws/session`,
    tlsSupported: false,
  };
};

const extractInstanceIdFromLabel = (label: string | null | undefined): string | null => {
  if (!label || !label.startsWith(METAMORPH_LABEL_PREFIX)) return null;
  const suffix = label.slice(METAMORPH_LABEL_PREFIX.length).trim();
  return suffix === "" ? null : suffix;
};

const clamp01 = (value: number): number => Math.max(0, Math.min(1, value));

const logNorm = (value: number | null | undefined, target: number, fallback = 0.35): number => {
  if (value === null || value === undefined || !Number.isFinite(value) || value <= 0) {
    return fallback;
  }
  return clamp01(Math.log1p(value) / Math.log1p(target));
};

const normReliability = (value: number | null | undefined, fallback = 0.5): number => {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return fallback;
  }
  // Map [0.90, 1.0] -> [0, 1] so differences between 0.95 and 0.999 are meaningful.
  return clamp01((value - 0.9) / 0.1);
};

const matchesPreferredGeolocation = (
  geolocation: string | null | undefined,
  preferred: ReadonlyArray<string> | undefined,
): number => {
  if (!preferred || preferred.length === 0) return 1;
  if (!geolocation) return 0;
  const hay = geolocation.toLowerCase();
  return preferred.some((token) => hay.includes(token.trim().toLowerCase())) ? 1 : 0;
};

const computeEffectiveDph = (offer: VastOfferInfo, request: ProvisionRequest): number => {
  const baseDph = offer.dph_total ?? 2.0;
  // storage_cost is $/GB/month (~730 hrs/month).
  const storagePerHr = ((offer.storage_cost ?? 0) * request.hardware.diskGb) / 730;
  // Amortize expected image + model + stream transfer over a 1-hour session.
  const estDownloadGb = request.hardware.enableVideo ? 25 : 3;
  const estUploadGb = request.hardware.enableVideo ? 1.0 : 0.12;
  const netPerHr =
    (offer.inet_down_cost ?? 0) * estDownloadGb + (offer.inet_up_cost ?? 0) * estUploadGb;
  return baseDph + storagePerHr + netPerHr;
};

/**
 * Scores a Vast.ai offer in `[0, 1]` using modality-specific weights across effective cost,
 * compute/memory fit, network/disk speed, reliability/duration, and optional geolocation.
 */
export const scoreVastOffer = (
  offer: VastOfferInfo,
  request: ProvisionRequest,
  config: Pick<VastAiConfig, "maxPricePerHrUsd" | "preferredGeolocations"> = {},
): VastOfferScoreBreakdown => {
  const effectiveDphUsd = computeEffectiveDph(offer, request);
  const hasRegionPref = Boolean(config.preferredGeolocations?.length);
  const region = matchesPreferredGeolocation(offer.geolocation, config.preferredGeolocations);

  const reliabilityScore =
    0.6 * normReliability(offer.reliability) +
    0.25 * logNorm(offer.duration, 14400, 0.4) +
    0.15 * (offer.static_ip ? 1 : 0.5);

  if (request.hardware.enableVideo) {
    const costCeiling = config.maxPricePerHrUsd ?? 2.5;
    const cost = 1 - clamp01(effectiveDphUsd / Math.max(0.1, costCeiling));

    const downloadAndDisk =
      0.65 * logNorm(offer.inet_down, 2500) + 0.35 * logNorm(offer.disk_bw, 3000);
    const upload = logNorm(offer.inet_up, 500);
    const network = 0.72 * downloadAndDisk + 0.28 * upload;

    const pcieAndRam =
      0.5 * logNorm(offer.pcie_bw, 32) +
      0.35 * logNorm(offer.cpu_ram, 96 * 1024) +
      0.15 * logNorm(offer.cpu_cores_effective, 16);
    const preferredGpuBonus =
      request.hardware.gpuName &&
      offer.gpu_name?.toLowerCase() === request.hardware.gpuName.toLowerCase()
        ? 0.05
        : 0;
    const compute = clamp01(
      0.5 * logNorm(offer.dlperf, 150) +
        0.3 * logNorm(offer.gpu_mem_bw, 1800) +
        0.2 * pcieAndRam +
        preferredGpuBonus,
    );

    const wRegion = hasRegionPref ? 0.12 : 0.03;
    const scale = (1 - wRegion) / 0.97;
    const total = clamp01(
      scale * (0.25 * cost + 0.35 * network + 0.24 * compute + 0.13 * reliabilityScore) +
        wRegion * region,
    );
    return {
      total,
      effectiveDphUsd,
      cost,
      compute,
      network,
      reliability: reliabilityScore,
      region,
    };
  }

  // Voice modality: lightweight GPU/VRAM, model baked into image, sensitive to cost & stability.
  const costCeiling = config.maxPricePerHrUsd ?? 0.8;
  const cost = 1 - clamp01(effectiveDphUsd / Math.max(0.05, costCeiling));

  const network = 0.5 * logNorm(offer.inet_down, 500) + 0.5 * logNorm(offer.inet_up, 200);
  const compute =
    0.5 * logNorm(offer.dlperf, 40) +
    0.3 * logNorm(offer.cpu_cores_effective, 8) +
    0.2 * logNorm(offer.cpu_ram, 32 * 1024);

  const wRegion = hasRegionPref ? 0.15 : 0.03;
  const scale = (1 - wRegion) / 0.97;
  const total = clamp01(
    scale * (0.4 * cost + 0.25 * reliabilityScore + 0.17 * network + 0.15 * compute) +
      wRegion * region,
  );
  return { total, effectiveDphUsd, cost, compute, network, reliability: reliabilityScore, region };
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

  const provision: GpuProvider["provision"] = Effect.fn("VastAiProvider.provision")(function* (
    request: ProvisionRequest,
  ) {
    const offerPoolLimit = Math.max(1, config.offerPoolLimit ?? 64);
    const minDurationSec = config.minDurationSec ?? 3600;
    const baseSearchQuery: Record<string, unknown> = {
      limit: offerPoolLimit,
      type: "on-demand",
      order: [["dph_total", "asc"]],
      rentable: { eq: true },
      rented: { eq: false },
      num_gpus: { eq: 1 },
      gpu_ram: { gte: request.hardware.minVramGb * 1000 },
      cuda_max_good: { gte: Number(request.hardware.minCudaVersion) },
      direct_port_count: { gte: 1 },
      disk_space: { gte: request.hardware.diskGb },
      reliability: { gte: config.minReliability ?? 0.95 },
    };
    if (minDurationSec > 0) {
      baseSearchQuery["duration"] = { gte: minDurationSec };
    }
    const minComputeCap = config.minComputeCap ?? 800;
    if (minComputeCap > 0) {
      baseSearchQuery["compute_cap"] = { gte: minComputeCap };
    }
    const applyGpuNameFilter =
      request.hardware.gpuName &&
      !(request.hardware.gpuName === "RTX 5090" && request.hardware.minVramGb > 32);
    if (applyGpuNameFilter && request.hardware.gpuName) {
      baseSearchQuery["gpu_name"] = { eq: request.hardware.gpuName };
    }
    if (config.verifiedOnly ?? true) {
      baseSearchQuery["verified"] = { eq: true };
    }
    if (config.maxPricePerHrUsd !== undefined) {
      baseSearchQuery["dph_total"] = { lte: config.maxPricePerHrUsd };
    }

    const minInetDownMbps = config.minInetDownMbps ?? 1000;
    const floorInetDownMbps = minInetDownMbps > 0 ? Math.min(minInetDownMbps, 500) : 0;
    const defaultMinInetUpMbps = request.hardware.enableVideo ? 300 : 200;
    const defaultFloorInetUpMbps = request.hardware.enableVideo ? 100 : 50;
    const minInetUpMbps = config.minInetUpMbps ?? defaultMinInetUpMbps;
    const floorInetUpMbps = minInetUpMbps > 0 ? Math.min(minInetUpMbps, defaultFloorInetUpMbps) : 0;
    if (floorInetDownMbps > 0) {
      baseSearchQuery["inet_down"] = { gte: floorInetDownMbps };
    }
    if (floorInetUpMbps > 0) {
      baseSearchQuery["inet_up"] = { gte: floorInetUpMbps };
    }

    const strictSearchQuery: Record<string, unknown> = { ...baseSearchQuery };
    const relaxedBwSearchQuery: Record<string, unknown> = { ...baseSearchQuery };
    const minPcieBwGbps = config.minPcieBwGbps ?? (request.hardware.enableVideo ? 12 : undefined);
    const minCpuRamGb = config.minCpuRamGb ?? (request.hardware.enableVideo ? 48 : 16);

    let hasBwFilters = false;
    let hasCpuRamFilter = false;
    if (minInetDownMbps > floorInetDownMbps) {
      strictSearchQuery["inet_down"] = { gte: minInetDownMbps };
      hasBwFilters = true;
    }
    if (minInetUpMbps > floorInetUpMbps) {
      strictSearchQuery["inet_up"] = { gte: minInetUpMbps };
      hasBwFilters = true;
    }
    if (minPcieBwGbps !== undefined && minPcieBwGbps > 0) {
      strictSearchQuery["pcie_bw"] = { gte: minPcieBwGbps };
      hasBwFilters = true;
    }
    if (minCpuRamGb > 0) {
      strictSearchQuery["cpu_ram"] = { gte: minCpuRamGb * 1024 };
      relaxedBwSearchQuery["cpu_ram"] = { gte: minCpuRamGb * 1024 };
      hasCpuRamFilter = true;
    }

    const searchTiers: Array<Record<string, unknown>> = [strictSearchQuery];
    if (hasBwFilters && hasCpuRamFilter) {
      searchTiers.push(relaxedBwSearchQuery);
    }
    if (hasBwFilters || hasCpuRamFilter) {
      searchTiers.push(baseSearchQuery);
    }

    const searchBundles = Effect.fn("VastAiProvider.searchBundles")(function* (
      query: Record<string, unknown>,
    ) {
      const searchResp = yield* HttpClientRequest.post("/bundles/").pipe(
        HttpClientRequest.bodyJsonUnsafe(query),
        client.execute,
        Effect.mapError(
          (cause) =>
            new ProviderUnavailableError({
              provider: "vastai",
              message: `Vast.ai POST /bundles/ failed: ${cause.message}`,
              retryable: true,
              cause,
            }),
        ),
      );

      if (searchResp.status === 401 || searchResp.status === 403) {
        return yield* new ProviderUnavailableError({
          provider: "vastai",
          message: `Vast.ai authentication failed with HTTP ${searchResp.status}`,
          retryable: false,
        });
      }
      if (searchResp.status < 200 || searchResp.status >= 300) {
        return yield* new ProviderUnavailableError({
          provider: "vastai",
          message: `Vast.ai POST /bundles/ returned HTTP ${searchResp.status}`,
          retryable: searchResp.status === 429 || searchResp.status >= 500,
        });
      }

      const searchJson = yield* searchResp.json.pipe(
        Effect.mapError(
          (cause) =>
            new ProviderUnavailableError({
              provider: "vastai",
              message: `Invalid Vast.ai bundles JSON: ${cause.message}`,
              retryable: true,
              cause,
            }),
        ),
      );
      return yield* decodeVastSearch(searchJson).pipe(
        Effect.mapError(
          (cause) =>
            new ProviderUnavailableError({
              provider: "vastai",
              message: `Unexpected Vast.ai bundles schema: ${cause.message}`,
              retryable: false,
              cause,
            }),
        ),
      );
    });

    const envMap: Record<string, string> = {
      "-p 8000:8000": "1",
      ...request.env,
    };

    const triedOfferIds = new Set<number>();
    const failedMachineIds = new Set<number>();
    let anyOffersSeen = false;
    let lastMsg = "Failed to rent any Vast.ai offer.";

    for (const tierQuery of searchTiers) {
      const searchData = yield* searchBundles(tierQuery);
      if (searchData.offers.length > 0) {
        anyOffersSeen = true;
      }
      const rankedCandidates = searchData.offers
        .filter(
          (offer) =>
            !triedOfferIds.has(offer.id) &&
            (offer.machine_id == null || !failedMachineIds.has(offer.machine_id)),
        )
        .map((offer) => ({
          offer,
          score: scoreVastOffer(offer, request, config),
        }))
        .sort((a, b) => {
          if (Math.abs(b.score.total - a.score.total) > 1e-6) {
            return b.score.total - a.score.total;
          }
          const aDph = a.offer.dph_total ?? Number.POSITIVE_INFINITY;
          const bDph = b.offer.dph_total ?? Number.POSITIVE_INFINITY;
          if (aDph !== bDph) return aDph - bDph;
          return a.offer.id - b.offer.id;
        });

      for (const { offer, score } of rankedCandidates.slice(0, 5)) {
        if (offer.machine_id != null && failedMachineIds.has(offer.machine_id)) {
          continue;
        }
        triedOfferIds.add(offer.id);
        const createResp = yield* HttpClientRequest.put(`/asks/${offer.id}/`).pipe(
          HttpClientRequest.bodyJsonUnsafe({
            image: request.hardware.image,
            disk: request.hardware.diskGb,
            runtype: "args",
            label: `${METAMORPH_LABEL_PREFIX}${request.instanceId}`,
            cancel_unavail: true,
            env: envMap,
          }),
          client.execute,
          Effect.mapError(
            (cause) =>
              new ProviderUnavailableError({
                provider: "vastai",
                message: `Vast.ai PUT /asks/${offer.id}/ failed: ${cause.message}`,
                retryable: true,
                cause,
              }),
          ),
        );

        if (createResp.status === 400 || createResp.status === 404 || createResp.status === 409) {
          if (offer.machine_id != null) {
            failedMachineIds.add(offer.machine_id);
          }
          const text = yield* createResp.text.pipe(Effect.orElseSucceed(() => ""));
          lastMsg = `Vast.ai offer ${offer.id} unavailable (HTTP ${createResp.status}): ${text}`;
          continue;
        }

        if (createResp.status < 200 || createResp.status >= 300) {
          return yield* new ProviderUnavailableError({
            provider: "vastai",
            message: `Vast.ai PUT /asks/${offer.id}/ returned HTTP ${createResp.status}`,
            retryable: createResp.status === 429 || createResp.status >= 500,
          });
        }

        const createJson = yield* createResp.json.pipe(
          Effect.mapError(
            (cause) =>
              new ProviderUnavailableError({
                provider: "vastai",
                message: `Invalid Vast.ai create JSON: ${cause.message}`,
                retryable: true,
                cause,
              }),
          ),
        );
        const created = yield* decodeVastCreate(createJson).pipe(
          Effect.mapError(
            (cause) =>
              new ProviderUnavailableError({
                provider: "vastai",
                message: `Unexpected Vast.ai create response: ${cause.message}`,
                retryable: false,
                cause,
              }),
          ),
        );

        yield* Effect.logDebug(
          `Selected Vast.ai offer ${offer.id} (${offer.gpu_name ?? "unknown"}, $${score.effectiveDphUsd.toFixed(3)}/hr eff, score=${score.total.toFixed(3)} [cost=${score.cost.toFixed(2)}, net=${score.network.toFixed(2)}, compute=${score.compute.toFixed(2)}, rel=${score.reliability.toFixed(2)}, region=${score.region.toFixed(2)}])`,
        );

        const contractId = String(created.new_contract);
        const result: ProvisionedInstance = {
          provider: "vastai",
          providerInstanceId: contractId,
          gpuType: offer.gpu_name ?? "vastai-gpu",
          hourlyRateUsd: offer.dph_total ?? null,
          httpUrl: config.tlsProxyBaseUrl
            ? `${config.tlsProxyBaseUrl.replace(/\/+$/, "")}/${contractId}`
            : null,
          wsUrl: config.tlsProxyBaseUrl
            ? `${config.tlsProxyBaseUrl.replace(/\/+$/, "").replace(/^http(s?):\/\//i, "ws$1://")}/${contractId}/ws/session`
            : null,
          tlsSupported: Boolean(config.tlsProxyBaseUrl),
        };
        return result;
      }
    }

    return yield* new NoCapacityError({
      modality: request.modality,
      quality: request.quality,
      attemptedProviders: ["vastai"],
      message: anyOffersSeen
        ? lastMsg
        : `No Vast.ai offers found with >=${request.hardware.minVramGb}GB VRAM and CUDA >=${request.hardware.minCudaVersion}.`,
    });
  });

  const getStatus: GpuProvider["getStatus"] = Effect.fn("VastAiProvider.getStatus")(function* (
    providerInstanceId: string,
  ) {
    const resp = yield* client.get(`/instances/${encodeURIComponent(providerInstanceId)}/`).pipe(
      Effect.mapError(
        (cause) =>
          new ProviderUnavailableError({
            provider: "vastai",
            message: `Vast.ai GET /instances/${providerInstanceId}/ failed: ${cause.message}`,
            retryable: true,
            cause,
          }),
      ),
    );

    if (resp.status === 404) {
      return {
        status: "terminated" as const,
        httpUrl: null,
        wsUrl: null,
        tlsSupported: Boolean(config.tlsProxyBaseUrl),
        reason: "not_found",
      };
    }

    if (resp.status < 200 || resp.status >= 300) {
      return yield* new ProviderUnavailableError({
        provider: "vastai",
        message: `Vast.ai GET /instances/${providerInstanceId}/ returned HTTP ${resp.status}`,
        retryable: resp.status === 429 || resp.status >= 500,
      });
    }

    const json = yield* resp.json.pipe(
      Effect.mapError(
        (cause) =>
          new ProviderUnavailableError({
            provider: "vastai",
            message: `Invalid Vast.ai instance JSON: ${cause.message}`,
            retryable: true,
            cause,
          }),
      ),
    );
    const parsed = yield* decodeVastShow(json).pipe(
      Effect.mapError(
        (cause) =>
          new ProviderUnavailableError({
            provider: "vastai",
            message: `Unexpected Vast.ai instance schema: ${cause.message}`,
            retryable: false,
            cause,
          }),
      ),
    );
    const inst = "instances" in parsed ? parsed.instances : parsed;
    const status = mapVastStatus(inst.actual_status);
    const endpoints = extractVastEndpoints(inst, config.tlsProxyBaseUrl);

    return {
      status,
      httpUrl: status === "terminated" ? null : endpoints.httpUrl,
      wsUrl: status === "terminated" ? null : endpoints.wsUrl,
      tlsSupported: endpoints.tlsSupported,
      reason: inst.actual_status ?? undefined,
    };
  });

  const terminate: GpuProvider["terminate"] = Effect.fn("VastAiProvider.terminate")(function* (
    providerInstanceId: string,
  ) {
    const resp = yield* client.del(`/instances/${encodeURIComponent(providerInstanceId)}/`).pipe(
      Effect.mapError(
        (cause) =>
          new ProviderUnavailableError({
            provider: "vastai",
            message: `Vast.ai DELETE /instances/${providerInstanceId}/ failed: ${cause.message}`,
            retryable: true,
            cause,
          }),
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
    const resp = yield* client.get("/instances/").pipe(
      Effect.mapError(
        (cause) =>
          new ProviderUnavailableError({
            provider: "vastai",
            message: `Vast.ai GET /instances/ failed: ${cause.message}`,
            retryable: true,
            cause,
          }),
      ),
    );
    if (resp.status < 200 || resp.status >= 300) {
      return yield* new ProviderUnavailableError({
        provider: "vastai",
        message: `Vast.ai GET /instances/ returned HTTP ${resp.status}`,
        retryable: responseStatusMessage(resp.status),
      });
    }

    const json = yield* resp.json.pipe(
      Effect.mapError(
        (cause) =>
          new ProviderUnavailableError({
            provider: "vastai",
            message: `Invalid Vast.ai instances list JSON: ${cause.message}`,
            retryable: true,
            cause,
          }),
      ),
    );
    const parsed = yield* decodeVastList(json).pipe(
      Effect.mapError(
        (cause) =>
          new ProviderUnavailableError({
            provider: "vastai",
            message: `Unexpected Vast.ai instances list schema: ${cause.message}`,
            retryable: false,
            cause,
          }),
      ),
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

  const provider: GpuProvider = {
    name: "vastai",
    provision,
    getStatus,
    terminate,
    listManaged,
  };
  return provider;
});

const responseStatusMessage = (status: number): boolean => status === 429 || status >= 500;
