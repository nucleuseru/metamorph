import { Clock, Effect, Schema } from "effect";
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
import { EMPTY_MACHINE_TELEMETRY_SNAPSHOT, type MachineTelemetryStoreShape } from "../telemetry.ts";
import {
  DEFAULT_EXPECTED_SESSION_HOURS,
  VastOffer,
  extractVastCountryCode,
  normalizeCompileCacheTag,
  scoreVastOffer,
  type VastOfferInfo,
} from "./vastai-scoring.ts";

export { extractVastCountryCode, scoreVastOffer, type VastOfferInfo };

export interface VastAiConfig {
  readonly apiKey: string;
  readonly baseUrl?: string | undefined;
  readonly maxPricePerHrUsd?: number | undefined;
  readonly minInetDownMbps?: number | undefined;
  readonly minInetUpMbps?: number | undefined;
  readonly minDiskBwMBps?: number | undefined;
  readonly maxInetDownCostPerGb?: number | undefined;
  readonly minPcieBwGbps?: number | undefined;
  readonly minCpuRamGb?: number | undefined;
  readonly minComputeCap?: number | undefined;
  readonly expectedSessionHours?: number | undefined;
  readonly preferredRegions?: ReadonlyArray<string> | undefined;
  readonly resolveCacheUrl?: CacheUrlResolver | undefined;
  readonly telemetry?: MachineTelemetryStoreShape | undefined;
}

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
const COMPILE_CACHE_SCHEMA_VERSION = "v1";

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
    return { httpUrl: null };
  }
  const hostPort = String(portEntry.HostPort);
  return {
    httpUrl: `http://${ip}:${hostPort}`,
  };
};

const extractInstanceIdFromLabel = (label: string | null | undefined): string | null => {
  if (!label || !label.startsWith(METAMORPH_LABEL_PREFIX)) return null;
  const suffix = label.slice(METAMORPH_LABEL_PREFIX.length).trim();
  return suffix === "" ? null : suffix;
};

const MAX_CACHED_MACHINES_PER_IMAGE = 32;

/** Builds a Vast.ai REST v0 `GpuProvider` using the provided Effect `HttpClient`. */
export const makeVastAiProvider = Effect.fn("makeVastAiProvider")(function* (config: VastAiConfig) {
  const baseUrl = (config.baseUrl ?? "https://console.vast.ai/api/v0").replace(/\/+$/, "");
  const expectedSessionHours = Math.max(
    0.1,
    config.expectedSessionHours ?? DEFAULT_EXPECTED_SESSION_HOURS,
  );
  const preferredRegionList = (config.preferredRegions ?? [])
    .map((code) => code.trim().toUpperCase())
    .filter((code) => code.length === 2);
  const preferredRegionSet = new Set(preferredRegionList);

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
    const enableVideo = request.hardware.enableVideo;
    const minDurationS = Math.max(3600, Math.round(expectedSessionHours * 3600));

    const baseSearchQuery: Record<string, unknown> = {
      limit: 256,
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
      duration: { gte: minDurationS },
      verified: { eq: true },
    };
    const minComputeCap = config.minComputeCap ?? request.hardware.minComputeCap;
    if (minComputeCap > 0) {
      baseSearchQuery["compute_cap"] = { gte: minComputeCap };
    }
    if (request.hardware.gpuNames && request.hardware.gpuNames.length > 0) {
      baseSearchQuery["gpu_name"] = { in: [...request.hardware.gpuNames] };
    } else if (request.hardware.gpuName) {
      baseSearchQuery["gpu_name"] = { eq: request.hardware.gpuName };
    }
    if (config.maxPricePerHrUsd !== undefined) {
      baseSearchQuery["dph_total"] = { lte: config.maxPricePerHrUsd };
    }

    const minInetDownMbps = config.minInetDownMbps ?? (enableVideo ? 2000 : 1000);
    const defaultFloorDown = enableVideo ? 500 : 200;
    const floorInetDownMbps = minInetDownMbps > 0 ? Math.min(minInetDownMbps, defaultFloorDown) : 0;

    const minInetUpMbps = config.minInetUpMbps ?? (enableVideo ? 150 : 50);
    const defaultFloorUp = enableVideo ? 100 : 25;
    const floorInetUpMbps = minInetUpMbps > 0 ? Math.min(minInetUpMbps, defaultFloorUp) : 0;

    const minDiskBwMBps = config.minDiskBwMBps ?? (enableVideo ? 1500 : 1000);
    const defaultFloorDiskBw = enableVideo ? 500 : 400;
    const floorDiskBwMBps = minDiskBwMBps > 0 ? Math.min(minDiskBwMBps, defaultFloorDiskBw) : 0;

    const maxInetDownCostPerGb = config.maxInetDownCostPerGb ?? (enableVideo ? 0.005 : 0.01);

    if (floorInetDownMbps > 0) baseSearchQuery["inet_down"] = { gte: floorInetDownMbps };
    if (floorInetUpMbps > 0) baseSearchQuery["inet_up"] = { gte: floorInetUpMbps };
    if (floorDiskBwMBps > 0) baseSearchQuery["disk_bw"] = { gte: floorDiskBwMBps };

    const strictQuery: Record<string, unknown> = { ...baseSearchQuery };
    const relaxedBwQuery: Record<string, unknown> = { ...baseSearchQuery };
    const minPcieBwGbps = config.minPcieBwGbps ?? (enableVideo ? 16 : undefined);
    const minCpuRamGb = config.minCpuRamGb ?? (enableVideo ? 48 : 16);
    const maxVramGb = request.hardware.maxVramGb;

    let hasStrictIoFilters = false;
    let hasCpuRamFilter = false;
    let hasMaxVramFilter = false;
    if (minInetDownMbps > floorInetDownMbps) {
      strictQuery["inet_down"] = { gte: minInetDownMbps };
      hasStrictIoFilters = true;
    }
    if (minInetUpMbps > floorInetUpMbps) {
      strictQuery["inet_up"] = { gte: minInetUpMbps };
      hasStrictIoFilters = true;
    }
    if (minDiskBwMBps > floorDiskBwMBps) {
      strictQuery["disk_bw"] = { gte: minDiskBwMBps };
      hasStrictIoFilters = true;
    }
    if (maxInetDownCostPerGb !== undefined && maxInetDownCostPerGb >= 0) {
      strictQuery["inet_down_cost"] = { lte: maxInetDownCostPerGb };
      hasStrictIoFilters = true;
    }
    if (minPcieBwGbps !== undefined && minPcieBwGbps > 0) {
      strictQuery["pcie_bw"] = { gte: minPcieBwGbps };
      hasStrictIoFilters = true;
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

    // Build deduplicated search tiers: per-request or static preferred-region tiers first
    // (when provided), then global search fallback (strict -> relaxed I/O -> base floors).
    const requestPreferredRegionList = (request.preferredRegions ?? [])
      .map((code) => code.trim().toUpperCase())
      .filter((code) => /^[A-Z]{2}$/.test(code) && code !== "XX" && code !== "T1" && code !== "ZZ");
    const effectivePreferredRegionList =
      requestPreferredRegionList.length > 0
        ? [...new Set(requestPreferredRegionList)]
        : preferredRegionList;
    const effectivePreferredRegionSet =
      requestPreferredRegionList.length > 0
        ? new Set(effectivePreferredRegionList)
        : preferredRegionSet;

    const searchTiers: Array<Record<string, unknown>> = [];
    const seenTierKeys = new Set<string>();
    const addTier = (query: Record<string, unknown>): void => {
      const key = JSON.stringify(query);
      if (!seenTierKeys.has(key)) {
        seenTierKeys.add(key);
        searchTiers.push(query);
      }
    };

    if (effectivePreferredRegionList.length > 0) {
      const regionFilter = { in: effectivePreferredRegionList };
      addTier({ ...strictQuery, geolocation: regionFilter });
      if (hasStrictIoFilters) {
        addTier({ ...relaxedBwQuery, geolocation: regionFilter });
      }
    }
    addTier(strictQuery);
    if (hasStrictIoFilters && (hasCpuRamFilter || hasMaxVramFilter)) {
      addTier(relaxedBwQuery);
    }
    if (hasStrictIoFilters || hasCpuRamFilter || hasMaxVramFilter) {
      addTier(baseSearchQuery);
    }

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

    const telemetrySnapshot = config.telemetry
      ? yield* config.telemetry
          .getSnapshot("vastai", request.hardware.image)
          .pipe(
            Effect.catch((err) =>
              Effect.logWarning(
                `Vast.ai telemetry snapshot lookup failed; continuing with static scoring: ${err.message}`,
              ).pipe(Effect.as(EMPTY_MACHINE_TELEMETRY_SNAPSHOT)),
            ),
          )
      : EMPTY_MACHINE_TELEMETRY_SNAPSHOT;

    let cachedMachineIds: ReadonlySet<number> | undefined;
    if (config.telemetry) {
      const confirmed = new Set<number>();
      for (const rawId of telemetrySnapshot.cachedMachineIds) {
        const parsed = Number(rawId);
        if (Number.isInteger(parsed)) confirmed.add(parsed);
      }
      if (confirmed.size > 0) cachedMachineIds = confirmed;
    } else {
      cachedMachineIds = cachedMachinesByImage.get(request.hardware.image);
    }

    const nowMs = yield* Clock.currentTimeMillis;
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
        .map((offer) => ({
          offer,
          score: scoreVastOffer(offer, request, {
            cachedMachineIds,
            expectedSessionHours,
            preferredRegions: effectivePreferredRegionSet,
            machineStats:
              offer.machine_id != null
                ? telemetrySnapshot.byMachineId.get(String(offer.machine_id))
                : undefined,
            hostReputation:
              offer.host_id != null
                ? telemetrySnapshot.byHostId.get(String(offer.host_id))
                : undefined,
            nowMs,
          }),
        }))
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
        if (enableVideo && config.resolveCacheUrl && !offerEnv["ENGINE_VIDEO_COMPILE_CACHE_URL"]) {
          const tagSlug = normalizeCompileCacheTag(request.hardware.image);
          const gpuSlug = normalizeGpuCacheSlug(offer.gpu_name ?? "unknown");
          const resSlug = `${request.hardware.videoWidth}x${request.hardware.videoHeight}`;
          const compileRes = yield* config.resolveCacheUrl(
            `engine-cache/compile/${COMPILE_CACHE_SCHEMA_VERSION}-${tagSlug}-${gpuSlug}-${resSlug}.tar.zst`,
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

        if (!config.telemetry && offer.machine_id != null) {
          recordCachedMachine(request.hardware.image, offer.machine_id);
        }

        yield* Effect.logDebug(
          `Selected Vast.ai offer ${offer.id} (${offer.gpu_name ?? "unknown"}, geo=${offer.geolocation ?? "unknown"}, machine=${offer.machine_id ?? "unknown"}, host=${offer.host_id ?? "unknown"}, cached=${score.cached}, telMult=${score.telemetryMult.toFixed(2)}, estStartup=${Math.round(score.estimatedStartupS)}s [pull=${Math.round(score.imagePullS)}s, model=${Math.round(score.modelDownloadS)}s], est${expectedSessionHours}h=$${score.estimatedSessionCostUsd.toFixed(3)}, score=${score.total.toFixed(3)})`,
        );

        return {
          provider: "vastai",
          providerInstanceId: String(created.new_contract),
          providerMachineId: offer.machine_id != null ? String(offer.machine_id) : null,
          providerHostId: offer.host_id != null ? String(offer.host_id) : null,
          providerGeolocation: offer.geolocation ?? null,
          gpuType: offer.gpu_name ?? "vastai-gpu",
          hourlyRateUsd: offer.dph_total ?? null,
          httpUrl: null,
          tlsSupported: false,
        } satisfies ProvisionedInstance;
      }
    }

    return yield* new NoCapacityError({
      modality: request.hardware.enableVideo ? "video" : "voice",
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
      tlsSupported: false,
      reason: inst.actual_status ?? undefined,
    };
  });

  const stop: NonNullable<GpuProvider["stop"]> = Effect.fn("VastAiProvider.stop")(function* (
    providerInstanceId: string,
  ) {
    const resp = yield* HttpClientRequest.put(
      `/instances/${encodeURIComponent(providerInstanceId)}/`,
    ).pipe(
      HttpClientRequest.bodyJsonUnsafe({ state: "stopped" }),
      client.execute,
      Effect.mapError(
        mapProviderHttpError("vastai", `Vast.ai PUT /instances/${providerInstanceId}/ (stop)`),
      ),
    );
    if (resp.status === 404 || (resp.status >= 200 && resp.status < 300)) {
      return;
    }
    const text = yield* resp.text.pipe(Effect.orElseSucceed(() => ""));
    return yield* new ProviderUnavailableError({
      provider: "vastai",
      message: `Vast.ai stop /instances/${providerInstanceId}/ returned HTTP ${resp.status}${text ? `: ${text}` : ""}`,
      retryable: resp.status === 429 || resp.status >= 500,
    });
  });

  const start: NonNullable<GpuProvider["start"]> = Effect.fn("VastAiProvider.start")(function* (
    providerInstanceId: string,
    options?: { readonly sessionId?: string | undefined },
  ) {
    const payload: Record<string, unknown> = { state: "running" };
    if (options?.sessionId) {
      payload["label"] = `${METAMORPH_LABEL_PREFIX}${options.sessionId}`;
    }
    const resp = yield* HttpClientRequest.put(
      `/instances/${encodeURIComponent(providerInstanceId)}/`,
    ).pipe(
      HttpClientRequest.bodyJsonUnsafe(payload),
      client.execute,
      Effect.mapError(
        mapProviderHttpError("vastai", `Vast.ai PUT /instances/${providerInstanceId}/ (start)`),
      ),
    );
    if (resp.status === 400 || resp.status === 404 || resp.status === 409) {
      const text = yield* resp.text.pipe(Effect.orElseSucceed(() => ""));
      return {
        started: false,
        reason: `HTTP ${resp.status}${text ? `: ${text}` : ""}`,
      };
    }
    if (resp.status < 200 || resp.status >= 300) {
      const text = yield* resp.text.pipe(Effect.orElseSucceed(() => ""));
      return yield* new ProviderUnavailableError({
        provider: "vastai",
        message: `Vast.ai start /instances/${providerInstanceId}/ returned HTTP ${resp.status}${text ? `: ${text}` : ""}`,
        retryable: resp.status === 429 || resp.status >= 500,
      });
    }
    const json = yield* resp.json.pipe(Effect.orElseSucceed(() => null));
    if (
      typeof json === "object" &&
      json !== null &&
      "success" in json &&
      (json as { success?: unknown }).success === false
    ) {
      const msg =
        "msg" in json && typeof (json as { msg?: unknown }).msg === "string"
          ? (json as { msg: string }).msg
          : "start_rejected";
      return { started: false, reason: msg };
    }
    return { started: true };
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
    stop,
    start,
    terminate,
    listManaged,
  } satisfies GpuProvider;
});
