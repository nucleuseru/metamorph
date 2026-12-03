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
  /** Maximum internet ingress/egress cost in USD per TB (default: 5). */
  readonly maxInetCostPerTbUsd?: number | undefined;
  /** Minimum PCIe bandwidth in GB/s (defaults: 12 video, unset voice). */
  readonly minPcieBwGbps?: number | undefined;
  /** Minimum host system RAM in GiB (defaults: 48 video, 16 voice). */
  readonly minCpuRamGb?: number | undefined;
  /** Minimum CUDA compute capability * 100 (default: 800 for Ampere sm_80+, required by PyTorch cu128 and native BF16). */
  readonly minComputeCap?: number | undefined;
  /** Optional HTTPS/WSS reverse proxy base URL if Vast instances sit behind a TLS gateway. */
  readonly tlsProxyBaseUrl?: string | undefined;
}

const VastOffer = Schema.Struct({
  id: Schema.Int,
  gpu_name: Schema.optionalKey(Schema.String),
  gpu_ram: Schema.optionalKey(Schema.Finite),
  dph_total: Schema.optionalKey(Schema.Finite),
  inet_down_cost: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  inet_up_cost: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  inet_down: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  reliability: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
});

export interface EstimateOfferSessionCostOptions {
  readonly enableVideo: boolean;
  readonly expectedSessionHours?: number | undefined;
}

/** Estimates total session cost in USD including compute during image/model download and internet transfer fees. */
export function estimateOfferSessionCostUsd(
  offer: {
    readonly dph_total?: number | null | undefined;
    readonly inet_down_cost?: number | null | undefined;
    readonly inet_up_cost?: number | null | undefined;
    readonly inet_down?: number | null | undefined;
  },
  opts: EstimateOfferSessionCostOptions,
): number {
  const expectedSessionHours = opts.expectedSessionHours ?? 0.5;
  const estDownloadGb = opts.enableVideo ? 40 : 4;
  const estUploadGb = opts.enableVideo ? 3 : 0.2;
  const dph = offer.dph_total ?? Number.POSITIVE_INFINITY;
  if (!Number.isFinite(dph)) {
    return Number.POSITIVE_INFINITY;
  }
  const downCostPerGb = Math.max(0, offer.inet_down_cost ?? 0);
  const upCostPerGb = Math.max(0, offer.inet_up_cost ?? 0);
  const estDownloadHours =
    offer.inet_down != null && offer.inet_down > 0
      ? (estDownloadGb * 8000) / offer.inet_down / 3600
      : 0;

  return (
    dph * (expectedSessionHours + estDownloadHours) +
    downCostPerGb * estDownloadGb +
    upCostPerGb * estUploadGb
  );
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
    const baseSearchQuery: Record<string, unknown> = {
      limit: 20,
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
    const minComputeCap = config.minComputeCap ?? 800;
    if (minComputeCap > 0) {
      baseSearchQuery["compute_cap"] = { gte: minComputeCap };
    }
    if (request.hardware.gpuName) {
      baseSearchQuery["gpu_name"] = { eq: request.hardware.gpuName };
    } else if (request.hardware.allowedGpuNames && request.hardware.allowedGpuNames.length > 0) {
      baseSearchQuery["gpu_name"] = { in: [...request.hardware.allowedGpuNames] };
    }
    if (config.verifiedOnly ?? true) {
      baseSearchQuery["verified"] = { eq: true };
    }
    if (config.maxPricePerHrUsd !== undefined) {
      baseSearchQuery["dph_total"] = { lte: config.maxPricePerHrUsd };
    }

    const maxInetCostPerTbUsd = config.maxInetCostPerTbUsd ?? 5;
    if (maxInetCostPerTbUsd >= 0) {
      const maxInetCostPerGb = maxInetCostPerTbUsd / 1000;
      baseSearchQuery["inet_down_cost"] = { lte: maxInetCostPerGb };
      baseSearchQuery["inet_up_cost"] = { lte: maxInetCostPerGb };
    }

    const strictSearchQuery: Record<string, unknown> = { ...baseSearchQuery };
    const relaxedPcieSearchQuery: Record<string, unknown> = { ...baseSearchQuery };
    const minPcieBwGbps = config.minPcieBwGbps ?? (request.hardware.enableVideo ? 12 : undefined);
    const minCpuRamGb = config.minCpuRamGb ?? (request.hardware.enableVideo ? 48 : 16);

    const hasPcieFilter = minPcieBwGbps !== undefined && minPcieBwGbps > 0;
    const hasCpuRamFilter = minCpuRamGb > 0;
    if (hasPcieFilter) {
      strictSearchQuery["pcie_bw"] = { gte: minPcieBwGbps };
    }
    if (hasCpuRamFilter) {
      strictSearchQuery["cpu_ram"] = { gte: minCpuRamGb * 1024 };
      relaxedPcieSearchQuery["cpu_ram"] = { gte: minCpuRamGb * 1024 };
    }

    const searchTiers: Array<Record<string, unknown>> = [strictSearchQuery];
    if (hasPcieFilter && hasCpuRamFilter) {
      searchTiers.push(relaxedPcieSearchQuery);
    }
    if (hasPcieFilter || hasCpuRamFilter) {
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
    let anyOffersSeen = false;
    let lastMsg = "Failed to rent any Vast.ai offer.";

    for (const tierQuery of searchTiers) {
      const searchData = yield* searchBundles(tierQuery);
      if (searchData.offers.length > 0) {
        anyOffersSeen = true;
      }
      const candidates = searchData.offers
        .filter((offer) => !triedOfferIds.has(offer.id))
        .sort((a, b) => {
          const costDiff =
            estimateOfferSessionCostUsd(a, { enableVideo: request.hardware.enableVideo }) -
            estimateOfferSessionCostUsd(b, { enableVideo: request.hardware.enableVideo });
          if (costDiff !== 0) return costDiff;
          const relDiff = (b.reliability ?? 0) - (a.reliability ?? 0);
          if (relDiff !== 0) return relDiff;
          return (
            (a.dph_total ?? Number.POSITIVE_INFINITY) - (b.dph_total ?? Number.POSITIVE_INFINITY)
          );
        });
      for (const offer of candidates.slice(0, 3)) {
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
      modalities: [...request.modalities],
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
