import type { ProviderName } from "@metamorph/shared";
import { Config, Effect, Layer, Option, Redacted } from "effect";

import {
  EngineClient,
  EngineOrchestrator,
  MachineTelemetryStore,
  OrchestratorConfig,
  OrchestratorEventBus,
  ProviderRegistry,
  makeLocalProvider,
  makeProviderRegistry,
  makeVastAiProvider,
  type CacheUrlResolver,
  type GpuProvider,
} from "../orchestrator/index.ts";
import { ObjectStorage } from "./storage.ts";

const parseCsv = (raw: string): ReadonlyArray<string> =>
  raw
    .split(",")
    .map((s) => s.trim().toLowerCase())
    .filter((s) => s !== "");

const cleanOption = (opt: Option.Option<string>): string | undefined => {
  if (Option.isNone(opt)) return undefined;
  const trimmed = opt.value.trim();
  return trimmed === "" ? undefined : trimmed;
};

const parseRegionList = (opt: Option.Option<string>): ReadonlyArray<string> | undefined => {
  const raw = cleanOption(opt);
  if (raw === undefined) return undefined;
  const lower = raw.toLowerCase();
  if (lower === "none" || lower === "all" || lower === "*") return [];
  const parsed = raw
    .split(",")
    .map((s) => s.trim().toUpperCase())
    .filter((s) => s.length === 2);
  return parsed.length > 0 ? parsed : undefined;
};

/** Builds the ordered `ProviderRegistry` from environment configuration. */
const AppProviderRegistryLayer = Layer.effect(
  ProviderRegistry,
  Effect.gen(function* () {
    const orderRaw = yield* Config.String("ORCHESTRATOR_PROVIDERS").pipe(
      Config.withDefault("vastai"),
    );
    const storage = yield* ObjectStorage;
    const telemetryOpt = yield* Effect.serviceOption(MachineTelemetryStore);
    const telemetry = Option.getOrUndefined(telemetryOpt);
    const resolveCacheUrl: CacheUrlResolver = (key, contentType) =>
      Effect.gen(function* () {
        const present = yield* storage.exists(key);
        if (present) {
          const downloadUrl = yield* storage.getSignedDownloadUrl({
            assetId: key,
            storageKey: key,
            expiresInSeconds: 3600,
          });
          return { downloadUrl };
        }
        const uploadUrl = yield* storage.getSignedUploadUrl({
          storageKey: key,
          contentType,
          expiresInSeconds: 3600,
        });
        return { uploadUrl };
      }).pipe(
        Effect.catch((err) =>
          Effect.logWarning(`S3 engine cache resolution skipped for '${key}': ${err.message}`).pipe(
            Effect.as({}),
          ),
        ),
      );

    const vastKeyOpt = yield* Config.option(Config.Redacted("VASTAI_API_KEY"));
    const vastBaseOpt = yield* Config.option(Config.String("VASTAI_API_URL"));
    const vastMaxPriceOpt = yield* Config.option(Config.Number("VASTAI_MAX_PRICE_PER_HR"));
    const vastMinInetDownOpt = yield* Config.option(Config.Number("VASTAI_MIN_INET_DOWN_MBPS"));
    const vastMinInetUpOpt = yield* Config.option(Config.Number("VASTAI_MIN_INET_UP_MBPS"));
    const vastMinDiskBwOpt = yield* Config.option(Config.Number("VASTAI_MIN_DISK_BW_MBPS"));
    const vastMaxInetDownCostOpt = yield* Config.option(
      Config.Number("VASTAI_MAX_INET_DOWN_COST_PER_GB"),
    );
    const vastMinPcieBwOpt = yield* Config.option(Config.Number("VASTAI_MIN_PCIE_BW_GBPS"));
    const vastMinCpuRamOpt = yield* Config.option(Config.Number("VASTAI_MIN_CPU_RAM_GB"));
    const vastMinComputeCapOpt = yield* Config.option(Config.Number("VASTAI_MIN_COMPUTE_CAP"));
    const vastExpectedSessionHoursOpt = yield* Config.option(
      Config.Number("VASTAI_EXPECTED_SESSION_HOURS"),
    );
    const vastPreferredRegionsOpt = yield* Config.option(Config.String("VASTAI_PREFERRED_REGIONS"));

    const localUvBinOpt = yield* Config.option(Config.String("LOCAL_ENGINE_UV_BIN"));
    const localCwdOpt = yield* Config.option(Config.String("LOCAL_ENGINE_CWD"));
    const localHostOpt = yield* Config.option(Config.String("LOCAL_ENGINE_HOST"));
    const localBackendOpt = yield* Config.option(Config.String("LOCAL_ENGINE_BACKEND"));

    const providers: Array<GpuProvider> = [];
    const seen = new Set<ProviderName>();

    for (const token of parseCsv(orderRaw)) {
      if (token === "local" && !seen.has("local")) {
        const backendRaw = cleanOption(localBackendOpt)?.toLowerCase();
        const backend = backendRaw === "gpu" ? "gpu" : "mock";
        const provider = yield* makeLocalProvider({
          uvBin: cleanOption(localUvBinOpt),
          cwd: cleanOption(localCwdOpt),
          host: cleanOption(localHostOpt),
          backend,
        });
        providers.push(provider);
        seen.add("local");
      } else if (token === "vastai" && !seen.has("vastai")) {
        if (Option.isSome(vastKeyOpt) && Redacted.value(vastKeyOpt.value).trim() !== "") {
          const provider = yield* makeVastAiProvider({
            apiKey: Redacted.value(vastKeyOpt.value).trim(),
            baseUrl: cleanOption(vastBaseOpt),
            maxPricePerHrUsd: Option.getOrUndefined(vastMaxPriceOpt),
            minInetDownMbps: Option.getOrUndefined(vastMinInetDownOpt),
            minInetUpMbps: Option.getOrUndefined(vastMinInetUpOpt),
            minDiskBwMBps: Option.getOrUndefined(vastMinDiskBwOpt),
            maxInetDownCostPerGb: Option.getOrUndefined(vastMaxInetDownCostOpt),
            minPcieBwGbps: Option.getOrUndefined(vastMinPcieBwOpt),
            minCpuRamGb: Option.getOrUndefined(vastMinCpuRamOpt),
            minComputeCap: Option.getOrUndefined(vastMinComputeCapOpt),
            expectedSessionHours: Option.getOrUndefined(vastExpectedSessionHoursOpt),
            preferredRegions: parseRegionList(vastPreferredRegionsOpt),
            resolveCacheUrl,
            telemetry,
          });
          providers.push(provider);
          seen.add("vastai");
        }
      }
    }

    return makeProviderRegistry(providers);
  }),
);

/** Composed orchestrator layer requiring `InstanceStore`, `HttpClient`, and `Mac`. */
export const AppOrchestratorLayer = EngineOrchestrator.layer.pipe(
  Layer.provideMerge(OrchestratorConfig.layer),
  Layer.provideMerge(AppProviderRegistryLayer),
  Layer.provideMerge(EngineClient.layer),
  Layer.provideMerge(OrchestratorEventBus.layer),
);
