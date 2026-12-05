import {
  EngineClient,
  EngineOrchestrator,
  OrchestratorConfig,
  OrchestratorEventBus,
  ProviderRegistry,
  makeLocalProvider,
  makeProviderRegistry,
  makeVastAiProvider,
  type GpuProvider,
} from "@metamorph/orchestrator";
import type { ProviderName } from "@metamorph/shared";
import { Config, Effect, Layer, Option, Redacted } from "effect";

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

/**
 * Wraps `OrchestratorConfig.layer` so `webhookBaseUrl`, `jwtJwksUrl`, and `jwtIssuer`
 * default from `API_PUBLIC_URL` / `BETTER_AUTH_URL` when unset.
 */
const AppOrchestratorConfigLayer = Layer.effect(
  OrchestratorConfig,
  Effect.gen(function* () {
    const base = yield* OrchestratorConfig;
    const apiPublicUrl = cleanOption(
      yield* Config.option(Config.String("API_PUBLIC_URL")),
    )?.replace(/\/+$/, "");
    const betterAuthUrl = cleanOption(
      yield* Config.option(Config.String("BETTER_AUTH_URL")),
    )?.replace(/\/+$/, "");
    const fallback = apiPublicUrl ?? betterAuthUrl;

    return OrchestratorConfig.of({
      ...base,
      webhookBaseUrl: base.webhookBaseUrl ?? fallback,
      jwtJwksUrl:
        base.jwtJwksUrl ?? (fallback ? `${fallback}/.well-known/engine-jwks.json` : undefined),
      jwtIssuer: base.jwtIssuer ?? betterAuthUrl ?? fallback,
    });
  }),
).pipe(Layer.provide(OrchestratorConfig.layer));

/** Builds the ordered `ProviderRegistry` from environment configuration. */
const AppProviderRegistryLayer = Layer.effect(
  ProviderRegistry,
  Effect.gen(function* () {
    const orderRaw = yield* Config.String("ORCHESTRATOR_PROVIDERS").pipe(
      Config.withDefault("vastai"),
    );

    const vastKeyOpt = yield* Config.option(Config.Redacted("VASTAI_API_KEY"));
    const vastBaseOpt = yield* Config.option(Config.String("VASTAI_API_URL"));
    const vastMaxPriceOpt = yield* Config.option(Config.Number("VASTAI_MAX_PRICE_PER_HR"));
    const vastMinInetDownOpt = yield* Config.option(Config.Number("VASTAI_MIN_INET_DOWN_MBPS"));
    const vastMinInetUpOpt = yield* Config.option(Config.Number("VASTAI_MIN_INET_UP_MBPS"));
    const vastMinPcieBwOpt = yield* Config.option(Config.Number("VASTAI_MIN_PCIE_BW_GBPS"));
    const vastMinCpuRamOpt = yield* Config.option(Config.Number("VASTAI_MIN_CPU_RAM_GB"));
    const vastMinComputeCapOpt = yield* Config.option(Config.Number("VASTAI_MIN_COMPUTE_CAP"));
    const vastTlsProxyOpt = yield* Config.option(Config.String("VASTAI_TLS_PROXY_BASE_URL"));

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
            minPcieBwGbps: Option.getOrUndefined(vastMinPcieBwOpt),
            minCpuRamGb: Option.getOrUndefined(vastMinCpuRamOpt),
            minComputeCap: Option.getOrUndefined(vastMinComputeCapOpt),
            tlsProxyBaseUrl: cleanOption(vastTlsProxyOpt),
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
  Layer.provideMerge(AppOrchestratorConfigLayer),
  Layer.provideMerge(AppProviderRegistryLayer),
  Layer.provideMerge(EngineClient.layer),
  Layer.provideMerge(OrchestratorEventBus.layer),
);
