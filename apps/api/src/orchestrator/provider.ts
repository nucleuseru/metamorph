import type { Modality, ProviderName, QualityTier } from "@metamorph/shared";
import { Context, Effect, Layer, Schema } from "effect";
import type { HttpClientResponse } from "effect/http";

import { NoCapacityError, ProviderUnavailableError } from "./errors.ts";
import type { HardwareSpec } from "./sizing.ts";

export interface CacheUrlResolution {
  readonly downloadUrl?: string | undefined;
  readonly uploadUrl?: string | undefined;
}

export type CacheUrlResolver = (
  key: string,
  contentType: string,
) => Effect.Effect<CacheUrlResolution>;

/** Normalizes a GPU name (e.g. `"RTX PRO 6000 WS"`, `"H200"`) into a safe S3 key slug. */
export function normalizeGpuCacheSlug(gpuName: string): string {
  const slug = gpuName
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-|-$/g, "");
  return slug || "unknown";
}

/** Wraps HTTP transport failures into a retryable `ProviderUnavailableError`. */
export const mapProviderHttpError =
  (provider: ProviderName, label: string) =>
  (cause: { readonly message: string }): ProviderUnavailableError =>
    new ProviderUnavailableError({
      provider,
      message: `${label} failed: ${cause.message}`,
      retryable: true,
      cause,
    });

/** Validates a 2xx HTTP response and decodes its JSON body into `A`. */
export const decodeProviderJson = Effect.fnUntraced(function* <A>(
  provider: ProviderName,
  label: string,
  resp: HttpClientResponse.HttpClientResponse,
  decode: (input: unknown) => Effect.Effect<A, Schema.SchemaError>,
) {
  if (resp.status < 200 || resp.status >= 300) {
    const text = yield* resp.text.pipe(Effect.orElseSucceed(() => ""));
    return yield* new ProviderUnavailableError({
      provider,
      message: `${label} returned HTTP ${resp.status}${text ? `: ${text}` : ""}`,
      retryable: resp.status === 429 || resp.status >= 500,
    });
  }
  const json = yield* resp.json.pipe(
    Effect.mapError(
      (cause) =>
        new ProviderUnavailableError({
          provider,
          message: `Invalid ${label} JSON: ${cause.message}`,
          retryable: true,
          cause,
        }),
    ),
  );
  return yield* decode(json).pipe(
    Effect.mapError(
      (cause) =>
        new ProviderUnavailableError({
          provider,
          message: `Unexpected ${label} schema: ${cause.message}`,
          retryable: false,
          cause,
        }),
    ),
  );
});

export interface ProvisionRequest {
  readonly instanceId: string;
  readonly userId: string;
  readonly modalities: ReadonlyArray<Modality>;
  readonly quality: QualityTier;
  readonly hardware: HardwareSpec;
  readonly env: Readonly<Record<string, string>>;
  readonly preferredRegions?: ReadonlyArray<string> | undefined;
}

export interface ProvisionedInstance {
  readonly provider: ProviderName;
  readonly providerInstanceId: string;
  readonly providerMachineId?: string | null | undefined;
  readonly providerHostId?: string | null | undefined;
  readonly providerGeolocation?: string | null | undefined;
  readonly gpuType: string;
  readonly hourlyRateUsd: number | null;
  readonly httpUrl: string | null;
  readonly tlsSupported: boolean;
}

export interface ProviderInstanceStatus {
  readonly status: "provisioning" | "running" | "stopped" | "terminated" | "failed";
  readonly httpUrl: string | null;
  readonly tlsSupported: boolean;
  readonly reason?: string | undefined;
}

export interface ManagedProviderInstance {
  readonly provider: ProviderName;
  readonly providerInstanceId: string;
  readonly instanceId: string | null;
  readonly status: "provisioning" | "running" | "stopped" | "terminated" | "failed";
  readonly createdAtMs: number | null;
}

export interface StartInstanceResult {
  readonly started: boolean;
  readonly reason?: string | undefined;
}

export interface GpuProvider {
  readonly name: ProviderName;
  readonly provision: (
    request: ProvisionRequest,
  ) => Effect.Effect<ProvisionedInstance, NoCapacityError | ProviderUnavailableError>;
  readonly getStatus: (
    providerInstanceId: string,
  ) => Effect.Effect<ProviderInstanceStatus, ProviderUnavailableError>;
  /** Stops compute billing while keeping container disk intact for warm-pool reuse. */
  readonly stop?: (providerInstanceId: string) => Effect.Effect<void, ProviderUnavailableError>;
  /** Resumes a previously stopped warm-pool instance, returning `{ started: false }` if unavailable. */
  readonly start?: (
    providerInstanceId: string,
    options?: { readonly sessionId?: string | undefined },
  ) => Effect.Effect<StartInstanceResult, ProviderUnavailableError>;
  readonly terminate: (providerInstanceId: string) => Effect.Effect<void, ProviderUnavailableError>;
  readonly listManaged: Effect.Effect<
    ReadonlyArray<ManagedProviderInstance>,
    ProviderUnavailableError
  >;
}

export interface ProviderRegistryShape {
  readonly list: () => ReadonlyArray<GpuProvider>;
  readonly get: (name: ProviderName) => GpuProvider | undefined;
  readonly provisionWithFailover: (
    request: ProvisionRequest,
    preferredProvider?: ProviderName,
  ) => Effect.Effect<ProvisionedInstance, NoCapacityError | ProviderUnavailableError>;
}

export class ProviderRegistry extends Context.Service<ProviderRegistry, ProviderRegistryShape>()(
  "@metamorph/api/orchestrator/ProviderRegistry",
) {
  static readonly layerFrom = (providers: ReadonlyArray<GpuProvider>) =>
    Layer.succeed(ProviderRegistry, makeProviderRegistry(providers));
}

export function makeProviderRegistry(providers: ReadonlyArray<GpuProvider>): ProviderRegistryShape {
  const byName = new Map<ProviderName, GpuProvider>();
  for (const provider of providers) {
    byName.set(provider.name, provider);
  }

  return ProviderRegistry.of({
    list: () => providers,
    get: (name) => byName.get(name),
    provisionWithFailover: Effect.fn("ProviderRegistry.provisionWithFailover")(function* (
      request: ProvisionRequest,
      preferredProvider?: ProviderName,
    ) {
      if (preferredProvider !== undefined) {
        const provider = byName.get(preferredProvider);
        if (!provider) {
          return yield* new ProviderUnavailableError({
            provider: preferredProvider,
            message: `Requested GPU provider '${preferredProvider}' is not configured.`,
            retryable: false,
          });
        }
        return yield* provider.provision(request);
      }

      if (providers.length === 0) {
        return yield* new NoCapacityError({
          modality: request.hardware.enableVideo ? "video" : "voice",
          quality: request.quality,
          attemptedProviders: [],
          message: "No GPU providers are configured.",
        });
      }

      const attempted: Array<string> = [];
      let lastFailure: NoCapacityError | ProviderUnavailableError | undefined;

      for (const provider of providers) {
        attempted.push(provider.name);
        const attempt = yield* Effect.result(provider.provision(request));
        if (attempt._tag === "Success") {
          return attempt.success;
        }
        const err = attempt.failure;
        lastFailure = err;
        if (err._tag === "ProviderUnavailableError" && !err.retryable) {
          yield* Effect.logWarning(
            `Provider '${provider.name}' failed non-retryably; failing over if another provider exists`,
            err.message,
          );
        }
      }

      return yield* new NoCapacityError({
        modality: request.hardware.enableVideo ? "video" : "voice",
        quality: request.quality,
        attemptedProviders: attempted,
        message:
          lastFailure?.message ??
          `No GPU capacity available across providers: ${attempted.join(", ")}`,
      });
    }),
  });
}
