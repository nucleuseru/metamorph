import { Config, Context, Effect, Layer, Option, Redacted } from "effect";

export interface OrchestratorConfigShape {
  readonly imageRepo: string;
  readonly imageTagVideo: string;
  readonly imageTagVoice: string;
  readonly startupTimeoutS: number;
  readonly readinessPollIntervalMs: number;
  readonly idleTimeoutS: number;
  readonly disconnectTimeoutS: number;
  readonly maxSessionDurationS: number;
  readonly reconcileIntervalS: number;
  readonly orphanGracePeriodS: number;
  readonly allowOverrides: boolean;
  readonly webhookBaseUrl: string | undefined;
  readonly jwtIssuer: string | undefined;
  readonly jwtJwksUrl: string | undefined;
  readonly allowedAssetHosts: string | undefined;
  readonly hfToken: string | undefined;
  readonly videoCompileMode: string | undefined;
  readonly prewarmSecret: string | undefined;
}

const cleanOpt = (opt: Option.Option<string>): string | undefined => {
  if (Option.isNone(opt)) return undefined;
  const trimmed = opt.value.trim();
  return trimmed === "" ? undefined : trimmed;
};

export const defaultOrchestratorConfig: OrchestratorConfigShape = {
  imageRepo: "metamorph-engine",
  imageTagVideo: "video",
  imageTagVoice: "voice",
  startupTimeoutS: 600,
  readinessPollIntervalMs: 2500,
  idleTimeoutS: 120,
  disconnectTimeoutS: 30,
  maxSessionDurationS: 7200,
  reconcileIntervalS: 30,
  orphanGracePeriodS: 90,
  allowOverrides: false,
  webhookBaseUrl: undefined,
  jwtIssuer: undefined,
  jwtJwksUrl: undefined,
  allowedAssetHosts: undefined,
  hfToken: undefined,
  videoCompileMode: undefined,
  prewarmSecret: undefined,
};

export class OrchestratorConfig extends Context.Service<
  OrchestratorConfig,
  OrchestratorConfigShape
>()("@metamorph/orchestrator/OrchestratorConfig") {
  static readonly layerFrom = (overrides: Partial<OrchestratorConfigShape>) =>
    Layer.succeed(
      OrchestratorConfig,
      OrchestratorConfig.of({
        ...defaultOrchestratorConfig,
        ...overrides,
      }),
    );

  static readonly layer = Layer.effect(
    OrchestratorConfig,
    Effect.gen(function* () {
      const imageRepo = yield* Config.String("ENGINE_IMAGE_REPO").pipe(
        Config.withDefault(defaultOrchestratorConfig.imageRepo),
      );
      const imageTagVideo = yield* Config.String("ENGINE_IMAGE_TAG_VIDEO").pipe(
        Config.withDefault(defaultOrchestratorConfig.imageTagVideo),
      );
      const imageTagVoice = yield* Config.String("ENGINE_IMAGE_TAG_VOICE").pipe(
        Config.withDefault(defaultOrchestratorConfig.imageTagVoice),
      );
      const startupTimeoutS = yield* Config.Int("ORCHESTRATOR_STARTUP_TIMEOUT_S").pipe(
        Config.withDefault(defaultOrchestratorConfig.startupTimeoutS),
      );
      const readinessPollIntervalMs = yield* Config.Int(
        "ORCHESTRATOR_READINESS_POLL_INTERVAL_MS",
      ).pipe(Config.withDefault(defaultOrchestratorConfig.readinessPollIntervalMs));
      const idleTimeoutS = yield* Config.Int("ENGINE_STARTUP_IDLE_TIMEOUT_S").pipe(
        Config.withDefault(defaultOrchestratorConfig.idleTimeoutS),
      );
      const disconnectTimeoutS = yield* Config.Int("ENGINE_DISCONNECT_TIMEOUT_S").pipe(
        Config.withDefault(defaultOrchestratorConfig.disconnectTimeoutS),
      );
      const maxSessionDurationS = yield* Config.Int("ORCHESTRATOR_MAX_SESSION_DURATION_S").pipe(
        Config.withDefault(defaultOrchestratorConfig.maxSessionDurationS),
      );
      const reconcileIntervalS = yield* Config.Int("ORCHESTRATOR_RECONCILE_INTERVAL_S").pipe(
        Config.withDefault(defaultOrchestratorConfig.reconcileIntervalS),
      );
      const orphanGracePeriodS = yield* Config.Int("ORCHESTRATOR_ORPHAN_GRACE_PERIOD_S").pipe(
        Config.withDefault(defaultOrchestratorConfig.orphanGracePeriodS),
      );
      const allowOverrides = yield* Config.Boolean("ORCHESTRATOR_ALLOW_OVERRIDES").pipe(
        Config.withDefault(defaultOrchestratorConfig.allowOverrides),
      );
      const webhookBaseUrlOpt = yield* Config.option(
        Config.String("ORCHESTRATOR_WEBHOOK_BASE_URL"),
      );
      const jwtIssuerOpt = yield* Config.option(Config.String("JWT_ISSUER"));
      const jwtJwksUrlOpt = yield* Config.option(Config.String("ENGINE_JWT_JWKS_URL"));
      const allowedAssetHostsOpt = yield* Config.option(
        Config.String("ENGINE_ALLOWED_ASSET_HOSTS"),
      );
      const hfTokenOpt = yield* Config.option(Config.Redacted("HF_TOKEN"));
      const videoCompileModeOpt = yield* Config.option(Config.String("ENGINE_VIDEO_COMPILE_MODE"));
      const prewarmSecretOpt = yield* Config.option(Config.Redacted("ENGINE_PREWARM_SECRET"));

      const webhookBaseUrl = cleanOpt(webhookBaseUrlOpt)?.replace(/\/+$/, "");

      const hfTokenRaw = Option.isSome(hfTokenOpt) ? Redacted.value(hfTokenOpt.value).trim() : "";
      const prewarmSecretRaw = Option.isSome(prewarmSecretOpt)
        ? Redacted.value(prewarmSecretOpt.value).trim()
        : "";

      return OrchestratorConfig.of({
        imageRepo,
        imageTagVideo,
        imageTagVoice,
        startupTimeoutS,
        readinessPollIntervalMs,
        idleTimeoutS,
        disconnectTimeoutS,
        maxSessionDurationS,
        reconcileIntervalS,
        orphanGracePeriodS,
        allowOverrides,
        webhookBaseUrl,
        jwtIssuer: cleanOpt(jwtIssuerOpt),
        jwtJwksUrl: cleanOpt(jwtJwksUrlOpt),
        allowedAssetHosts: cleanOpt(allowedAssetHostsOpt),
        hfToken: hfTokenRaw === "" ? undefined : hfTokenRaw,
        videoCompileMode: cleanOpt(videoCompileModeOpt),
        prewarmSecret: prewarmSecretRaw === "" ? undefined : prewarmSecretRaw,
      });
    }),
  );
}
