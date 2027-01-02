import { createServer } from "node:http";

import { NodeCrypto, NodeHttpServer } from "@effect/platform-node";
import { Config, Effect, Layer } from "effect";
import { FetchHttpClient, HttpRouter } from "effect/http";
import { HttpApiBuilder, HttpApiScalar } from "effect/http-api";

import { Api } from "./api/index.ts";
import { AuthMiddlewareLayer } from "./middleware/auth.ts";
import { OfflineColabManager, OfflineColabReconcilerLayer } from "./offline/index.ts";
import { ReconcilerLayer } from "./orchestrator/index.ts";
import {
  AssetRepository,
  DrizzleInstanceStoreLayer,
  DrizzleMachineTelemetryStoreLayer,
  DrizzleWarmPoolStoreLayer,
  OfflineColabRuntimeRepository,
  OfflineJobRepository,
  PersonaRepository,
  UsageRepository,
} from "./repositories/index.ts";
import { AssetContentRoute, AssetsHandlers } from "./routes/assets.ts";
import {
  LocalStorageObjectRoutes,
  OfflineJobsHandlers,
  OfflineWorkerRoutes,
} from "./routes/offline-jobs.ts";
import { PersonasHandlers } from "./routes/personas.ts";
import { SessionsHandlers } from "./routes/sessions/index.ts";
import { AccountHandlers, BetterAuthRoutes, SystemHandlers } from "./routes/system.ts";
import { UsageHandlers } from "./routes/usage.ts";
import { EngineWebhookRoute } from "./routes/webhooks.ts";
import { AudioProcessor } from "./services/audio-processor.ts";
import { Auth, TrustedOrigins } from "./services/auth.ts";
import { Database } from "./services/db.ts";
import { EngineTokenService } from "./services/engine-tokens.ts";
import { AppOrchestratorLayer } from "./services/orchestrator.ts";
import { ObjectStorage } from "./services/storage.ts";
import { TurnService } from "./services/turn.ts";

const docsEnabled =
  process.env["NODE_ENV"] !== "production" || process.env["ENABLE_API_DOCS"] === "true";

const ApiRoutes = HttpApiBuilder.layer(
  Api,
  docsEnabled ? { openapiPath: "/openapi.json" } : undefined,
).pipe(
  Layer.provide(SystemHandlers),
  Layer.provide(AccountHandlers),
  Layer.provide(AssetsHandlers),
  Layer.provide(OfflineJobsHandlers),
  Layer.provide(PersonasHandlers),
  Layer.provide(SessionsHandlers),
  Layer.provide(UsageHandlers),
  Layer.provide(AuthMiddlewareLayer),
);

const DocsRoute: Layer.Layer<never, never, HttpRouter.HttpRouter> = docsEnabled
  ? HttpApiScalar.layer(Api, {
      path: "/docs",
    })
  : Layer.empty;

/**
 * All application routes. Leaves service dependencies (`Auth`, `EngineTokenService`,
 * `TurnService`, `ObjectStorage`, repositories, and orchestrator) open so
 * production and tests can supply their own layers.
 */
export const AppRoutes = Layer.mergeAll(
  ApiRoutes,
  DocsRoute,
  BetterAuthRoutes,
  AssetContentRoute,
  LocalStorageObjectRoutes,
  OfflineWorkerRoutes,
  EngineWebhookRoute,
);

const CorsLayer = Layer.unwrap(
  Effect.gen(function* () {
    const allowedOrigins = yield* TrustedOrigins;
    return HttpRouter.cors({
      allowedOrigins,
      allowedMethods: ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
      allowedHeaders: ["Content-Type", "Authorization"],
      credentials: true,
    });
  }),
);

const CoreInfraLayer = Layer.mergeAll(NodeCrypto.layer, FetchHttpClient.layer, Database.layer);

const DomainServicesLayer = Layer.mergeAll(
  Auth.layer,
  AudioProcessor.layer,
  ObjectStorage.layer,
  EngineTokenService.layer,
  TurnService.layer,
  AssetRepository.layer,
  OfflineColabRuntimeRepository.layer,
  OfflineJobRepository.layer,
  PersonaRepository.layer,
  UsageRepository.layer,
  DrizzleInstanceStoreLayer,
  DrizzleMachineTelemetryStoreLayer,
  DrizzleWarmPoolStoreLayer,
).pipe(Layer.provideMerge(CoreInfraLayer));

const FullAppServicesLayer = Layer.mergeAll(AppOrchestratorLayer, OfflineColabManager.layer).pipe(
  Layer.provideMerge(DomainServicesLayer),
);

export const HttpServerLayer = HttpRouter.serve(Layer.merge(AppRoutes, CorsLayer)).pipe(
  Layer.provideMerge(ReconcilerLayer),
  Layer.provideMerge(OfflineColabReconcilerLayer),
  Layer.provide(FullAppServicesLayer),
  Layer.provide(
    Layer.unwrap(
      Effect.gen(function* () {
        const port = yield* Config.Int("PORT").pipe(Config.withDefault(3001));
        return NodeHttpServer.layer(createServer, { port });
      }),
    ),
  ),
);
