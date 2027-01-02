# API Server (`apps/api`)

`@metamorph/api` is the Effect v4 TypeScript HTTP API and WebRTC signaling server in `apps/api`. It coordinates authentication, reference media assets, saved personas, ephemeral `coturn` TURN credentials, and on-demand GPU engine orchestration via [`apps/api/src/orchestrator`](../apps/api/src/orchestrator) and [`@metamorph/shared`](../packages/shared-ts).

## Stack & Effect v4 Conventions

- **Runtime**: Node.js (`>=22.19`, runs TypeScript natively via `node --watch src/index.ts` in dev)
- **Framework**: Effect `4.1.5` + `@effect/platform-node` `4.1.5`
- **v4 Module Layout**:
  - Core primitives (`Effect`, `Layer`, `Context`, `Config`, `Schema`, `PubSub`): `"effect"`
  - HTTP routing, multipart & client (`HttpRouter`, `HttpServerResponse`, `HttpClient`, `Multipart`): `"effect/http"`
  - Schema-first HTTP APIs & SSE (`HttpApi`, `HttpApiGroup`, `HttpApiEndpoint`, `HttpApiBuilder`, `HttpApiSchema`, `HttpApiScalar`, `OpenApi`): `"effect/http-api"`
  - JOSE / Cryptography (`Jwk`, `Jwt`, `Mac`, `Signature`): `"effect/jose"`, `"effect/crypto"`
- **Workspace Packages**: `@metamorph/shared` (`packages/shared-ts`).
- **TypeScript**: `apps/api/tsconfig.json` extends `../../tsconfig.base.json` with `rewriteRelativeImportExtensions: true` so `.ts` relative imports work in both native Node execution and `tsc -p tsconfig.build.json` builds.

## Endpoints

### System & Auth

- `GET /health` — Health check returning `{ "status": "ok" }`
- `GET /.well-known/engine-jwks.json` — Public Ed25519 JWKS used by `engine-py` instances to verify instance-scoped session tokens
- `GET /me` — Current user (`id`, `email`, `name`, `emailVerified`, `image`); requires a Better Auth session (cookie) and returns `401` otherwise
- `ALL /api/auth/*` — [Better Auth](https://better-auth.com) handler:
  - Google: `POST /api/auth/sign-in/social` with `{ "provider": "google" }` (callback `/api/auth/callback/google`)
- `GET /openapi.json` — Generated OpenAPI specification (enabled in dev, or in production when `ENABLE_API_DOCS=true`)
- `GET /docs` — Scalar API documentation UI (enabled in dev, or in production when `ENABLE_API_DOCS=true`)

### Reference Assets (`/assets`, Authenticated)

- `POST /assets` — Direct multipart upload (`kind`: `"ref_image"` | `"ref_audio"`, optional `name`, `file`). Validates MIME types (`jpeg`/`png`/`webp` <= 15 MiB, `wav`/`mp3`/`flac`/`ogg`/`m4a`/`webm` <= 25 MiB), converts `ref_audio` to `22.05 kHz` mono PCM16 WAV via FFmpeg (without modifying audio content), and stores in S3 `ObjectStorage`.
- `GET /assets?kind=` — List user assets with short-lived signed download URLs.
- `GET /assets/:id` — Fetch single asset metadata and signed download URL.
- `DELETE /assets/:id` — Delete asset metadata and stored object.

### Personas / Presets (`/personas`, Authenticated)

- `POST /personas` — Create a reusable persona (`name`, `modalities`, `prompt`, `refImageAssetId`, `refAudioAssetId`).
- `GET /personas` — List user personas with batch-hydrated signed asset URLs.
- `GET /personas/:id` — Get single persona.
- `PATCH /personas/:id` — Update persona fields/assets.
- `DELETE /personas/:id` — Delete persona.

### Real-Time Sessions & Engine Control (`/sessions`, Authenticated)

- `POST /sessions` — Provision on-demand dedicated GPU/local engine instances (1 active session per user; `409` on conflict). Accepts `modalities` (`["voice"]`, `["video"]`, or `["voice", "video"]`), optional `orientation` (`"landscape"` `1248x720@16` | `"portrait"` `720x1248@16` on RTX PRO 6000), optional `personaId`, reference assets/URLs, and initial config. Returns session metadata, `connection` info (`mode`: `"webrtc"`, `signalingUrl`, `httpUrl`, `iceServers`, `iceServersExpiresAt`, `token`, `tokenExpiresAt`), and `initialConfig`.
- `GET /sessions?includeEnded=&limit=` — List user sessions.
- `GET /sessions/active?includeCredentials=` — Get the current active session (`null` if none); pass `includeCredentials=false` for lightweight status checks that skip JWT/TURN/S3 signing.
- `GET /sessions/:id` — Get session details and fresh connection token + client ICE servers.
- `POST /sessions/:id/token` — Mint a fresh instance-scoped EdDSA JWT (`sub`, `aud: instanceId`, `iss`, `modalities`, `exp`) for refreshing `auth_refresh` over the WebRTC DataChannel.
- `GET /sessions/:id/status` — Proxy live `GET /session/status` telemetry from the running GPU engine.
- `PATCH /sessions/:id/config` — Hot-swap prompt, persona (`personaId`), asset IDs/URLs/base64, or video/audio parameters on the active engine via `POST /session/config` (and broadcast `session_config_updated` over SSE).
- `DELETE /sessions/:id` — Stop the session, call best-effort engine `/session/shutdown`, terminate the GPU provider instance, and finalize usage/cost metrics.
- `GET /sessions/:id/events` — Server-Sent Events (`text/event-stream`) streaming initial state snapshot and live updates (`session_status`, `session_ready`, `session_config_updated`, `session_stopped`, `session_failed`).
- `POST /sessions/:id/webrtc/offer` — Resolve optional persona/asset IDs in `config`, mint ephemeral engine-role `coturn` TURN credentials via [`TurnService`](../apps/api/src/services/turn.ts), and forward the browser SDP offer to `POST /webrtc/offer` on the engine (`201` with answer SDP + `peer_id`).
- `POST /sessions/:id/webrtc/ice` — Forward a trickled browser ICE candidate to `POST /webrtc/ice` on the engine.
- `POST /sessions/:id/webrtc/ice-restart` — Mint fresh engine-role TURN credentials and proxy an in-place ICE restart SDP offer to `POST /webrtc/ice-restart` on the engine.
- `DELETE /sessions/:id/webrtc/:peerId` — Forward peer teardown to `DELETE /webrtc/sessions/:peerId` on the engine.
- `POST /sessions/:id/webrtc/ice-servers` — Mint fresh ephemeral client-role STUN/TURN `iceServers` for ICE restarts and reconnects.

### Usage & Engine Webhooks

- `GET /usage/summary` — Aggregate active/completed session counts, active seconds, and estimated GPU cost broken down by provider and modality.
- `POST /internal/webhooks/engine/:instanceId` — Internal endpoint verifying `X-Metamorph-Signature: sha256=<hex>` HMAC signatures on raw JSON events (`ready`, `connected`, `disconnected`, `shutting_down`) emitted by `apps/engine-py`.

### Offline Video & Voice Jobs (`/offline-jobs`, Scale-to-Zero Colab T4 Orchestration)

- `POST /offline-jobs` — Create an offline video editing job (`mode`: `"video_and_voice"` | `"video_only"` | `"voice_only"`, optional `personaId`, `prompt`, `sourceFilename`, `sourceMimeType`, `sourceByteSize`) and return a presigned S3 PUT URL for direct browser video upload.
- `POST /offline-jobs/:id/enqueue` — Confirm S3 upload completion, transition the job from `uploading` to `queued`, and immediately wake [`OfflineColabManager`](../apps/api/src/offline/colab-manager.ts) to spin up a Colab T4 runtime via Google's Colab REST + Jupyter Kernel WebSocket API if none is active.
- `GET /offline-jobs` / `GET /offline-jobs/:id` — List or fetch user jobs with live stage/chunk progress, presigned output MP4 URLs, and current auto-scaling Colab T4 runtime status.
- `DELETE /offline-jobs/:id` — Delete the job row and permanently delete both source and rendered S3 objects.
- `POST /internal/offline-worker/claim` (per-runtime bearer secret issued by `OfflineColabManager`, or optional `OFFLINE_WORKER_SECRET`) — Atomically claim the oldest `queued` (or stale-heartbeat) job via Postgres `FOR UPDATE SKIP LOCKED`, returning presigned download/upload URLs and `target_fps: 24` (or `410 Gone` when the runtime is shutting down).
- `POST /internal/offline-worker/jobs/:id/{progress,complete,fail}` & `POST /internal/offline-worker/runtime-error` — Worker progress, completion (verifying S3 output), job failure, and bootstrap error callbacks.
- **Scale-to-zero lifecycle**: [`OfflineColabReconcilerLayer`](../apps/api/src/offline/colab-manager.ts) runs under a Postgres advisory lock, keeps active runtimes alive during long renders, recovers externally reclaimed VMs while jobs are queued, and automatically unassigns the Colab T4 VM after `COLAB_OFFLINE_IDLE_TIMEOUT_S` (default `300s`) with zero queued/processing jobs.

## Authentication, Orchestration & Database

- **Database**: Drizzle ORM (`drizzle-orm/effect-postgres` + `@effect/sql-pg`) via [`apps/api/src/services/db.ts`](../apps/api/src/services/db.ts). Schema lives in [`apps/api/src/db/schema.ts`](../apps/api/src/db/schema.ts), [`apps/api/src/db/auth-schema.ts`](../apps/api/src/db/auth-schema.ts), and [`apps/api/src/db/app-schema.ts`](../apps/api/src/db/app-schema.ts).
  - Push schema in dev: `pnpm --filter @metamorph/api db:push`
  - Generate & apply SQL migrations: `pnpm --filter @metamorph/api db:generate && pnpm --filter @metamorph/api db:migrate`
  - Regenerate Better Auth tables after plugin changes: `pnpm --filter @metamorph/api auth:schema`
- **Engine JWTs**: [`EngineTokenService`](../apps/api/src/services/engine-tokens.ts) signs EdDSA (Ed25519) JWTs scoped to `aud: instanceId` using `ENGINE_JWT_PRIVATE_KEY` or an auto-generated Ed25519 keypair stored AES-256-GCM encrypted in `engine_signing_key` (derived from `BETTER_AUTH_SECRET`). Engines verify tokens against `ENGINE_JWT_JWKS_URL`.
- **Orchestrator**: [`apps/api/src/orchestrator`](../apps/api/src/orchestrator) supports **Vast.ai REST v0** and **Local (spawn-on-demand)** providers with ordered failover (`vastai` by default), readiness polling, signed webhook ingestion, warm-pool management, Postgres `LISTEN/NOTIFY`-backed SSE events (`OrchestratorEventBus.layerPostgres`), and a Postgres advisory-locked background orphan/timeout reconciler (`ReconcilerLayer`). Set `ORCHESTRATOR_PROVIDERS=local` in `apps/api/.env` to spawn local `ENGINE_BACKEND=mock` voice/video engines on demand via `uv run` with zero GPU dependencies.
- **TURN Credentials**: [`TurnService`](../apps/api/src/services/turn.ts) mints RFC 8489 HMAC-SHA1 ephemeral `coturn` credentials scoped by session ID and role (`client` vs `engine`) from `COTURN_HOST` / `COTURN_SECRET`. When `COTURN_HOST` is unset (offline local dev), it returns STUN-only or empty `iceServers`.
- **Tests**: `pnpm --filter @metamorph/api test` (offline: in-memory repositories, ephemeral Ed25519 keys, mocked HTTP engine servers).

## Configuration

Copy [`apps/api/.env.example`](../apps/api/.env.example) to `apps/api/.env` (loaded by `dev`/`start` via `NODE_OPTIONS='-r dotenv/config'`).

| Variable                                                                 | Default                     | Description                                                                    |
| :----------------------------------------------------------------------- | :-------------------------- | :----------------------------------------------------------------------------- |
| `PORT` / `API_PUBLIC_URL`                                                | `3001` / `BETTER_AUTH_URL`  | Listen port and public API base URL for webhooks/JWKS/signed assets            |
| `DATABASE_URL`                                                           | required                    | PostgreSQL connection string                                                   |
| `BETTER_AUTH_SECRET` / `BETTER_AUTH_URL` / `BETTER_AUTH_TRUSTED_ORIGINS` | required / localhost        | Auth secret, base URL, and CORS/CSRF origins                                   |
| `GOOGLE_CLIENT_ID` / `GOOGLE_CLIENT_SECRET`                              | unset                       | Enables Google sign-in when both are set                                       |
| `JWT_ISSUER` / `JWT_AUDIENCE` / `JWT_EXPIRATION_TIME`                    | base URL / base URL / `15m` | Claims and TTL of minted JWTs                                                  |
| `ENGINE_JWT_PRIVATE_KEY` / `ENGINE_JWT_JWKS_URL`                         | unset                       | Optional static Ed25519 PKCS#8 key and JWKS URL for engine-py                  |
| `S3_BUCKET` / `S3_REGION` / `S3_ENDPOINT` / `S3_FORCE_PATH_STYLE`        | required / `us-east-1`      | S3-compatible object storage (assets + auto-cached engine artifacts)           |
| `FFMPEG_PATH`                                                            | `ffmpeg`                    | Path to FFmpeg binary used for `ref_audio` WAV conversion                      |
| `ORCHESTRATOR_PROVIDERS` / `ORCHESTRATOR_ALLOW_OVERRIDES`                | `vastai` / `false`          | Ordered GPU provider list (`vastai`, `local`) and override toggle              |
| `LOCAL_ENGINE_BACKEND` / `LOCAL_ENGINE_HOST`                             | `mock` / `127.0.0.1`        | Local provider engine backend (`mock` or `gpu`) and bind host                  |
| `LOCAL_ENGINE_UV_BIN` / `LOCAL_ENGINE_CWD`                               | `uv` / unset                | `uv` binary path and workspace root for local spawn-on-demand                  |
| `VASTAI_API_KEY` / `VASTAI_API_URL` / `VASTAI_MAX_PRICE_PER_HR`          | unset / v0 / unset          | Vast.ai REST v0 credentials and price/proxy options                            |
| `ORCHESTRATOR_STARTUP_TIMEOUT_S` / `ORCHESTRATOR_MAX_SESSION_DURATION_S` | `600` / `7200`              | Provisioning timeout and hard max session duration guardrail                   |
| `COTURN_HOST` / `COTURN_PORT` / `COTURN_TLS_PORT`                        | unset / `3478` / unset      | `coturn` TURN/STUN server host and UDP/TCP/TLS ports                           |
| `COTURN_SECRET` / `COTURN_TTL_SECONDS` / `WEBRTC_STUN_URLS`              | unset / `3600` / unset      | Shared `coturn` static-auth-secret, credential TTL, and extra STUN URLs        |
| `COLAB_OAUTH_REFRESH_TOKEN`                                              | unset                       | Enables automatic in-code Google Colab T4 spin-up & idle scale-down via OAuth2 |
| `COLAB_OAUTH_CLIENT_ID` / `COLAB_OAUTH_CLIENT_SECRET`                    | Cloud SDK public client     | Optional custom Google OAuth2 client credentials for refresh-token exchange    |
| `COLAB_OFFLINE_ACCELERATOR` / `COLAB_OFFLINE_IDLE_TIMEOUT_S`             | `T4` / `300`                | Colab GPU accelerator and idle seconds before automatic `/tun/m/unassign`      |
| `COLAB_OFFLINE_API_URL` / `COLAB_OFFLINE_REPO_URL` / `_GIT_REF`          | `API_PUBLIC_URL` / repo     | Public API callback URL and git repo/ref cloned on fresh Colab T4 runtimes     |
| `COLAB_OFFLINE_GIT_TOKEN` / `COLAB_OFFLINE_HF_TOKEN`                     | unset / `HF_TOKEN`          | Optional private-repo git PAT and Hugging Face token forwarded to Colab T4     |
| `OFFLINE_WORKER_SECRET`                                                  | unset                       | Optional static bearer secret fallback for custom/local offline GPU workers    |

## Commands

Run from the repository root:

| Command                                            | Action                           |
| :------------------------------------------------- | :------------------------------- |
| `pnpm --filter @metamorph/api dev`                 | Start dev server with `--watch`  |
| `pnpm --filter @metamorph/api build`               | Compile to `dist/`               |
| `pnpm --filter @metamorph/api start`               | Run compiled `dist/index.js`     |
| `pnpm --filter @metamorph/api test`                | Run API test suite               |
| `pnpm --filter @metamorph/api typecheck`           | Run `tsc --noEmit`               |
| `pnpm format:check && pnpm lint && pnpm typecheck` | Full repo verification from root |

### Docker

Build the production image from the **repository root** using [`apps/api/Dockerfile`](../apps/api/Dockerfile) (and [`apps/api/Dockerfile.dockerignore`](../apps/api/Dockerfile.dockerignore), keeping engine exclusions isolated in [`apps/engine-py/Dockerfile.dockerignore`](../apps/engine-py/Dockerfile.dockerignore)):

```bash
docker build -f apps/api/Dockerfile -t metamorph-api .
```

The image uses `turbo prune @metamorph/api --docker` to install only `@metamorph/api` and `@metamorph/shared` dependencies and runs `node dist/index.js` on port `3001` as a non-root user.

## Effect v4 Reference Docs

Effect v4 includes major API changes from v3. Always consult `apps/api/node_modules/effect/AGENTS.md` and `apps/api/node_modules/effect/ai-docs/` for up-to-date patterns (`Effect.fn`, `Context.Service`, `Schema.TaggedError`, `HttpApi`, `Layer.launch`).
