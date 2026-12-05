# Inference Engines (`apps/engine-voice-py` & `apps/engine-video-py`)

Metamorph's Python GPU inference servers are split by modality into two dedicated single-user apps backed by shared infrastructure in `packages/shared-py` (`metamorph-shared`):

- **`apps/engine-voice-py` (`metamorph-engine-voice`)**: Real-time voice cloning (`vendor/seed-vc` v1 real-time model + SOLA crossfade + RMS VAD)
- **`apps/engine-video-py` (`metamorph-engine-video`)**: Full-body swap & RV2V / V2V video editing (`vendor/JoyAI-Video-Edit` streaming DiT + xVAE pipeline)
- **`packages/shared-py` (`metamorph-shared`)**: Wire protocol (`!BBHIQ`), FastAPI app factory, HTTP/WS routes, EdDSA JWKS JWT auth, lifecycle/webhooks, and single-track latency telemetry (client handles cross-track A/V sync)

## Stack

- **Framework & Server**: FastAPI + `uvicorn` (`uvloop`, `httptools`, `websockets`)
- **Configuration**: `pydantic-settings` (`BaseEngineSettings` in [`packages/shared-py/src/metamorph_shared/config.py`](../packages/shared-py/src/metamorph_shared/config.py), `VoiceEngineSettings`, `VideoEngineSettings`)
- **Authentication**: Asymmetric **EdDSA (Ed25519)** JWT verification (`JWTAuthenticator` in [`packages/shared-py/src/metamorph_shared/auth.py`](../packages/shared-py/src/metamorph_shared/auth.py))

## Endpoints

### Public Probes

- `GET /health` — Liveness probe returning `{"status": "ok", "instance_id", "backend", "modality"}`.
- `GET /ready` — Readiness probe returning `503` (`warming` or `shutting_down`) until startup warmup completes, then `200` (`ready`).

### Authenticated HTTP Control (`/session`, `Authorization: Bearer <jwt>`)

- `GET /session/status` — Instance lifecycle state, remaining idle/disconnect countdowns, staged reference assets, and live A/V sync telemetry.
- `POST /session/config` — Update prompt, `ref_image_url` / `ref_image_base64` / `clear_ref_image`, `ref_audio_url` / `ref_audio_base64`, and video/audio overrides; hot-swaps active WebSocket streams without instance reprovisioning.
- `POST /session/assets` — Multipart `form-data` upload for `prompt`, `ref_image`, and/or `ref_audio` with hot-swap support.
- `POST /session/shutdown` — Trigger immediate graceful teardown and signed lifecycle webhook delivery.

### Multiplexed Binary WebSocket (`WS /ws/session`)

Single multiplexed WebSocket connection carrying both JSON control messages and binary media frames.

#### Authentication Handshake

- **Browser / default**: Connect to `WS /ws/session` and send `{"type": "auth", "token": "<jwt>"}` as the first text frame within `ENGINE_WS_AUTH_TIMEOUT_S` (default `5s`).
- **Header fallback**: Non-browser clients may pass `Authorization: Bearer <jwt>` on the WebSocket upgrade request.
- **Token refresh**: Send `{"type": "auth_refresh", "token": "<new_jwt>"}` mid-session to extend `exp` without interrupting streaming.

#### 16-Byte Binary Media Frame Header (`!BBHIQ`, Big-Endian)

| Offset | Size | Field         | Description                                                                                                       |
| :----- | :--- | :------------ | :---------------------------------------------------------------------------------------------------------------- |
| `0`    | `1`  | `version`     | Protocol version (`1`)                                                                                            |
| `1`    | `1`  | `track_codec` | High nibble: Track (`1`=Video, `2`=Audio). Low nibble: Video (`2`=MJPEG) or Audio (`1`=PCM16 LE mono)             |
| `2`    | `2`  | `flags`       | Bitmask: `0x0001`=KEYFRAME, `0x0002`=END_OF_CHUNK, `0x0004`=SILENCE, `0x0008`=PASSTHROUGH, `0x0010`=SPEECH_ACTIVE |
| `4`    | `4`  | `seq`         | Monotonic frame/chunk sequence number (`uint32`)                                                                  |
| `8`    | `8`  | `pts_us`      | Capture presentation timestamp in microseconds (`uint64`)                                                         |
| `16`   | `N`  | `payload`     | Raw media payload (JPEG bytes or PCM16 LE samples)                                                                |

#### Control Messages (JSON Text Frames)

- **Client -> Server**: `auth`, `auth_refresh`, `start` (optional `prompt`, `ref_image_*`, `ref_audio_*`, `video`, `audio`), `update_config`, `ping`, `stop`.
- **Server -> Client**: `auth_ok`, `started`, `config_updated`, `pong`, `sync_stats`, `dropped`, `session_superseded`, `stopped`, `error`.

## JWT Claims Contract (`apps/api` -> engines)

Tokens are **EdDSA (Ed25519)** JWTs minted by [`EngineTokenService`](../apps/api/src/services/engine-tokens.ts) in `apps/api`. Engines verify them via JWKS:

- `ENGINE_JWT_JWKS_URL` (e.g. `https://api.example.com/.well-known/engine-jwks.json`): Public JWKS endpoint served by `apps/api`; keys are selected by `kid` and cached for `ENGINE_JWT_JWKS_CACHE_TTL_S` (default `300`).

Claims:

- `sub` (`string`, required): User ID; verified against `ENGINE_USER_ID` (or bound to the first user in dev).
- `aud` (`string`): Verified against `ENGINE_JWT_AUDIENCE` when set (set to `instanceId` by `@metamorph/orchestrator`); not checked when `ENGINE_JWT_AUDIENCE` is unset.
- `iss` (`string`, optional): Verified when `ENGINE_JWT_ISSUER` is configured.
- `exp` (`number`, required): Expiration timestamp (checked on HTTP, WS auth, and mid-session).
- `modalities` (`("voice" | "video")[]`, optional): Defaults to the engine's single `modality`; any requested modality not matching the engine's `modality` returns `403` / WS `4003`.

## Lifecycle, Single-User Takeover & Signed Webhooks

- **States**: `booting` -> `ready_idle` -> `active` <-> `disconnect_grace` -> `shutting_down`.
- **Timeouts**:
  - `ENGINE_STARTUP_IDLE_TIMEOUT_S` (`120s` default): shuts down if no user connects after warmup.
  - `ENGINE_DISCONNECT_TIMEOUT_S` (`30s` default): shuts down if the user disconnects and does not reconnect before the grace window expires.
- **Single-user takeover**: Opening a new authenticated WebSocket for the same `sub` cleanly closes the stale socket (`4009`, `session_superseded`) without triggering the disconnect countdown.
- **Lifecycle webhooks**: When `ENGINE_LIFECYCLE_WEBHOOK_URL` is configured, POSTs JSON events (`ready`, `connected`, `disconnected`, `shutting_down`) signed with `X-Metamorph-Signature: sha256=<hmac-sha256>` using `ENGINE_LIFECYCLE_WEBHOOK_SECRET`.

## Docker & GPU Deployment

### Docker Images

Images are built from the **repository root** via [engine-docker.yml](../.github/workflows/engine-docker.yml):

| App / Dockerfile                  | Target | Base Image         | Purpose                                                                                |
| :-------------------------------- | :----- | :----------------- | :------------------------------------------------------------------------------------- |
| `apps/engine-voice-py/Dockerfile` | `gpu`  | `python:3.12-slim` | Slim voice-only image (`Seed-VC` + cu128 PyTorch + baked `/models` pruned XLSR-L12)    |
| `apps/engine-video-py/Dockerfile` | `gpu`  | `ubuntu:22.04`     | Video-only RTX 5090 GPU image (`JoyAI-Video-Edit` + `joyomni_ops` FP8 + SageAttention) |

For local development without a GPU or ML/CUDA dependencies, set `ENGINE_BACKEND=mock` to run the full CPU pipeline simulators (`SimulatedVoicePipeline`, `SimulatedVideoPipeline`), which honor engine settings, chunking, SOLA/VAD, static KV freeze, hot-swapping, and realistic GPU latency profiles. The same simulators power `uv run pytest -v` with `simulate_latency=False`.

### Model Storage & RTX 5090 S3 Compile Cache

Engines target **Vast.ai** local NVMe storage (no mounted volumes):

- **Voice (`:voice`)**: Pruned XLSR-L12 and stripped full-precision Seed-VC checkpoints are baked directly into `/models` during the Docker build, eliminating runtime HuggingFace calls.
- **Video (`:video`)**: Targets **RTX 5090** (`sm_120a`, CUTLASS FP8 + SageAttention 2.2.0). On startup, `JoyAIVideoPipeline.warmup()` automatically downloads missing `JoyAI-Video-Edit` and `MiMo-VL-7B-RL-2508` weights into `ENGINE_VIDEO_MODEL_DIR` (default `/models/checkpoints`).
- **RTX 5090 Compile Cache (S3)**: When `apps/api` spawns a video session and `engine-cache/rtx5090/{width}x{height}.tar.zst` exists in S3, `@metamorph/orchestrator` injects a presigned GET URL via `ENGINE_VIDEO_COMPILE_CACHE_URL`, which `JoyAIVideoPipeline.warmup()` downloads and extracts into `/tmp/metamorph-cache`. When the cache object is missing, `@metamorph/orchestrator` extends the startup timeout and passes `ENGINE_PREWARM_API_URL` and `ENGINE_PREWARM_SECRET`; `JoyAIVideoPipeline.warmup()` builds the `max-autotune-no-cudagraphs` compile cache while booting, marks the instance ready, and uploads the `.tar.zst` archive in the background via `POST /internal/engine/cache/upload-url` so subsequent instances reuse it.

### CI/CD (GitHub Actions -> Docker Hub)

[engine-docker.yml](../.github/workflows/engine-docker.yml) runs `pytest`, `ruff`, and `ty`, then builds and pushes `voice` and `video` GPU images on pushes to `main`, `engine-v*` tags, and manual `workflow_dispatch` runs (PRs run tests and checks without building Docker images).

- **Required Secrets**: `DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN` (plus optional `SUBMODULES_TOKEN` if vendor submodules are private).
- **Optional Repository Variable**: `DOCKERHUB_IMAGE` (defaults to `metamorph-engine`).

### Container Runtime Contract (`apps/api`)

- **Targets & CUDA**: `voice`, `video` (CUDA 12.8+).
- **Port**: Exposes container port `8000` (`0.0.0.0:8000`).
- **Required `ENGINE_*` env vars**:
  - `ENGINE_INSTANCE_ID`, `ENGINE_USER_ID`
  - `ENGINE_JWT_JWKS_URL` (plus `ENGINE_JWT_AUDIENCE` / optional `ENGINE_JWT_ISSUER`)
  - `ENGINE_LIFECYCLE_WEBHOOK_URL`, `ENGINE_LIFECYCLE_WEBHOOK_SECRET`
  - Optional bootstrap: `ENGINE_INITIAL_PROMPT`, `ENGINE_INITIAL_REF_IMAGE_URL`, `ENGINE_INITIAL_REF_AUDIO_URL`, `ENGINE_VIDEO_COMPILE_CACHE_URL`

## Key Configuration (`ENGINE_*`)

| Variable                                                        | Default                                        | Description                                                                                                                                               |
| :-------------------------------------------------------------- | :--------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `ENGINE_BACKEND`                                                | `gpu`                                          | Inference backend (`gpu` for real Seed-VC/JoyAI, `mock` for full CPU pipeline simulation without GPU/PyTorch)                                             |
| `ENGINE_HOST` / `ENGINE_PORT`                                   | `0.0.0.0` / `8000`                             | Bind address and port                                                                                                                                     |
| `ENGINE_INSTANCE_ID` / `ENGINE_USER_ID`                         | `local-instance` / `None`                      | Dedicated instance and user binding                                                                                                                       |
| `ENGINE_JWT_JWKS_URL` / `ENGINE_JWT_JWKS_CACHE_TTL_S`           | `None` / `300`                                 | `apps/api` JWKS URL and key cache TTL in seconds                                                                                                          |
| `ENGINE_JWT_ISSUER` / `ENGINE_JWT_AUDIENCE`                     | `None` / `None`                                | Expected JWT `iss` and `aud` claims                                                                                                                       |
| `ENGINE_STARTUP_IDLE_TIMEOUT_S` / `ENGINE_DISCONNECT_TIMEOUT_S` | `120.0` / `30.0`                               | Idle and disconnect shutdown timeouts                                                                                                                     |
| `ENGINE_LIFECYCLE_WEBHOOK_URL` / `_SECRET`                      | `None`                                         | Signed lifecycle webhook destination                                                                                                                      |
| `ENGINE_INITIAL_PROMPT` / `_REF_IMAGE_URL` / `_REF_AUDIO_URL`   | `None`                                         | Startup reference asset bootstrap                                                                                                                         |
| `ENGINE_VIDEO_WIDTH` / `_HEIGHT` / `_FPS`                       | `840` / `480` / `24`                           | Video streaming resolution and FPS                                                                                                                        |
| `ENGINE_VIDEO_MODEL_DIR` / `_CACHE_DIR`                         | `/models/checkpoints` / `/tmp/metamorph-cache` | Video checkpoint download directory and local compile cache directory                                                                                     |
| `ENGINE_VIDEO_COMPILE_CACHE_URL`                                | `None`                                         | Presigned S3 GET URL for RTX 5090 compile cache archive                                                                                                   |
| `ENGINE_VIDEO_COMPILE_MODE`                                     | `auto`                                         | xVAE `torch.compile` mode (`auto`/`default`/`reduce-overhead`/`max-autotune-no-cudagraphs`/`none`); `auto` reuses seeded cache if present, else `default` |
| `ENGINE_VIDEO_WARMUP_BOTH_ORIENTATIONS`                         | `false`                                        | When `false`, warms only the configured orientation instead of landscape + portrait                                                                       |
| `ENGINE_VIDEO_SKIP_REF_IMAGE_COMPILE`                           | `true`                                         | Runs one-shot reference-image VAE encode eager instead of compiling 49 bucket shapes                                                                      |
| `ENGINE_VOICE_MODEL_DIR`                                        | `/models`                                      | Directory containing baked Seed-VC + pruned XLSR-L12 weights                                                                                              |
| `ENGINE_VOICE_SAMPLE_RATE` / `_VAD_BACKEND`                     | `22050` / `rms`                                | Seed-VC sample rate and VAD mode (`rms` or `none`)                                                                                                        |
| `ENGINE_VOICE_DIFFUSION_STEPS` / `_WARMUP_DIFFUSION_STEPS`      | `20` / `2`                                     | Seed-VC live Euler ODE steps and fast startup warmup steps                                                                                                |
| `ENGINE_VOICE_CFG_RATE` / `_BLOCK_TIME_S` / `_CROSSFADE_S`      | `0.7` / `0.32` / `0.08`                        | Classifier-free guidance rate, streaming chunk length, and SOLA crossfade window                                                                          |
| `ENGINE_VOICE_MAX_PROMPT_LENGTH_S` / `_DTYPE`                   | `8.0` / `auto`                                 | Max reference audio prompt duration and precision (`auto`/`float16`/`bfloat16`/`float32`)                                                                 |

## Commands

Run from the repository root:

| Command                                                          | Action                                            |
| :--------------------------------------------------------------- | :------------------------------------------------ |
| `uv sync --all-packages`                                         | Sync workspace runtime and dev/test dependencies  |
| `uv sync --all-packages --extra gpu`                             | Install optional CUDA/ML packages on GPU hosts    |
| `uv run pytest -v`                                               | Run full CPU test suite (`ENGINE_BACKEND=mock`)   |
| `uv run --package metamorph-engine-voice metamorph-engine-voice` | Start the voice inference server                  |
| `uv run --package metamorph-engine-video metamorph-engine-video` | Start the video inference server                  |
| `pnpm format:check && pnpm lint && pnpm typecheck`               | Full repo formatting, lint, and type verification |
