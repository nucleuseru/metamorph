# Inference Engine (`apps/engine-py`)

Metamorph's Python GPU inference server (`metamorph-engine`) unifies real-time voice cloning and video editing in a single FastAPI + WebSocket app (`apps/engine-py`):

- **Voice (`voice/`)**: Real-time voice cloning (`vendor/seed-vc` v1 real-time model + SOLA crossfade + Silero VAD; zero imports from `video/`)
- **Video (`video/`)**: Full-body swap & RV2V / V2V video editing (`vendor/JoyAI-Video-Edit` streaming DiT + xVAE pipeline, codecs, compile cache; zero imports from `voice/`)
- **Session (`session/`)**: Unified stream workers, latency telemetry, asset loading, and lazy modality pipeline management
- **Server & Protocol (`server/`)**: Wire protocol (`!BBHIQ`), FastAPI HTTP/WS routes (`server/routes/`), EdDSA JWKS JWT auth, and lifecycle/webhooks (client A/V sync in `apps/web` handles cross-track A/V sync)

## Stack

- **Framework & Server**: FastAPI + `uvicorn` (`uvloop`, `httptools`, `websockets`)
- **Configuration**: `pydantic-settings` (`EngineSettings` in [`apps/engine-py/src/metamorph_engine/config.py`](../apps/engine-py/src/metamorph_engine/config.py))
- **Authentication**: Asymmetric **EdDSA (Ed25519)** JWT verification (`JWTAuthenticator` in [`apps/engine-py/src/metamorph_engine/server/auth.py`](../apps/engine-py/src/metamorph_engine/server/auth.py))

## Endpoints

### Public Probes

- `GET /health` — Liveness probe returning `{"status": "ok", "instance_id", "backend", "enabled_modalities"}`.
- `GET /ready` — Readiness probe returning `503` (`warming` or `shutting_down`) until startup warmup completes, then `200` (`ready`).

### Authenticated HTTP Control (`/session`, `Authorization: Bearer <jwt>`)

- `GET /session/status` — Instance lifecycle state, remaining idle/disconnect countdowns, staged reference assets, and live A/V sync telemetry.
- `POST /session/config` — Update prompt, `ref_image_url` / `ref_image_base64` / `clear_ref_image`, `ref_audio_url` / `ref_audio_base64`, and video/audio overrides; hot-swaps active WebSocket streams without instance reprovisioning.
- `POST /session/shutdown` — Trigger immediate graceful teardown and signed lifecycle webhook delivery.

### Multiplexed Binary WebSocket (`WS /ws/session`)

Single multiplexed WebSocket connection carrying both JSON control messages and binary media frames.

#### Authentication Handshake

- **Browser / default**: Connect to `WS /ws/session` and send `{"type": "auth", "token": "<jwt>"}` as the first text frame within `ENGINE_WS_AUTH_TIMEOUT_S` (default `5s`).
- **Header fallback**: Non-browser clients may pass `Authorization: Bearer <jwt>` on the WebSocket upgrade request.
- **Token refresh**: Send `{"type": "auth_refresh", "token": "<new_jwt>"}` mid-session to extend `exp` without interrupting streaming.

#### 16-Byte Binary Media Frame Header (`!BBHIQ`, Big-Endian)

| Offset | Size | Field         | Description                                                                                                             |
| :----- | :--- | :------------ | :---------------------------------------------------------------------------------------------------------------------- |
| `0`    | `1`  | `version`     | Protocol version (`1`)                                                                                                  |
| `1`    | `1`  | `track_codec` | High nibble: Track (`1`=Video, `2`=Audio). Low nibble: Video (`1`=H.264 Annex-B) or Audio (`1`=PCM16 LE, `2`=PCM32F LE) |
| `2`    | `2`  | `flags`       | Bitmask: `0x0001`=KEYFRAME, `0x0002`=END_OF_CHUNK, `0x0004`=SILENCE, `0x0008`=PASSTHROUGH, `0x0010`=SPEECH_ACTIVE       |
| `4`    | `4`  | `seq`         | Monotonic frame/chunk sequence number (`uint32`)                                                                        |
| `8`    | `8`  | `pts_us`      | Capture presentation timestamp in microseconds (`uint64`)                                                               |
| `16`   | `N`  | `payload`     | Raw media payload (H.264 Annex-B NAL units or PCM16/PCM32F LE samples)                                                  |

#### Control Messages (JSON Text Frames)

- **Client -> Server**: `auth`, `auth_refresh`, `start` (optional `prompt`, `ref_image_*`, `ref_audio_*`, `video`, `audio`), `update_config`, `ping`, `stop`.
- **Server -> Client**: `auth_ok`, `started`, `config_updated`, `pong`, `sync_stats`, `dropped`, `session_superseded`, `stopped`, `error`.

## JWT Claims Contract (`apps/api` -> engines)

Tokens are **EdDSA (Ed25519)** JWTs minted by [`EngineTokenService`](../apps/api/src/services/engine-tokens.ts) in `apps/api`. Engines verify them via JWKS:

- `ENGINE_JWT_JWKS_URL` (e.g. `https://api.example.com/.well-known/engine-jwks.json`): Public JWKS endpoint served by `apps/api`; keys are selected by `kid` and cached for `ENGINE_JWT_JWKS_CACHE_TTL_S` (default `300`).

Claims:

- `sub` (`string`, required): User ID; verified against `ENGINE_USER_ID` (or bound to the first user in dev).
- `aud` (`string`): Verified against `ENGINE_JWT_AUDIENCE` when set (set to `instanceId` by `apps/api`'s orchestrator); not checked when `ENGINE_JWT_AUDIENCE` is unset.
- `iss` (`string`, optional): Verified when `ENGINE_JWT_ISSUER` is configured.
- `exp` (`number`, required): Expiration timestamp (checked on HTTP, WS auth, and mid-session).
- `modalities` (`("voice" | "video")[]`, optional): Defaults to the engine's `enabled_modalities` (`ENGINE_ENABLE_VOICE` / `ENGINE_ENABLE_VIDEO`); any requested modality not in `enabled_modalities` returns `403` / WS `4003`.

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

| App / Dockerfile            | Target  | Base Image         | Purpose                                                                                             |
| :-------------------------- | :------ | :----------------- | :-------------------------------------------------------------------------------------------------- |
| `apps/engine-py/Dockerfile` | `voice` | `python:3.12-slim` | Slim voice-only image (`Seed-VC` + cu128 PyTorch + baked `/models` pruned XLSR-L12)                 |
| `apps/engine-py/Dockerfile` | `full`  | `ubuntu:22.04`     | Unified `sm_89+` GPU image (`JoyAI-Video-Edit` + `joyomni_ops` FP8 + SageAttention + baked Seed-VC) |

For local development without a GPU or ML/CUDA dependencies, set `ENGINE_BACKEND=mock` to run the lightweight mock pipelines (`SimulatedVoicePipeline`, `SimulatedVideoPipeline`), which honor engine settings, chunking, hot-swapping, and simulated latency. The same mocks power `uv run pytest -v` with `simulate_latency=False`.

### Model Storage & S3 Automatic Caching

Engines target ephemeral GPUs on **Google Colab** (`T4` / `G4`) and **Vast.ai** with zero persistent volumes or Google Drive dependencies:

- **Voice (`:voice`)**: Pruned XLSR-L12 and stripped full-precision Seed-VC checkpoints are baked directly into `/models` during the Docker build. On GPU VMs (including Colab), [`setup_gpu_vm.sh`](../apps/engine-py/scripts/setup_gpu_vm.sh) automatically pulls/uploads the pruned `engine-cache/voice-models/v1.tar.gz` bundle via presigned S3 URLs minted by `apps/api`.
- **Full (`:full`)**: Supports **Ada / Hopper / Blackwell (`sm_89+`)** GPUs with FP8 tensor cores (L40S, RTX 6000 Ada, H100, H200, B200, RTX 5090, RTX PRO 5000/6000 Blackwell). `JoyAIVideoPipeline.warmup()` auto-detects per-GPU `JOYOMNI_SAGE_ATTN` / `JOYOMNI_FP8_FAST_ACCUM` (enabled for GeForce, disabled for Workstation/Datacenter) and `JOYOMNI_LOW_VRAM` (`1` under 64 GB VRAM, `0` for ≥ 64 GB cards), requiring ≥ 32 GB VRAM for 480p24 and ≥ 48 GB for 720p16. On startup, `JoyAIVideoPipeline.warmup()` downloads missing `JoyAI-Video-Edit` and `MiMo-VL-7B-RL-2508` weights into `ENGINE_VIDEO_MODEL_DIR` (default `/models/checkpoints`).
- **S3 Compile Cache & Wheel Auto-Warm**:
  - `apps/api` checks `S3_BUCKET` (`ObjectStorage`) per GPU model (`engine-cache/compile/<gpu-slug>.tar.zst`, plus `engine-cache/wheels/joyomni_ops-sm120a-py312-cu128.whl` on Colab G4) and injects presigned S3 GET or PUT URLs into the spawned engine.
  - **Cache hit** (`ENGINE_VIDEO_COMPILE_CACHE_URL`): `JoyAIVideoPipeline.prepare()` stream-extracts `.tar.zst` in parallel with HuggingFace model downloads.
  - **Cache miss** (`ENGINE_VIDEO_COMPILE_CACHE_UPLOAD_URL`): `ENGINE_VIDEO_COMPILE_MODE=auto` compiles with `max-autotune-no-cudagraphs`, writes `.metamorph_compile_mode`, and uploads the packed `.tar.zst` archive to S3 in a background daemon thread after warmup finishes.

### Optimal GPU Profiles (24 FPS Real-Time)

`:full` video inference requires an NVIDIA **Ada / Hopper / Blackwell (`sm_89+`)** GPU with FP8 tensor cores, **≥ 32 GB VRAM**, and **CUDA 12.8+**.

By default, `metamorph-engine` runs JoyAI DiT + xVAE at **480p @ 24 FPS** (`840x480` landscape or `480x840` portrait) and upscales on GPU via **SPAN 2x** (`span_x2.safetensors`) to **720p @ 24 FPS** (`1280x720` / `720x1280`) encoded at `8 Mbps` H.264. Only **B200** with `flash-attn-4` can run native `1248x720` DiT+xVAE at ≥ 24 FPS (up to 30 FPS).

`JoyAIVideoPipeline.warmup()` (`_configure_gpu_joyomni_env()` in [`joyai.py`](../apps/engine-py/src/metamorph_engine/video/joyai.py)) auto-detects the GPU at startup and applies `JOYOMNI_*` defaults via `os.environ.setdefault`, so explicit environment variables always take precedence.

#### Supported 24 FPS GPU Matrix

| GPU                        | Arch / VRAM                                    | Optimal 24 FPS Pipeline                                                                                 | Attention & Kernel Flags (Auto unless noted)                                                    | `JOYOMNI_LOW_VRAM` | Notes                                                                                                                                                                                                  |
| :------------------------- | :--------------------------------------------- | :------------------------------------------------------------------------------------------------------ | :---------------------------------------------------------------------------------------------- | :----------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **RTX 5090**               | Blackwell `sm_120`, 32 GB (GeForce)            | `480p24 -> 720p24` (SPAN 2x)                                                                            | `JOYOMNI_FA4_ATTN=0`, `JOYOMNI_SAGE_ATTN=1`, `JOYOMNI_FP8_FAST_ACCUM=1`                         | `1` (auto)         | Requires patched SageAttention 2.2.0 (`sageattention-cudagraph-stream.patch`) because GeForce runs FP32-accum SDPA at half rate. Has NVENC.                                                            |
| **RTX PRO 6000 Blackwell** | Blackwell `sm_120`, 96 GB (Workstation/Server) | `480p24 -> 720p24` (SPAN 2x; native 720p caps at 16 FPS)                                                | `JOYOMNI_FA4_ATTN=0`, `JOYOMNI_SAGE_ATTN=0`, `JOYOMNI_FP8_FAST_ACCUM=0`                         | `0` (auto)         | Faster on PyTorch cuDNN SDPA than SageAttention; skip SageAttention on custom/Colab builds. Has NVENC.                                                                                                 |
| **RTX PRO 5000 Blackwell** | Blackwell `sm_120`, 48 GB (Workstation)        | `480p24 -> 720p24` (SPAN 2x)                                                                            | `JOYOMNI_FA4_ATTN=0`, `JOYOMNI_SAGE_ATTN=0`, `JOYOMNI_FP8_FAST_ACCUM=0`                         | `1` (auto)         | Uses cuDNN SDPA and CPU-offloaded text encoder to stay within 48 GB. Has NVENC.                                                                                                                        |
| **B200**                   | Blackwell `sm_100`, 180–192 GB (Datacenter)    | Native `720p @ 24–30 FPS` (`1248x720` / `720x1248`, `ENGINE_VIDEO_UPSCALE=false`) or `480p24 -> 720p24` | `JOYOMNI_FA4_ATTN=1` (**explicit override**), `JOYOMNI_SAGE_ATTN=0`, `JOYOMNI_FP8_FAST_ACCUM=0` | `0` (auto)         | Requires `flash-attn-4==4.0.0b13`, `nvidia-cutlass-dsl==4.5.1`, `quack-kernels==0.4.1`, `apache-tvm-ffi==0.1.12` (not baked into default `:full` image). No NVENC (auto-falls back to PyAV `libx264`). |
| **H100 / H200**            | Hopper `sm_90a`, 80 GB / 141 GB (Datacenter)   | `480p24 -> 720p24` (SPAN 2x)                                                                            | `JOYOMNI_FA4_ATTN=0`, `JOYOMNI_SAGE_ATTN=0`, `JOYOMNI_FP8_FAST_ACCUM=0`                         | `0` (auto)         | Full VRAM layout with cuDNN SDPA. No NVENC (auto-falls back to PyAV `libx264`).                                                                                                                        |
| **L40S / RTX 6000 Ada**    | Ada `sm_89`, 48 GB (Server/Workstation)        | `480p24 -> 720p24` (SPAN 2x)                                                                            | `JOYOMNI_FA4_ATTN=0`, `JOYOMNI_SAGE_ATTN=0`, `JOYOMNI_FP8_FAST_ACCUM=0`                         | `1` (auto)         | Entry-tier FP8 cards; rely on `JOYOMNI_CUDA_GRAPH=1` and a pre-warmed `max-autotune-no-cudagraphs` compile cache to sustain 24 FPS. Have NVENC.                                                        |

#### Shared Optimal Runtime Settings (`:full`)

- **JoyOmni runtime flags** (baked into `:full` in [`Dockerfile`](../apps/engine-py/Dockerfile)):
  - `JOYOMNI_PE_BACKEND=none` (avoids loading local 27B Qwen PE; use API-side PE if needed)
  - `JOYOMNI_FP8_IMG=1`, `JOYOMNI_FP8_TXT=1` (FP8 GEMMs via `joyomni_ops`)
  - `JOYOMNI_CUDA_GRAPH=1` (captures steady-state DiT denoise loop; largest single latency win)
  - `PYTORCH_ALLOC_CONF=expandable_segments:True`, `HF_XET_HIGH_PERFORMANCE=1`
- **Video pipeline defaults** (`EngineSettings` in [`config.py`](../apps/engine-py/src/metamorph_engine/config.py)):
  - Landscape: `ENGINE_VIDEO_WIDTH=840`, `ENGINE_VIDEO_HEIGHT=480`, `ENGINE_VIDEO_OUTPUT_WIDTH=1280`, `ENGINE_VIDEO_OUTPUT_HEIGHT=720`
  - Portrait (`9:16`): `ENGINE_VIDEO_WIDTH=480`, `ENGINE_VIDEO_HEIGHT=840`, `ENGINE_VIDEO_OUTPUT_WIDTH=720`, `ENGINE_VIDEO_OUTPUT_HEIGHT=1280`
  - Common: `ENGINE_VIDEO_FPS=24`, `ENGINE_VIDEO_UPSCALE=true`, `ENGINE_VIDEO_OUTPUT_BITRATE=8000000`, `ENGINE_VIDEO_USE_NVENC=true`
- **Compile cache**: Keep `ENGINE_VIDEO_COMPILE_MODE=auto` and let `apps/api` inject per-GPU S3 presigned GET/PUT URLs (`ENGINE_VIDEO_COMPILE_CACHE_URL` / `ENGINE_VIDEO_COMPILE_CACHE_UPLOAD_URL`). Never share a `torch.compile` / Triton cache across different GPU architectures or models.
- **Hardware H.264 encoding**: `ENGINE_VIDEO_USE_NVENC=true` uses NVENC (`PyNvVideoCodec`) on GeForce/Workstation/Ada GPUs and automatically falls back to PyAV `libx264` (`zerolatency`) on datacenter GPUs without NVENC (B200, H100, H200).

#### Launch Override Examples

```bash
# RTX 5090 / RTX PRO 6000 / RTX PRO 5000 / H100 / H200 / L40S / RTX 6000 Ada:
# No extra JOYOMNI_* overrides needed — _configure_gpu_joyomni_env() auto-tunes on warmup().
ENGINE_VIDEO_COMPILE_MODE=auto metamorph-engine

# B200 (native 720p @ 24 FPS or 30 FPS; requires flash-attn-4 installed in the image/venv):
JOYOMNI_FA4_ATTN=1 \
ENGINE_VIDEO_WIDTH=1248 ENGINE_VIDEO_HEIGHT=720 ENGINE_VIDEO_FPS=24 \
ENGINE_VIDEO_UPSCALE=false \
ENGINE_VIDEO_OUTPUT_WIDTH=1248 ENGINE_VIDEO_OUTPUT_HEIGHT=720 \
metamorph-engine
```

> **Voice-only (`:voice`)**: Seed-VC uses ~0.5 GB VRAM and runs real-time on any CUDA GPU with ≥ 4 GB VRAM (including Turing **T4 `sm_75`** with `ENGINE_DTYPE=float16`, L4, and RTX 3060/4060+).
>
> **GPU VM Bootstrap (Colab, EC2, GCP, RunPod, bare-metal)**: Use [`apps/engine-py/scripts/setup_gpu_vm.sh`](../apps/engine-py/scripts/setup_gpu_vm.sh) (`--mode voice` for ≥ 4 GB CC ≥ 7.0 GPUs, or `--mode full` for ≥ 32 GB `sm_89+` Ada/Hopper/Blackwell GPUs with CUDA 12.8+, including automatic patched SageAttention 2.2.0 builds on GeForce GPUs such as RTX 5090) to validate GPU requirements, set up a `uv` Python 3.12 venv, and generate a ready-to-source `.env` file (`engine-<mode>.env`). `apps/api`'s orchestrator also provisions Colab T4/G4 runtimes directly via the Google Colab REST API (`COLAB_*` env vars in `apps/api`) and caches wheels, voice models, and compile caches automatically in `S3_BUCKET`.

### CI/CD (GitHub Actions -> Docker Hub)

[engine-docker.yml](../.github/workflows/engine-docker.yml) runs `pytest`, `ruff`, and `ty`, then builds and pushes `voice` and `full` GPU images on pushes to `main`, `engine-v*` tags, and manual `workflow_dispatch` runs (PRs run tests and checks without building Docker images).

- **Required Secrets**: `DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN` (plus optional `SUBMODULES_TOKEN` if vendor submodules are private).
- **Optional Repository Variable**: `DOCKERHUB_IMAGE` (defaults to `metamorph-engine`).

### Container Runtime Contract (`apps/api`)

- **Targets & CUDA**: `voice`, `full` (CUDA 12.8+).
- **Port**: Exposes container port `8000` (`0.0.0.0:8000`).
- **Required `ENGINE_*` env vars**:
  - `ENGINE_INSTANCE_ID`, `ENGINE_USER_ID`
  - `ENGINE_ENABLE_VOICE`, `ENGINE_ENABLE_VIDEO`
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
| `ENGINE_VIDEO_COMPILE_CACHE_URL` / `_UPLOAD_URL`                | `None`                                         | Presigned S3 GET/PUT URLs for per-GPU `.tar.zst` compile-cache archives (minted automatically by `apps/api`)                                              |
| `ENGINE_VIDEO_COMPILE_MODE`                                     | `auto`                                         | xVAE `torch.compile` mode (`auto`/`default`/`reduce-overhead`/`max-autotune-no-cudagraphs`/`none`); `auto` reuses seeded cache if present, else `default` |
| `ENGINE_VOICE_MODEL_DIR`                                        | `/models`                                      | Directory containing baked Seed-VC + pruned XLSR-L12 weights                                                                                              |
| `ENGINE_VOICE_SAMPLE_RATE`                                      | `22050`                                        | Seed-VC sample rate                                                                                                                                       |
| `ENGINE_VOICE_DIFFUSION_STEPS`                                  | `30`                                           | Seed-VC live Euler ODE steps                                                                                                                              |
| `ENGINE_VOICE_CFG_RATE` / `_VAD_THRESHOLD`                      | `0.7` / `0.5`                                  | Classifier-free guidance rate and Silero VAD speech probability threshold (`0.0` disables gating)                                                         |

## Commands

Run from the repository root:

| Command                                                            | Action                                                                                      |
| :----------------------------------------------------------------- | :------------------------------------------------------------------------------------------ |
| `uv sync --all-packages`                                           | Sync workspace runtime and dev/test dependencies                                            |
| `uv sync --all-packages --extra gpu`                               | Install optional CUDA/ML packages on GPU hosts                                              |
| `uv run pytest -v`                                                 | Run full CPU test suite (`ENGINE_BACKEND=mock`)                                             |
| `uv run --package metamorph-engine metamorph-engine`               | Start the unified inference server                                                          |
| `bash apps/engine-py/scripts/setup_gpu_vm.sh --mode <voice\|full>` | Bootstrap any supported Linux NVIDIA GPU VM (`voice` or `full`) with optional S3 cache URLs |
| `pnpm format:check && pnpm lint && pnpm typecheck`                 | Full repo formatting, lint, and type verification                                           |
