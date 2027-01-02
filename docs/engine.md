# Inference Engine (`apps/engine-py`)

Metamorph's Python GPU inference server (`metamorph-engine`) unifies real-time voice cloning and video editing in a single FastAPI + GStreamer WebRTC app (`apps/engine-py`):

- **Voice (`voice/`)**: Real-time voice cloning (`vendor/seed-vc` v1 real-time model + direct 48 kHz LavaSR v2 `LavaBWE` at 8 kHz crossover + 48 kHz SOLA crossfade + `LightVocalPolish` 80 Hz HPF & soft limiter + Silero VAD; consumes/emits mono `float32` PCM arrays; zero imports from `video/`)
- **Video (`video/`)**: Full-body swap & RV2V / V2V video editing (`vendor/JoyAI-Video-Edit` streaming DiT + xVAE pipeline, S3 compile cache; consumes/emits raw tightly-packed I420 frames; zero imports from `voice/`)
- **WebRTC & A/V Sync (`webrtc/`)**: Full GStreamer `webrtcbin` peer transport (`nvh264dec`/`avdec_h264`/`vp8dec` + `nvh264enc`/`x264enc`/`vp8enc` + Opus), `GstRuntime` GLib MainLoop daemon, TURN/STUN RFC 3986 URI encoding, adaptive bitrate / Opus FEC (`abr.py`), and `EngineAVSyncAligner` cross-track latency alignment on a shared GStreamer pipeline clock
- **Session (`session/`)**: Unified stream workers, latency telemetry, asset loading, and modality pipeline management
- **Server & Protocol (`server/`)**: WebRTC signaling & control Pydantic schemas, FastAPI HTTP routes (`server/routes/`), EdDSA JWKS JWT auth, container log forwarding (`log_forwarder.py`), and lifecycle/webhooks

## Stack

- **Framework & Server**: FastAPI + `uvicorn` (`uvloop`, `httptools`)
- **Media Transport**: GStreamer 1.0 (`webrtcbin`, `nvcodec` / `x264enc` / `avdec_h264` / `vp8`, `opusenc` / `opusdec`, `PyGObject==3.50.0`)
- **Configuration**: Minimal `pydantic-settings` (`EngineSettings` in [`apps/engine-py/src/metamorph_engine/config.py`](../apps/engine-py/src/metamorph_engine/config.py)) — all optimal RTX PRO 6000, Seed-VC, and WebRTC tuning parameters are locked in code.
- **Authentication**: Asymmetric **EdDSA (Ed25519)** JWT verification (`JWTAuthenticator` in [`apps/engine-py/src/metamorph_engine/server/auth.py`](../apps/engine-py/src/metamorph_engine/server/auth.py))

## Endpoints

### Public Probes

- `GET /health` — Liveness probe returning `{"status": "ok", "instance_id", "backend", "enabled_modalities"}`.
- `GET /ready` — Readiness probe returning `503` (`warming` or `shutting_down`) until startup warmup completes, then `200` (`ready`).

### Authenticated HTTP Control (`/session`, `Authorization: Bearer <jwt>`)

- `GET /session/status` — Instance lifecycle state, remaining idle/disconnect countdowns, staged reference assets, and live A/V sync telemetry (`video_latency_ms`, `audio_latency_ms`, `av_hold_video_ms`, `av_hold_audio_ms`).
- `POST /session/config` — Update `prompt`, `ref_image_url` / `ref_image_base64` / `clear_ref_image`, `ref_audio_url` / `ref_audio_base64`, and modality enable toggles; hot-swaps active WebRTC streams without instance reprovisioning.
- `POST /session/shutdown` — Trigger immediate graceful teardown and signed lifecycle webhook delivery.

### Authenticated WebRTC Signaling (`/webrtc`, `Authorization: Bearer <jwt>`)

All media (H.264/VP8 video + Opus audio) and live JSON control/telemetry flow over a single `webrtcbin` `RTCPeerConnection` negotiated via HTTP SDP/ICE endpoints proxied by `apps/api`:

- `POST /webrtc/offer` — Accepts browser SDP offer, ephemeral `ice_servers` (STUN + engine-role `coturn` TURN credentials), and optional initial `config` patch; probes NVENC/NVDEC (falling back to `x264enc`/`avdec_h264`), enables transceiver NACK and bidirectional Opus FEC/PLC, creates `webrtcbin` egress/ingress pipelines in offer `m=` order, gathers ICE candidates, and returns `201` with `{peer_id, sdp, type: "answer", voice_active, video_active, video_config, audio_config, assets}`.
- `POST /webrtc/ice` — Adds a trickled remote ICE candidate (`{peer_id, candidate, sdp_mline_index, sdp_mid}`) to the active `webrtcbin` peer.
- `POST /webrtc/ice-restart` — Renegotiates ICE in place on the active `webrtcbin` peer (`reuse-source-pads=true`, fresh TURN creds, immediate forced IDR keyframe) without tearing down media or inference pipelines.
- `DELETE /webrtc/sessions/{peer_id}` — Cleanly tears down the peer connection and transitions lifecycle into `disconnect_grace`.

#### WebRTC DataChannel (`"control"`, Ordered JSON)

- **Client -> Server**: `auth_refresh` (extends JWT `exp` mid-session), `update_config`, `track_state` (`video_paused`, `audio_muted` — pauses cross-track A/V hold while a track is muted/paused), `network_stats` (browser `pc.getStats()` loss/RTT/jitter/downlink BWE complementing RTCP Receiver Reports for ABR), `ping`, `stop`.
- **Server -> Client**: `ready`, `auth_ok`, `config_updated`, `pong`, `sync_stats`, `speech_active`, `dropped`, `session_superseded`, `stopped`, `error`.

## JWT Claims Contract (`apps/api` -> engines)

Tokens are **EdDSA (Ed25519)** JWTs minted by [`EngineTokenService`](../apps/api/src/services/engine-tokens.ts) in `apps/api`. Engines verify them via JWKS:

- `ENGINE_JWT_JWKS_URL` (e.g. `https://api.example.com/.well-known/engine-jwks.json`): Public JWKS endpoint served by `apps/api`; keys are selected by `kid` and cached for `300s`.

Claims:

- `sub` (`string`, required): User ID; verified against `ENGINE_USER_ID` (or bound to the first user in dev).
- `aud` (`string`): Verified against `ENGINE_JWT_AUDIENCE` when set (set to `instanceId` by `apps/api`'s orchestrator); not checked when `ENGINE_JWT_AUDIENCE` is unset.
- `iss` (`string`, optional): Verified when `ENGINE_JWT_ISSUER` is configured.
- `exp` (`number`, required): Expiration timestamp (checked on HTTP signaling, control routes, and mid-session via DataChannel watchdog with `10s` leeway).
- `modalities` (`("voice" | "video")[]`, optional): Defaults to the engine's `enabled_modalities` (`ENGINE_ENABLE_VOICE` / `ENGINE_ENABLE_VIDEO`); any requested modality not in `enabled_modalities` returns `403`.

## Lifecycle, Single-User Takeover & Signed Webhooks

- **States**: `booting` -> `ready_idle` -> `active` <-> `disconnect_grace` -> `shutting_down`.
- **Timeouts**:
  - `ENGINE_STARTUP_IDLE_TIMEOUT_S` (`120s` default): shuts down if no user connects after warmup.
  - `ENGINE_DISCONNECT_TIMEOUT_S` (`30s` default): shuts down if the user disconnects and does not reconnect before the grace window expires.
- **Single-user takeover**: Submitting a new authenticated `POST /webrtc/offer` for the same `sub` cleanly notifies (`session_superseded` over DataChannel) and closes the stale peer without triggering the disconnect countdown.
- **Lifecycle webhooks**: When `ENGINE_LIFECYCLE_WEBHOOK_URL` is configured, POSTs JSON events (`ready`, `connected`, `disconnected`, `shutting_down`) signed with `X-Metamorph-Signature: sha256=<hmac-sha256>` using `ENGINE_LIFECYCLE_WEBHOOK_SECRET`, and tees container stdout/stderr logs to `<webhook_url>/logs`.

## Docker & GPU Deployment

### Docker Image

A single unified GPU image is built from the **repository root** via [engine-docker.yml](../.github/workflows/engine-docker.yml) (`docker build -f apps/engine-py/Dockerfile -t metamorph-engine:latest .`):

| App / Dockerfile            | Base Image     | Purpose                                                                                                                                                            |
| :-------------------------- | :------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `apps/engine-py/Dockerfile` | `ubuntu:22.04` | Unified CUDA 12.8 GPU image (`Seed-VC` + baked `/models` + `JoyAI-Video-Edit` + `joyomni_ops` FP8 for `sm_120` + GStreamer WebRTC/NVENC/x264/VP8/Opus + PyGObject) |

Runtime modalities are selected via `ENGINE_ENABLE_VOICE` and `ENGINE_ENABLE_VIDEO`:

- **Video / Dual (`ENGINE_ENABLE_VIDEO=true`)**: Exclusively targets **RTX PRO 6000 Blackwell** (`sm_120`, 96 GB VRAM, NVENC; Vast.ai offers `RTX PRO 6000 WS`, `RTX PRO 6000 S`, `RTX PRO 6000 Max-Q`, and `RTX PRO 6000`).
- **Voice-only (`ENGINE_ENABLE_VOICE=true ENGINE_ENABLE_VIDEO=false`)**: Skips video imports entirely and runs real-time (~1.6 GB VRAM with CUDA graphs) on any Ampere+ (`sm_80+`) CUDA GPU with ≥ 4 GB VRAM.
- **Local CPU mock (`ENGINE_BACKEND=mock`)**: Runs `SimulatedVoicePipeline` and `SimulatedVideoPipeline` with zero GPU/CUDA dependencies for local dev and `uv run pytest -v`.

### Locked Runtime Strategy (RTX PRO 6000 720p16 + Seed-VC 48 kHz)

All inference and transport parameters are locked in code so deployments stay predictable and zero-drift:

- **Video (JoyAI-Video-Edit on RTX PRO 6000 Blackwell)**:
  - **Resolution & FPS**: Native **720p @ 16 FPS** only — `1248x720` (`ENGINE_VIDEO_ORIENTATION=landscape`) or `720x1248` (`ENGINE_VIDEO_ORIENTATION=portrait`), raw JoyAI output with zero post-processing, packed in `float32` BT.709 I420.
  - **Model & Kernels**: `2` inference steps, FlowMatch `shift=5.159`, `seed=42`, `12` startup settle frames, `JOYOMNI_PE_BACKEND=none`, `JOYOMNI_FP8_IMG=1`, `JOYOMNI_FP8_TXT=1`, `JOYOMNI_CUDA_GRAPH=1`, `JOYOMNI_FA4_ATTN=0`, `JOYOMNI_SAGE_ATTN=0`, `JOYOMNI_FP8_FAST_ACCUM=0`, `JOYOMNI_LOW_VRAM=0` (PyTorch cuDNN SDPA, all weights resident in 96 GB VRAM).
  - **Encoding**: H.264 High/CABAC via NVENC (`nvh264enc`, `spatial-aq=true`, `aq-strength=8`, 2s GOP) at `6 Mbps` target / `1.5 Mbps` ABR floor (automatic `x264enc`/`avdec_h264`/`vp8` fallback).
  - **Model Downloads & S3 Compile Cache**: On startup, `JoyAIVideoPipeline.prepare()` downloads missing `JoyAI-Video-Edit` and `MiMo-VL-7B-RL-2508` weights into `ENGINE_VIDEO_MODEL_DIR` in parallel with streaming S3 compile-cache extraction (`ENGINE_VIDEO_COMPILE_CACHE_URL`, versioned by schema/image tag/GPU/resolution with `.metamorph_cache_manifest.json` PyTorch/CUDA verification). On a cache miss with `ENGINE_VIDEO_COMPILE_CACHE_UPLOAD_URL`, xVAE compiles with `max-autotune-no-cudagraphs` and uploads `.tar.zst` in the background; otherwise uses `default` compile mode.
- **Voice (Seed-VC v1 + LavaSR v2 `LavaBWE`)**:
  - **Baked `/models`**: Pruned XLSR-L12 FP16, stripped FP16 Seed-VC DiT + FP32 HiFT, and LavaSR v2 `enhancer_v2` weights (no unused denoiser).
  - **Inference**: `22.05 kHz` internal / `48 kHz` LavaSR v2 BWE output (`8 kHz` `FastLRMerge` crossover), `15` Euler ODE steps, `0.2s` block time, `cfg_rate=0.7`, `5.0s` max prompt, `3.0s` left context, Silero VAD (`0.5` threshold), and always-on `LightVocalPolish` (80 Hz HPF + soft peak limiter).
- **WebRTC & A/V Sync**:
  - `128 kbps` fullband Opus (`10 ms` framing, in-band FEC baseline `10%`), `40 ms` jitter buffer, `1.5 s` ICE gather timeout, `10 s` ICE disconnect grace, `20 s` DataChannel heartbeat timeout, AIMD ABR (`1 s` poll), and automatic `EngineAVSyncAligner` (`20 ms` safety margin, `1500 ms` max hold).

### CI/CD (GitHub Actions -> Docker Hub)

[engine-docker.yml](../.github/workflows/engine-docker.yml) runs `pytest`, `ruff`, and `ty`, then builds and pushes the unified GPU image (`latest` on `main` / `engine-v*`, `dev` on `development`, plus short SHA and semver tags; PRs run tests and checks without building Docker images).

- **Required Secrets**: `DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN` (plus optional `SUBMODULES_TOKEN` if vendor submodules are private).
- **Optional Repository Variable**: `DOCKERHUB_IMAGE` (defaults to `metamorph-engine`).

## Configuration (`ENGINE_*`)

Only deployment, auth, lifecycle, model-path, and bootstrap settings are configurable via environment variables:

| Variable                                                        | Default                                        | Description                                                                                               |
| :-------------------------------------------------------------- | :--------------------------------------------- | :-------------------------------------------------------------------------------------------------------- |
| `ENGINE_BACKEND`                                                | `gpu`                                          | Inference backend (`gpu` for Seed-VC/JoyAI, `mock` for CPU simulation without GPU/PyTorch)                |
| `ENGINE_HOST` / `ENGINE_PORT`                                   | `0.0.0.0` / `8000`                             | Bind address and port                                                                                     |
| `ENGINE_LOG_LEVEL` / `ENGINE_CORS_ORIGINS`                      | `info` / `*`                                   | Logging verbosity and comma-separated CORS origins                                                        |
| `ENGINE_ENABLE_VOICE` / `ENGINE_ENABLE_VIDEO`                   | `true` / `true`                                | Enabled modalities on this instance                                                                       |
| `ENGINE_VIDEO_ORIENTATION`                                      | `landscape`                                    | Video orientation (`landscape` = `1248x720`, `portrait` = `720x1248`; always `16 FPS`)                    |
| `ENGINE_WARMUP_ON_STARTUP` / `ENGINE_ASYNC_STARTUP`             | `true` / `true`                                | Run model warmup on startup and bind HTTP port before warmup completes                                    |
| `ENGINE_INSTANCE_ID` / `ENGINE_USER_ID`                         | `local-instance` / `None`                      | Dedicated instance and user binding                                                                       |
| `ENGINE_JWT_JWKS_URL`                                           | `None`                                         | `apps/api` JWKS URL for EdDSA verification                                                                |
| `ENGINE_JWT_ISSUER` / `ENGINE_JWT_AUDIENCE`                     | `None` / `None`                                | Expected JWT `iss` and `aud` claims                                                                       |
| `ENGINE_STARTUP_IDLE_TIMEOUT_S` / `ENGINE_DISCONNECT_TIMEOUT_S` | `120.0` / `30.0`                               | Idle and disconnect shutdown timeouts                                                                     |
| `ENGINE_LIFECYCLE_WEBHOOK_URL` / `_SECRET`                      | `None`                                         | Signed lifecycle webhook destination (and `<url>/logs` log forwarding)                                    |
| `ENGINE_ALLOWED_ASSET_HOSTS`                                    | `""`                                           | Optional comma-separated host allowlist for asset URL downloads                                           |
| `ENGINE_INITIAL_PROMPT` / `_REF_IMAGE_URL` / `_REF_AUDIO_URL`   | `None`                                         | Startup reference asset bootstrap                                                                         |
| `ENGINE_VENDOR_DIR`                                             | auto-detected                                  | Path to `vendor/` directory (`/app/vendor` in Docker)                                                     |
| `ENGINE_VOICE_MODEL_DIR`                                        | `/models`                                      | Directory containing baked Seed-VC, pruned XLSR-L12, and LavaSR v2 `enhancer_v2` weights                  |
| `ENGINE_VIDEO_MODEL_DIR` / `_CACHE_DIR`                         | `/models/checkpoints` / `/tmp/metamorph-cache` | Video checkpoint download directory and local Inductor/Triton/CUDA compile cache directory                |
| `ENGINE_VIDEO_COMPILE_CACHE_URL` / `_UPLOAD_URL`                | `None`                                         | Presigned S3 GET/PUT URLs for per-GPU, per-resolution `.tar.zst` compile-cache archives (from `apps/api`) |

## Commands

Run from the repository root:

| Command                                                      | Action                                                                                         |
| :----------------------------------------------------------- | :--------------------------------------------------------------------------------------------- |
| `uv sync --all-packages`                                     | Sync workspace runtime and dev/test dependencies                                               |
| `uv sync --all-packages --extra gpu`                         | Install optional CUDA/ML packages on GPU hosts                                                 |
| `uv run pytest -v`                                           | Run full CPU test suite (`ENGINE_BACKEND=mock`)                                                |
| `uv run --package metamorph-engine metamorph-engine`         | Start the unified inference server                                                             |
| `uv run --package metamorph-engine metamorph-offline-worker` | Start the pull-queue offline video + voice worker (Colab T4 3-tier INT8 disk offload @ 24 FPS) |
| `pnpm format:check && pnpm lint && pnpm typecheck`           | Full repo formatting, lint, and type verification                                              |

### Offline Video + Voice Runtime (`offline/`)

`metamorph-offline-worker` is launched automatically on freshly assigned Google Colab T4 VMs by [`OfflineColabManager`](../apps/api/src/offline/colab-manager.ts) in `apps/api` (no `colab` CLI required). When a user enqueues an offline job, `apps/api` exchanges `COLAB_OAUTH_REFRESH_TOKEN`, assigns a T4 via Google Colab's REST API, starts a Jupyter kernel, and bootstraps `metamorph_engine.offline.worker` with a per-runtime secret. It auto-detects portrait (`720x1248`) vs landscape (`1248x720`) at `24 FPS`, executes all three offline modes (`video_and_voice`, `video_only`, `voice_only`), and automatically activates 3-tier per-channel INT8 DiT + CPU-RAM INT8 KV cache + SSD disk offloading (`OFFLINE_OFFLOAD_DIR`, default `/content/offload`) with pure-PyTorch `sgl_fused_ops` and Turing `fp16` Tensor Core / `EFFICIENT_ATTENTION` dispatch on Tesla T4. Once no jobs remain for `COLAB_OFFLINE_IDLE_TIMEOUT_S`, `apps/api` signals `410 Gone` and unassigns the Colab T4 VM automatically.
