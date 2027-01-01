# Inference Engine (`apps/engine-py`)

Metamorph's Python GPU inference server (`metamorph-engine`) unifies real-time voice cloning and video editing in a single FastAPI + GStreamer WebRTC app (`apps/engine-py`):

- **Voice (`voice/`)**: Real-time voice cloning (`vendor/seed-vc` v1 real-time model + direct 48 kHz LavaSR v2 BWE at 8 kHz crossover + 48 kHz SOLA crossfade + stateful transparent vocal polish DSP + Silero VAD; consumes/emits mono `float32` PCM arrays; zero imports from `video/`)
- **Video (`video/`)**: Full-body swap & RV2V / V2V video editing (`vendor/JoyAI-Video-Edit` streaming DiT + xVAE pipeline, compile cache; consumes/emits raw tightly-packed I420 frames; zero imports from `voice/`)
- **WebRTC & A/V Sync (`webrtc/`)**: Full GStreamer `webrtcbin` peer transport (`nvh264dec`/`avdec_h264`/`vp8dec` + `nvh264enc`/`x264enc` + Opus), `GstRuntime` GLib MainLoop daemon, TURN/STUN RFC 3986 URI encoding, and `EngineAVSyncAligner` cross-track latency alignment on a shared GStreamer pipeline clock
- **Session (`session/`)**: Unified stream workers, latency telemetry, asset loading, and lazy modality pipeline management
- **Server & Protocol (`server/`)**: WebRTC signaling & control Pydantic schemas, FastAPI HTTP routes (`server/routes/`), EdDSA JWKS JWT auth, and lifecycle/webhooks

## Stack

- **Framework & Server**: FastAPI + `uvicorn` (`uvloop`, `httptools`)
- **Media Transport**: GStreamer 1.0 (`webrtcbin`, `nvcodec` / `x264enc` / `avdec_h264`, `opusenc` / `opusdec`, `PyGObject==3.50.0`)
- **Configuration**: `pydantic-settings` (`EngineSettings` in [`apps/engine-py/src/metamorph_engine/config.py`](../apps/engine-py/src/metamorph_engine/config.py))
- **Authentication**: Asymmetric **EdDSA (Ed25519)** JWT verification (`JWTAuthenticator` in [`apps/engine-py/src/metamorph_engine/server/auth.py`](../apps/engine-py/src/metamorph_engine/server/auth.py))

## Endpoints

### Public Probes

- `GET /health` — Liveness probe returning `{"status": "ok", "instance_id", "backend", "enabled_modalities"}`.
- `GET /ready` — Readiness probe returning `503` (`warming` or `shutting_down`) until startup warmup completes, then `200` (`ready`).

### Authenticated HTTP Control (`/session`, `Authorization: Bearer <jwt>`)

- `GET /session/status` — Instance lifecycle state, remaining idle/disconnect countdowns, staged reference assets, and live A/V sync telemetry (`video_latency_ms`, `audio_latency_ms`, `av_hold_video_ms`, `av_hold_audio_ms`).
- `POST /session/config` — Update prompt, `ref_image_url` / `ref_image_base64` / `clear_ref_image`, `ref_audio_url` / `ref_audio_base64`, and video/audio overrides; hot-swaps active WebRTC streams without instance reprovisioning.
- `POST /session/shutdown` — Trigger immediate graceful teardown and signed lifecycle webhook delivery.

### Authenticated WebRTC Signaling (`/webrtc`, `Authorization: Bearer <jwt>`)

All media (H.264 video + Opus audio) and live JSON control/telemetry flow over a single `webrtcbin` `RTCPeerConnection` negotiated via HTTP SDP/ICE endpoints proxied by `apps/api`:

- `POST /webrtc/offer` — Accepts browser SDP offer, ephemeral `ice_servers` (STUN + engine-role `coturn` TURN credentials), and optional initial `config` patch; probes NVENC/NVDEC (falling back to `x264enc`/`avdec_h264`), enables transceiver NACK and bidirectional Opus FEC/PLC, creates `webrtcbin` egress/ingress pipelines in offer `m=` order, gathers ICE candidates, and returns `201` with `{peer_id, sdp, type: "answer", voice_active, video_active, video_config, audio_config, assets}`.
- `POST /webrtc/ice` — Adds a trickled remote ICE candidate (`{peer_id, candidate, sdp_mline_index, sdp_mid}`) to the active `webrtcbin` peer.
- `POST /webrtc/ice-restart` — Renegotiates ICE in place on the active `webrtcbin` peer (`reuse-source-pads=true`, fresh TURN creds, immediate forced IDR keyframe) without tearing down media or inference pipelines.
- `DELETE /webrtc/sessions/{peer_id}` — Cleanly tears down the peer connection and transitions lifecycle into `disconnect_grace`.

#### WebRTC DataChannel (`"control"`, Ordered JSON)

- **Client -> Server**: `auth_refresh` (extends JWT `exp` mid-session), `update_config`, `track_state` (`video_paused`, `audio_muted` — pauses cross-track A/V hold while a track is muted/paused), `network_stats` (browser `pc.getStats()` loss/RTT/jitter/downlink BWE complementing RTCP Receiver Reports for ABR), `ping`, `stop`.
- **Server -> Client**: `ready`, `auth_ok`, `config_updated`, `pong`, `sync_stats`, `speech_active`, `dropped`, `session_superseded`, `stopped`, `error`.

## JWT Claims Contract (`apps/api` -> engines)

Tokens are **EdDSA (Ed25519)** JWTs minted by [`EngineTokenService`](../apps/api/src/services/engine-tokens.ts) in `apps/api`. Engines verify them via JWKS:

- `ENGINE_JWT_JWKS_URL` (e.g. `https://api.example.com/.well-known/engine-jwks.json`): Public JWKS endpoint served by `apps/api`; keys are selected by `kid` and cached for `ENGINE_JWT_JWKS_CACHE_TTL_S` (default `300`).

Claims:

- `sub` (`string`, required): User ID; verified against `ENGINE_USER_ID` (or bound to the first user in dev).
- `aud` (`string`): Verified against `ENGINE_JWT_AUDIENCE` when set (set to `instanceId` by `apps/api`'s orchestrator); not checked when `ENGINE_JWT_AUDIENCE` is unset.
- `iss` (`string`, optional): Verified when `ENGINE_JWT_ISSUER` is configured.
- `exp` (`number`, required): Expiration timestamp (checked on HTTP signaling, control routes, and mid-session via DataChannel watchdog).
- `modalities` (`("voice" | "video")[]`, optional): Defaults to the engine's `enabled_modalities` (`ENGINE_ENABLE_VOICE` / `ENGINE_ENABLE_VIDEO`); any requested modality not in `enabled_modalities` returns `403`.

## Lifecycle, Single-User Takeover & Signed Webhooks

- **States**: `booting` -> `ready_idle` -> `active` <-> `disconnect_grace` -> `shutting_down`.
- **Timeouts**:
  - `ENGINE_STARTUP_IDLE_TIMEOUT_S` (`120s` default): shuts down if no user connects after warmup.
  - `ENGINE_DISCONNECT_TIMEOUT_S` (`30s` default): shuts down if the user disconnects and does not reconnect before the grace window expires.
- **Single-user takeover**: Submitting a new authenticated `POST /webrtc/offer` for the same `sub` cleanly notifies (`session_superseded` over DataChannel) and closes the stale peer without triggering the disconnect countdown.
- **Lifecycle webhooks**: When `ENGINE_LIFECYCLE_WEBHOOK_URL` is configured, POSTs JSON events (`ready`, `connected`, `disconnected`, `shutting_down`) signed with `X-Metamorph-Signature: sha256=<hmac-sha256>` using `ENGINE_LIFECYCLE_WEBHOOK_SECRET`.

## Docker & GPU Deployment

### Docker Image

A single unified GPU image is built from the **repository root** via [engine-docker.yml](../.github/workflows/engine-docker.yml) (`docker build -f apps/engine-py/Dockerfile -t metamorph-engine:latest .`):

| App / Dockerfile            | Base Image     | Purpose                                                                                                                                                                     |
| :-------------------------- | :------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `apps/engine-py/Dockerfile` | `ubuntu:22.04` | Unified CUDA 12.8 GPU image (`Seed-VC` + baked `/models` + `JoyAI-Video-Edit` + `joyomni_ops` FP8 + SageAttention + GStreamer WebRTC/NVENC/x264/Opus + `PyGObject==3.50.0`) |

Runtime modalities are selected via `ENGINE_ENABLE_VOICE` and `ENGINE_ENABLE_VIDEO` (so voice-only sessions skip video module imports and run on any Ampere+ `sm_80+` GPU with ≥ 4 GB VRAM, while sharing the same Docker layer cache across all hosts).

For local development without a GPU or ML/CUDA dependencies, set `ENGINE_BACKEND=mock` to run the lightweight mock pipelines (`SimulatedVoicePipeline`, `SimulatedVideoPipeline`), which honor engine settings, chunking, hot-swapping, and simulated latency. The same mocks power `uv run pytest -v` with `simulate_latency=False`.

### Model Storage & S3 Automatic Caching

Engines target ephemeral GPUs on **Vast.ai** with zero persistent volume dependencies:

- **Voice (`ENGINE_ENABLE_VOICE=true`)**: Pruned XLSR-L12, stripped FP16 Seed-VC DiT + FP32 HiFT, and LavaSR v2 (`enhancer_v2` + UL-UNAS `denoiser`) checkpoints are baked directly into `/models` during the Docker build.
- **Video (`ENGINE_ENABLE_VIDEO=true`)**: Targets **RTX PRO 6000 Blackwell** (`sm_120`, 96 GB VRAM; Vast.ai offers `RTX PRO 6000 WS`, `RTX PRO 6000 S`, `RTX PRO 6000 Max-Q`, and `RTX PRO 6000`) by default for native **720p @ 16 FPS**, and also supports other **Ada / Hopper / Blackwell (`sm_89+`)** GPUs with FP8 tensor cores (L40S, RTX 6000 Ada, H100, H200, B200, RTX 5090, RTX PRO 5000 Blackwell) via `gpuTypeOverride`. `JoyAIVideoPipeline.warmup()` auto-detects per-GPU `JOYOMNI_SAGE_ATTN` / `JOYOMNI_FP8_FAST_ACCUM` (enabled for GeForce, disabled for Workstation/Datacenter) and `JOYOMNI_LOW_VRAM` (`1` under 64 GB VRAM, `0` for ≥ 64 GB cards), requiring ≥ 48 GB VRAM for native 720p16 (96 GB on RTX PRO 6000 avoids CPU offloading completely) and ≥ 32 GB when overridden to 480p. On startup, `JoyAIVideoPipeline.warmup()` downloads missing `JoyAI-Video-Edit` and `MiMo-VL-7B-RL-2508` weights into `ENGINE_VIDEO_MODEL_DIR` (default `/models/checkpoints`).
- **S3 Compile Cache Auto-Warm**:
  - `apps/api` checks `S3_BUCKET` (`ObjectStorage`) per GPU model and inference resolution (`engine-cache/compile/<gpu-slug>-<width>x<height>.tar.zst`) and injects presigned S3 GET or PUT URLs into the spawned engine.
  - **Cache hit** (`ENGINE_VIDEO_COMPILE_CACHE_URL`): `JoyAIVideoPipeline.prepare()` stream-extracts `.tar.zst` in parallel with HuggingFace model downloads.
  - **Cache miss** (`ENGINE_VIDEO_COMPILE_CACHE_UPLOAD_URL`): `ENGINE_VIDEO_COMPILE_MODE=auto` compiles with `max-autotune-no-cudagraphs`, writes `.metamorph_compile_mode`, and uploads the packed `.tar.zst` archive to S3 in a background daemon thread after warmup finishes.

### Optimal GPU Profiles (Default Native 720p on RTX PRO 6000)

Video inference (`ENGINE_ENABLE_VIDEO=true`) targets **RTX PRO 6000 Blackwell (`sm_120`, 96 GB VRAM, NVENC)** and supports NVIDIA **Ada / Hopper / Blackwell (`sm_89+`)** GPUs with FP8 tensor cores and **CUDA 12.8+**.

By default, `metamorph-engine` runs JoyAI DiT + xVAE natively at **720p @ 16 FPS** (`1248x720` landscape or `720x1248` portrait, distilled FlowMatch `shift=5.159`) and applies a unified Zero-SPAN GPU post-processor (`TemporalVideoPostProcessor`: antialiased bicubic aspect-crop/resize + AMD FidelityFX CAS `0.55` + motion-compensated GPU Pyramid-LK temporal stabilization with TAA 3×3 clamping + subtle monochrome luma micro-grain `0.6`) identically at **every resolution** to emit **720p @ 16 FPS** (`1280x720` / `720x1280`) packed in `float32` BT.709 I420 and encoded in H.264 (High/CABAC, NVENC `spatial-aq=true`, `aq-strength=8`, 2s GOP) at `6 Mbps`.

`JoyAIVideoPipeline.warmup()` (`_configure_gpu_joyomni_env()` in [`joyai.py`](../apps/engine-py/src/metamorph_engine/video/joyai.py)) auto-detects the GPU at startup and applies `JOYOMNI_*` defaults via `os.environ.setdefault`, so explicit environment variables always take precedence.

#### Supported GPU Matrix

| GPU                                    | Arch / VRAM                                  | Recommended Pipeline                                                                                      | Attention & Kernel Flags (Auto unless noted)                                                    | `JOYOMNI_LOW_VRAM` | Notes                                                                                                                                                                                               |
| :------------------------------------- | :------------------------------------------- | :-------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------- | :----------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **RTX PRO 6000 Blackwell** _(Default)_ | Blackwell `sm_120`, 96 GB (WS / S / Max-Q)   | Native `720p @ 16 FPS` (`1248x720` / `720x1248` -> `1280x720` CAS+PyrLK)                                  | `JOYOMNI_FA4_ATTN=0`, `JOYOMNI_SAGE_ATTN=0`, `JOYOMNI_FP8_FAST_ACCUM=0`                         | `0` (auto)         | Default video target (`RTX PRO 6000 WS`, `RTX PRO 6000 S`, `RTX PRO 6000 Max-Q`, `RTX PRO 6000`). Faster on PyTorch cuDNN SDPA than SageAttention; keeps all weights in VRAM. Has NVENC.            |
| **B200**                               | Blackwell `sm_100`, 180–192 GB (Datacenter)  | Native `720p @ 24–30 FPS` (`1248x720` / `720x1248` -> `1280x720` CAS+PyrLK)                               | `JOYOMNI_FA4_ATTN=1` (**explicit override**), `JOYOMNI_SAGE_ATTN=0`, `JOYOMNI_FP8_FAST_ACCUM=0` | `0` (auto)         | Requires `flash-attn-4==4.0.0b13`, `nvidia-cutlass-dsl==4.5.1`, `quack-kernels==0.4.1`, `apache-tvm-ffi==0.1.12` (not baked into default image). No NVENC (auto-falls back to GStreamer `x264enc`). |
| **H100 / H200**                        | Hopper `sm_90a`, 80 GB / 141 GB (Datacenter) | Native `720p @ 16 FPS` (`1248x720` / `720x1248` -> `1280x720` CAS+PyrLK)                                  | `JOYOMNI_FA4_ATTN=0`, `JOYOMNI_SAGE_ATTN=0`, `JOYOMNI_FP8_FAST_ACCUM=0`                         | `0` (auto)         | Full VRAM layout with cuDNN SDPA. No NVENC (auto-falls back to GStreamer `x264enc`).                                                                                                                |
| **RTX PRO 5000 Blackwell**             | Blackwell `sm_120`, 48 GB (Workstation)      | Native `720p @ 16 FPS` or `480p24 -> 720p24` (same CAS+PyrLK post-processor)                              | `JOYOMNI_FA4_ATTN=0`, `JOYOMNI_SAGE_ATTN=0`, `JOYOMNI_FP8_FAST_ACCUM=0`                         | `1` (auto)         | Uses cuDNN SDPA and CPU-offloaded text encoder to stay within 48 GB. Has NVENC.                                                                                                                     |
| **RTX 5090**                           | Blackwell `sm_120`, 32 GB (GeForce)          | `480p24 -> 720p24` (`ENGINE_VIDEO_WIDTH=840 ENGINE_VIDEO_HEIGHT=480 ENGINE_VIDEO_FPS=24`, same CAS+PyrLK) | `JOYOMNI_FA4_ATTN=0`, `JOYOMNI_SAGE_ATTN=1`, `JOYOMNI_FP8_FAST_ACCUM=1`                         | `1` (auto)         | Requires patched SageAttention 2.2.0 (`sageattention-cudagraph-stream.patch`) because GeForce runs FP32-accum SDPA at half rate. Has NVENC.                                                         |
| **L40S / RTX 6000 Ada**                | Ada `sm_89`, 48 GB (Server/Workstation)      | `480p24 -> 720p24` (same CAS+PyrLK post-processor)                                                        | `JOYOMNI_FA4_ATTN=0`, `JOYOMNI_SAGE_ATTN=0`, `JOYOMNI_FP8_FAST_ACCUM=0`                         | `1` (auto)         | Entry-tier FP8 cards; rely on `JOYOMNI_CUDA_GRAPH=1` and a pre-warmed `max-autotune-no-cudagraphs` compile cache. Have NVENC.                                                                       |

#### Shared Optimal Runtime Settings (Video)

- **JoyOmni runtime flags** (baked into [`Dockerfile`](../apps/engine-py/Dockerfile)):
  - `JOYOMNI_PE_BACKEND=none` (avoids loading local 27B Qwen PE; use API-side PE if needed)
  - `JOYOMNI_FP8_IMG=1`, `JOYOMNI_FP8_TXT=1` (FP8 GEMMs via `joyomni_ops`)
  - `JOYOMNI_CUDA_GRAPH=1` (captures steady-state DiT denoise loop; largest single latency win)
  - `PYTORCH_ALLOC_CONF=expandable_segments:True`, `HF_XET_HIGH_PERFORMANCE=1`
- **Video pipeline defaults** (`EngineSettings` in [`config.py`](../apps/engine-py/src/metamorph_engine/config.py)):
  - Landscape: `ENGINE_VIDEO_WIDTH=1248`, `ENGINE_VIDEO_HEIGHT=720`, `ENGINE_VIDEO_OUTPUT_WIDTH=1280`, `ENGINE_VIDEO_OUTPUT_HEIGHT=720`
  - Portrait (`9:16`): `ENGINE_VIDEO_WIDTH=720`, `ENGINE_VIDEO_HEIGHT=1248`, `ENGINE_VIDEO_OUTPUT_WIDTH=720`, `ENGINE_VIDEO_OUTPUT_HEIGHT=1280`
  - Common (applied identically at every resolution): `ENGINE_VIDEO_FPS=16`, `ENGINE_VIDEO_SCHEDULER_SHIFT=5.159`, `ENGINE_VIDEO_SETTLE_FRAMES=12`, `ENGINE_VIDEO_UPSCALE=true`, `ENGINE_VIDEO_UPSCALER_TEMPORAL_STABILIZE=true`, `ENGINE_VIDEO_UPSCALER_SEAM_SMOOTH=true`, `ENGINE_VIDEO_UPSCALER_CAS_STRENGTH=0.55`, `ENGINE_VIDEO_UPSCALER_GRAIN_SIGMA=0.6`, `ENGINE_VIDEO_OUTPUT_BITRATE=6000000`, `ENGINE_WEBRTC_MIN_VIDEO_BITRATE=1500000`, `ENGINE_VIDEO_USE_NVENC=true`
- **Compile cache**: Keep `ENGINE_VIDEO_COMPILE_MODE=auto` and let `apps/api` inject per-GPU + per-resolution S3 presigned GET/PUT URLs (`ENGINE_VIDEO_COMPILE_CACHE_URL` / `ENGINE_VIDEO_COMPILE_CACHE_UPLOAD_URL`). Never share a `torch.compile` / Triton cache across different GPU architectures, models, or xVAE resolutions.
- **Hardware H.264 encode/decode**: `ENGINE_VIDEO_USE_NVENC=true` probes GStreamer `nvh264enc` (`spatial-aq=true`, `aq-strength=8`, 2s GOP) / `nvh264dec` (`libgstnvcodec.so`) on GeForce/Workstation/Ada GPUs and automatically falls back to `x264enc` (`tune=zerolatency`) / `avdec_h264` on datacenter GPUs without NVENC (B200, H100, H200) or CPU hosts.

#### Launch Override Examples

```bash
# RTX PRO 6000 Blackwell (default native 720p @ 16 FPS):
# No extra JOYOMNI_* overrides needed — _configure_gpu_joyomni_env() auto-tunes on warmup().
ENGINE_VIDEO_COMPILE_MODE=auto metamorph-engine

# B200 (native 720p @ 24 FPS or 30 FPS; requires flash-attn-4 installed in the image/venv):
JOYOMNI_FA4_ATTN=1 \
ENGINE_VIDEO_FPS=24 \
metamorph-engine
```

> **Voice-only (`ENGINE_ENABLE_VOICE=true ENGINE_ENABLE_VIDEO=false`)**: Seed-VC uses ~1.6 GB VRAM with CUDA graphs and runs real-time on any Ampere+ (`sm_80+`) CUDA GPU with ≥ 4 GB VRAM (including L4 and RTX 3050/3060/4060+).

### CI/CD (GitHub Actions -> Docker Hub)

[engine-docker.yml](../.github/workflows/engine-docker.yml) runs `pytest`, `ruff`, and `ty`, then builds and pushes the unified GPU image (`latest` on `main` / `engine-v*`, `dev` on `development`, plus short SHA and semver tags; PRs run tests and checks without building Docker images).

- **Required Secrets**: `DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN` (plus optional `SUBMODULES_TOKEN` if vendor submodules are private).
- **Optional Repository Variable**: `DOCKERHUB_IMAGE` (defaults to `metamorph-engine`).

### Container Runtime Contract (`apps/api`)

- **Image & CUDA**: Single unified image (`ENGINE_IMAGE_REPO:ENGINE_IMAGE_TAG`, CUDA 12.8+).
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
| `ENGINE_VIDEO_WIDTH` / `_HEIGHT` / `_FPS`                       | `1248` / `720` / `16`                          | Video streaming resolution and FPS (default native 720p on RTX PRO 6000)                                                                                  |
| `ENGINE_VIDEO_SCHEDULER_SHIFT`                                  | `5.159`                                        | FlowMatch discrete scheduler shift (matches distilled JoyAI training shift)                                                                               |
| `ENGINE_VIDEO_UPSCALER_CAS_STRENGTH` / `_GRAIN_SIGMA`           | `0.55` / `0.6`                                 | Unified Zero-SPAN FidelityFX CAS sharpening strength and subtle luma micro-grain sigma (applied identically at every resolution)                          |
| `ENGINE_VIDEO_MODEL_DIR` / `_CACHE_DIR`                         | `/models/checkpoints` / `/tmp/metamorph-cache` | Video checkpoint download directory and local compile cache directory                                                                                     |
| `ENGINE_VIDEO_COMPILE_CACHE_URL` / `_UPLOAD_URL`                | `None`                                         | Presigned S3 GET/PUT URLs for per-GPU, per-resolution `.tar.zst` compile-cache archives (minted automatically by `apps/api`)                              |
| `ENGINE_VIDEO_COMPILE_MODE`                                     | `auto`                                         | xVAE `torch.compile` mode (`auto`/`default`/`reduce-overhead`/`max-autotune-no-cudagraphs`/`none`); `auto` reuses seeded cache if present, else `default` |
| `ENGINE_VOICE_MODEL_DIR`                                        | `/models`                                      | Directory containing baked Seed-VC, pruned XLSR-L12, and LavaSR v2 weights                                                                                |
| `ENGINE_VOICE_SAMPLE_RATE` / `_OUTPUT_SAMPLE_RATE`              | `22050` / `48000`                              | Seed-VC internal rate and enhanced studio output rate (48 kHz via LavaSR v2)                                                                              |
| `ENGINE_VOICE_ENHANCE` / `_LAVASR_CUTOFF_HZ`                    | `true` / `8000`                                | Toggle direct 48 kHz LavaSR v2 BWE and configure its `FastLRMerge` crossover frequency (Hz; preserves real Seed-VC speech up to cutoff)                   |
| `ENGINE_VOICE_DENOISE_REFERENCE`                                | `false`                                        | Opt-in one-shot LavaSR v2 UL-UNAS denoising on noisy reference clips (disabled by default to preserve clean target speaker timbre)                        |
| `ENGINE_VOICE_DSP_ENABLED` / `_DSP_MODE`                        | `true` / `light`                               | Toggle post-conversion vocal DSP (`light` = transparent 80 Hz HPF + soft peak limiter; `studio` = full broadcast EQ + de-esser + compressor)              |
| `ENGINE_VOICE_DIFFUSION_STEPS`                                  | `15`                                           | Seed-VC live Euler ODE steps                                                                                                                              |
| `ENGINE_VOICE_CFG_RATE` / `_VAD_THRESHOLD`                      | `0.7` / `0.5`                                  | Classifier-free guidance rate and Silero VAD speech probability threshold (`0.0` disables gating)                                                         |
| `ENGINE_WEBRTC_AUDIO_BITRATE`                                   | `128000`                                       | Outgoing fullband Opus (`generic`) audio target bitrate (bps)                                                                                             |
| `ENGINE_WEBRTC_ICE_GATHER_TIMEOUT_S` / `_HEARTBEAT_TIMEOUT_S`   | `3.0` / `20.0`                                 | Max wait for ICE gathering before returning SDP answer, and DataChannel ping/heartbeat timeout                                                            |
| `ENGINE_WEBRTC_ICE_TRANSPORT_POLICY`                            | `all`                                          | `webrtcbin` ICE transport policy (`all` or `relay`)                                                                                                       |
| `ENGINE_WEBRTC_ABR_ENABLED` / `_MIN_VIDEO_BITRATE`              | `true` / `600000`                              | Enable RTCP/telemetry AIMD downlink video bitrate adaptation and minimum video bitrate floor (bps)                                                        |
| `ENGINE_WEBRTC_JITTER_BUFFER_MS` / `_OPUS_FEC_LOSS_PCT`         | `100` / `10`                                   | `webrtcbin` jitter buffer latency (ms) and baseline `opusenc` in-band FEC `packet-loss-percentage`                                                        |
| `ENGINE_AV_SYNC_ENABLED` / `_SAFETY_MARGIN_MS` / `_MAX_HOLD_MS` | `true` / `40.0` / `1500.0`                     | Engine-side `EngineAVSyncAligner` dual-track latency hold and pacing before GStreamer `appsrc`                                                            |

## Commands

Run from the repository root:

| Command                                              | Action                                            |
| :--------------------------------------------------- | :------------------------------------------------ |
| `uv sync --all-packages`                             | Sync workspace runtime and dev/test dependencies  |
| `uv sync --all-packages --extra gpu`                 | Install optional CUDA/ML packages on GPU hosts    |
| `uv run pytest -v`                                   | Run full CPU test suite (`ENGINE_BACKEND=mock`)   |
| `uv run --package metamorph-engine metamorph-engine` | Start the unified inference server                |
| `pnpm format:check && pnpm lint && pnpm typecheck`   | Full repo formatting, lint, and type verification |
