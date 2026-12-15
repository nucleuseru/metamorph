# syntax=docker/dockerfile:1.7
# Multi-target Dockerfile for metamorph-engine (CUDA 12.8):
#   - voice : Slim CUDA 12.8 runtime image for voice-only instances (Seed-VC)
#   - full  : Full CUDA 12.8 runtime image for voice + video instances (JoyAI-Video-Edit + Seed-VC)
#
# Always build with the repository root as build context:
#   docker build -f apps/engine-py/Dockerfile --target full -t metamorph-engine:full .

FROM ghcr.io/astral-sh/uv:0.12 AS uv-bin

# ==============================================================================
# Stage 1a: Voice-only GPU builder (Python 3.12 bookworm + cu128 PyTorch + PyGObject)
# ==============================================================================
FROM python:3.12-slim-bookworm AS voice-builder

COPY --from=uv-bin /uv /uvx /usr/local/bin/

ENV DEBIAN_FRONTEND=noninteractive \
    UV_PYTHON_PREFERENCE=only-system \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

RUN --mount=type=cache,id=apt-debian-cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,id=apt-debian-lists,target=/var/lib/apt/lists,sharing=locked \
    rm -f /etc/apt/apt.conf.d/docker-clean \
    && apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        libcairo2-dev \
        libgirepository1.0-dev \
        libglib2.0-dev \
        meson \
        ninja-build \
        pkg-config

WORKDIR /app

# 1) Create venv and install heavy pinned CUDA/PyTorch/voice/PyGObject stack BEFORE reading uv.lock
RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    uv venv /app/.venv \
    && uv pip install --python /app/.venv/bin/python \
        --extra-index-url https://download.pytorch.org/whl/cu128 \
        --index-strategy unsafe-best-match \
        torch==2.9.1+cu128 \
        torchaudio==2.9.1+cu128 \
        PyGObject==3.50.0 \
        einops==0.8.2 \
        "huggingface-hub>=0.28.1,<1.0" \
        munch==4.0.0 \
        pyyaml>=6.0.2 \
        scipy>=1.13.0 \
        "silero-vad>=5.1.2" \
        transformers==4.46.3

# 2) Bake pruned XLSR-L12 + stripped FP16 Seed-VC DiT (with FP32 HiFT) into /models
COPY apps/engine-py/scripts/prepare_voice_models.py ./scripts/prepare_voice_models.py

RUN --mount=type=cache,id=hf-cache,target=/root/.cache/huggingface \
    python /app/scripts/prepare_voice_models.py --dest /models

# 3) Sync remaining locked runtime deps without clobbering pinned CUDA/PyTorch wheels, then prune .venv
RUN --mount=type=bind,source=pyproject.toml,target=/app/pyproject.toml \
    --mount=type=bind,source=uv.lock,target=/app/uv.lock \
    --mount=type=bind,source=.python-version,target=/app/.python-version \
    --mount=type=bind,source=apps/engine-py/pyproject.toml,target=/app/apps/engine-py/pyproject.toml \
    --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    uv export --frozen --no-dev --no-emit-workspace --no-hashes --no-header --no-annotate \
        --package metamorph-engine \
    | python -c 'import importlib.metadata, re, sys; norm = lambda s: re.sub(r"[-_.]+", "-", s).lower(); installed = {norm(d.metadata["Name"]) for d in importlib.metadata.distributions() if d.metadata.get("Name")}; [print(s) for line in sys.stdin if (s := line.strip()) and not s.startswith("#") and (s.startswith("-") or norm(re.split(r"[=<>!~;@\s\[]", s, maxsplit=1)[0]) not in installed)]' \
    > /tmp/workspace-reqs.txt \
    && if [ -s /tmp/workspace-reqs.txt ]; then \
        uv pip install --python /app/.venv/bin/python --no-deps -r /tmp/workspace-reqs.txt; \
    fi \
    && rm -f /tmp/workspace-reqs.txt \
    && (uv pip uninstall --python /app/.venv/bin/python triton || true) \
    && rm -rf \
        /app/.venv/lib/python3.12/site-packages/torch/include \
        /app/.venv/lib/python3.12/site-packages/torch/test \
        /app/.venv/lib/python3.12/site-packages/torch/share \
        /app/.venv/lib/python3.12/site-packages/nvidia/*/include \
        /app/.venv/lib/python3.12/site-packages/nvidia/*/bin \
    && find /app/.venv/lib/python3.12/site-packages -type f -name '*.a' -delete \
    && find /app/.venv/lib/python3.12/site-packages -type d -name '__pycache__' -prune -exec rm -rf {} + \
    && find /app/.venv/lib/python3.12/site-packages -type f -name '*.pyc' -delete \
    && python -c "import torch, torchaudio, silero_vad"

# ==============================================================================
# Stage 1b: Voice-only GPU runtime image (Seed-VC + GStreamer WebRTC on bookworm)
# ==============================================================================
FROM python:3.12-slim-bookworm AS voice

ENV DEBIAN_FRONTEND=noninteractive \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    ENGINE_ASYNC_STARTUP=true \
    ENGINE_ENABLE_VOICE=true \
    ENGINE_ENABLE_VIDEO=false \
    ENGINE_VENDOR_DIR=/app/vendor \
    ENGINE_VOICE_MODEL_DIR=/models \
    ENGINE_HOST=0.0.0.0 \
    ENGINE_PORT=8000

RUN --mount=type=cache,id=apt-debian-cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,id=apt-debian-lists,target=/var/lib/apt/lists,sharing=locked \
    rm -f /etc/apt/apt.conf.d/docker-clean \
    && apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        gir1.2-glib-2.0 \
        gir1.2-gst-plugins-bad-1.0 \
        gir1.2-gst-plugins-base-1.0 \
        gir1.2-gstreamer-1.0 \
        gstreamer1.0-nice \
        gstreamer1.0-plugins-bad \
        gstreamer1.0-plugins-base \
        gstreamer1.0-plugins-good \
        libcairo2 \
        libgirepository-1.0-1

WORKDIR /app

# Coldest / largest layers first
COPY --from=voice-builder /models /models
COPY --from=voice-builder /app/.venv /app/.venv
COPY vendor/seed-vc/modules ./vendor/seed-vc/modules
COPY vendor/seed-vc/campplus_cn_common.bin ./vendor/seed-vc/campplus_cn_common.bin
COPY vendor/seed-vc/configs/hifigan.yml ./vendor/seed-vc/configs/hifigan.yml
COPY vendor/seed-vc/configs/presets/config_dit_mel_seed_uvit_xlsr_tiny.yml ./vendor/seed-vc/configs/presets/config_dit_mel_seed_uvit_xlsr_tiny.yml

# Hottest source layers last (editable install only adds ~20 KB metadata on top of cached .venv)
COPY apps/engine-py/pyproject.toml ./apps/engine-py/pyproject.toml
COPY apps/engine-py/src ./apps/engine-py/src

RUN --mount=from=uv-bin,source=/uv,target=/usr/local/bin/uv \
    --mount=type=bind,source=pyproject.toml,target=/app/pyproject.toml \
    --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    UV_LINK_MODE=copy uv pip install --python /app/.venv/bin/python --no-deps \
        --editable ./apps/engine-py \
    && python -c "from pathlib import Path; import gc, torch, torchaudio, transformers, scipy, einops, munch, yaml, metamorph_engine, metamorph_engine.main; from metamorph_engine.webrtc.runtime import GstRuntime, is_gstreamer_available; assert is_gstreamer_available(); rt = GstRuntime.get(); assert all(rt.Gst.ElementFactory.find(x) is not None for x in ('webrtcbin', 'dtlssrtpenc', 'dtlssrtpdec', 'sctpenc', 'sctpdec', 'nicesrc', 'nicesink', 'opusenc', 'opusdec', 'rtpopuspay', 'rtpopusdepay')); res, msg = rt.GstSdp.SDPMessage.new_from_text('v=0\r\no=- 1 2 IN IP4 127.0.0.1\r\ns=-\r\nt=0 0\r\n'); assert res == rt.GstSdp.SDPResult.OK; d = rt.GstWebRTC.WebRTCSessionDescription.new(rt.GstWebRTC.WebRTCSDPType.OFFER, msg).copy(); assert 'v=0' in d.sdp.as_text(); del d, msg; gc.collect(); GstRuntime.stop_if_running(); assert Path('/app/vendor/seed-vc/configs/hifigan.yml').is_file()"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${ENGINE_PORT}/health" >/dev/null || exit 1

ENTRYPOINT ["metamorph-engine"]

# ==============================================================================
# Stage 2a: Full GPU builder (CUDA 12.8 devel + joyomni_ops + SageAttention + voice/video)
# ==============================================================================
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04 AS full-builder

COPY --from=uv-bin /uv /uvx /usr/local/bin/

ENV DEBIAN_FRONTEND=noninteractive \
    UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    UV_PYTHON_PREFERENCE=only-managed \
    UV_LINK_MODE=copy \
    CUDA_HOME=/usr/local/cuda \
    PATH="/app/.venv/bin:$PATH"

RUN --mount=type=cache,id=apt-ubuntu22-cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,id=apt-ubuntu22-lists,target=/var/lib/apt/lists,sharing=locked \
    rm -f /etc/apt/apt.conf.d/docker-clean \
    && apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        cmake \
        curl \
        git \
        libcairo2-dev \
        libgirepository1.0-dev \
        libglib2.0-0 \
        libglib2.0-dev \
        meson \
        ninja-build \
        pkg-config

WORKDIR /app

# 1) Python 3.12 + heavy pinned PyTorch/CUDA/video+voice/PyGObject ML stack
RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    uv python install 3.12 \
    && uv venv /app/.venv --python 3.12 \
    && uv pip install --python /app/.venv/bin/python \
        --extra-index-url https://download.pytorch.org/whl/cu128 \
        --index-strategy unsafe-best-match \
        torch==2.9.1+cu128 \
        torchvision==0.24.1+cu128 \
        torchaudio==2.9.1+cu128 \
        PyGObject==3.50.0 \
        transformers==5.20.2 \
        accelerate==1.15.0 \
        diffusers==0.37.1 \
        einops==0.8.2 \
        numpy==2.2.6 \
        pillow==12.2.0 \
        opencv-python-headless==4.13.0.92 \
        loguru==0.7.3 \
        huggingface-hub>=0.28.1 \
        hf-xet>=1.1.0 \
        munch==4.0.0 \
        pyyaml>=6.0.2 \
        scipy>=1.13.0 \
        "silero-vad>=5.1.2" \
        ninja==1.13.0 \
        packaging \
        "setuptools<82" \
        wheel

# 2) Build joyomni_ops (FP8 GEMM via pinned CUTLASS commit dcf215af) for Ada/Hopper/Blackwell (sm_89+)
ARG MAX_JOBS=8
ARG JOYOMNI_OPS_CUDA_ARCHS="89;90a;100a;120a"
COPY vendor/JoyAI-Video-Edit/deploy/joyomni_ops /tmp/joyomni_ops
COPY apps/engine-py/patches/joyomni_ops-broadcast-norm.patch /tmp/joyomni_ops-broadcast-norm.patch

RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    cd /tmp/joyomni_ops \
    && git apply /tmp/joyomni_ops-broadcast-norm.patch \
    && cd /app \
    && git clone --filter=blob:none https://github.com/NVIDIA/cutlass.git /tmp/cutlass \
    && git -C /tmp/cutlass checkout dcf215af \
    && MAX_JOBS="${MAX_JOBS}" \
       JOYOMNI_OPS_CUTLASS_DIR=/tmp/cutlass \
       JOYOMNI_OPS_CUDA_ARCHS="${JOYOMNI_OPS_CUDA_ARCHS}" \
       uv pip install --python /app/.venv/bin/python --no-build-isolation --no-deps /tmp/joyomni_ops \
    && rm -rf /tmp/cutlass /tmp/joyomni_ops /tmp/joyomni_ops-broadcast-norm.patch

# 3) SageAttention 2.2.0 for GeForce GPUs (sm_89 RTX 4090 / sm_120 RTX 5090; datacenter uses SDPA)
ARG SAGE_EXT_PARALLEL=1
ARG SAGE_NVCC_THREADS=1
ARG SAGE_CUDA_ARCH_LIST="8.9;12.0"
COPY vendor/JoyAI-Video-Edit/deploy/sageattention-cudagraph-stream.patch /tmp/sageattention-cudagraph-stream.patch

RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    git clone https://github.com/thu-ml/SageAttention.git /tmp/SageAttention \
    && cd /tmp/SageAttention \
    && git checkout d1a57a546c3d395b1ffcbeecc66d81db76f3b4b5 \
    && git apply /tmp/sageattention-cudagraph-stream.patch \
    && MAX_JOBS="${MAX_JOBS}" \
       TORCH_CUDA_ARCH_LIST="${SAGE_CUDA_ARCH_LIST}" \
       EXT_PARALLEL="${SAGE_EXT_PARALLEL}" \
       NVCC_APPEND_FLAGS="--threads ${SAGE_NVCC_THREADS}" \
       uv pip install --python /app/.venv/bin/python --no-build-isolation --no-deps . \
    && cd /app \
    && rm -rf /tmp/SageAttention /tmp/sageattention-cudagraph-stream.patch

# 4) Sync remaining locked runtime deps from uv.lock without clobbering pinned numpy/pillow/CUDA wheels, then prune
RUN --mount=type=bind,source=pyproject.toml,target=/app/pyproject.toml \
    --mount=type=bind,source=uv.lock,target=/app/uv.lock \
    --mount=type=bind,source=.python-version,target=/app/.python-version \
    --mount=type=bind,source=apps/engine-py/pyproject.toml,target=/app/apps/engine-py/pyproject.toml \
    --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    uv export --frozen --no-dev --no-emit-workspace --no-hashes --no-header --no-annotate \
        --package metamorph-engine \
    | python -c 'import importlib.metadata, re, sys; norm = lambda s: re.sub(r"[-_.]+", "-", s).lower(); installed = {norm(d.metadata["Name"]) for d in importlib.metadata.distributions() if d.metadata.get("Name")}; [print(s) for line in sys.stdin if (s := line.strip()) and not s.startswith("#") and (s.startswith("-") or norm(re.split(r"[=<>!~;@\s\[]", s, maxsplit=1)[0]) not in installed)]' \
    > /tmp/workspace-reqs.txt \
    && if [ -s /tmp/workspace-reqs.txt ]; then \
        uv pip install --python /app/.venv/bin/python --no-deps -r /tmp/workspace-reqs.txt; \
    fi \
    && rm -f /tmp/workspace-reqs.txt \
    && (uv pip uninstall --python /app/.venv/bin/python setuptools wheel || true) \
    && rm -rf \
        /app/.venv/lib/python3.12/site-packages/torch/include \
        /app/.venv/lib/python3.12/site-packages/torch/test \
        /app/.venv/lib/python3.12/site-packages/torch/share \
        /app/.venv/lib/python3.12/site-packages/nvidia/*/include \
        /app/.venv/lib/python3.12/site-packages/nvidia/*/bin \
        /opt/uv-python/*/lib/python3.12/test \
        /opt/uv-python/*/lib/python3.12/idlelib \
        /opt/uv-python/*/lib/python3.12/tkinter \
        /opt/uv-python/*/lib/python3.12/ensurepip \
    && find /app/.venv/lib/python3.12/site-packages /opt/uv-python -type f -name '*.a' -delete \
    && find /app/.venv/lib/python3.12/site-packages /opt/uv-python -type d -name '__pycache__' -prune -exec rm -rf {} + \
    && find /app/.venv/lib/python3.12/site-packages /opt/uv-python -type f -name '*.pyc' -delete \
    && python -c "import os, shutil; from huggingface_hub import hf_hub_download; os.makedirs('/models', exist_ok=True); src = hf_hub_download(repo_id='Phips/2xNomosUni_span_multijpg', filename='2xNomosUni_span_multijpg.safetensors'); shutil.copyfile(src, '/models/span_x2.safetensors')" \
    && python -c "import torch, torchvision, torchaudio, joyomni_ops, silero_vad"

# ==============================================================================
# Stage 2b: Final full GPU runtime image (JoyAI-Video-Edit + Seed-VC on ubuntu:22.04)
# ==============================================================================
FROM ubuntu:22.04 AS full

ENV DEBIAN_FRONTEND=noninteractive \
    UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    PATH="/app/.venv/bin:$PATH" \
    LD_LIBRARY_PATH="/app/.venv/lib/python3.12/site-packages/nvidia/cuda_runtime/lib:/app/.venv/lib/python3.12/site-packages/nvidia/cublas/lib:/app/.venv/lib/python3.12/site-packages/nvidia/cudnn/lib:/app/.venv/lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib:/app/.venv/lib/python3.12/site-packages/nvidia/nvjitlink/lib:/app/.venv/lib/python3.12/site-packages/torch/lib" \
    PYTHONUNBUFFERED=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,video \
    HF_XET_HIGH_PERFORMANCE=1 \
    ENGINE_ASYNC_STARTUP=true \
    ENGINE_ENABLE_VOICE=true \
    ENGINE_ENABLE_VIDEO=true \
    ENGINE_VENDOR_DIR=/app/vendor \
    ENGINE_VOICE_MODEL_DIR=/models \
    ENGINE_VIDEO_MODEL_DIR=/models/checkpoints \
    ENGINE_HOST=0.0.0.0 \
    ENGINE_PORT=8000 \
    JOYOMNI_PE_BACKEND=none \
    JOYOMNI_FP8_IMG=1 \
    JOYOMNI_FP8_TXT=1 \
    JOYOMNI_CUDA_GRAPH=1 \
    JOYOMNI_CACHE_ROOT=/tmp/metamorph-cache \
    TORCHINDUCTOR_CACHE_DIR=/tmp/metamorph-cache/torchinductor \
    TRITON_CACHE_DIR=/tmp/metamorph-cache/triton \
    CUDA_CACHE_PATH=/tmp/metamorph-cache/nv_compute \
    TORCHINDUCTOR_FX_GRAPH_CACHE=1 \
    PYTORCH_ALLOC_CONF=expandable_segments:True

RUN --mount=type=cache,id=apt-ubuntu22-cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,id=apt-ubuntu22-lists,target=/var/lib/apt/lists,sharing=locked \
    rm -f /etc/apt/apt.conf.d/docker-clean \
    && apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        g++ \
        gcc \
        gir1.2-glib-2.0 \
        gir1.2-gst-plugins-bad-1.0 \
        gir1.2-gst-plugins-base-1.0 \
        gir1.2-gstreamer-1.0 \
        gstreamer1.0-libav \
        gstreamer1.0-nice \
        gstreamer1.0-plugins-bad \
        gstreamer1.0-plugins-base \
        gstreamer1.0-plugins-good \
        gstreamer1.0-plugins-ugly \
        gstreamer1.0-tools \
        libcairo2 \
        libgirepository-1.0-1 \
        libglib2.0-0 \
        zstd

WORKDIR /app

# Coldest / largest layers first
COPY --from=voice-builder /models /models
COPY --from=full-builder /models/span_x2.safetensors /models/span_x2.safetensors
COPY --from=full-builder /opt/uv-python /opt/uv-python
COPY --from=full-builder /app/.venv /app/.venv
COPY vendor/seed-vc/modules ./vendor/seed-vc/modules
COPY vendor/seed-vc/campplus_cn_common.bin ./vendor/seed-vc/campplus_cn_common.bin
COPY vendor/seed-vc/configs/hifigan.yml ./vendor/seed-vc/configs/hifigan.yml
COPY vendor/seed-vc/configs/presets/config_dit_mel_seed_uvit_xlsr_tiny.yml ./vendor/seed-vc/configs/presets/config_dit_mel_seed_uvit_xlsr_tiny.yml
COPY vendor/JoyAI-Video-Edit/deploy ./vendor/JoyAI-Video-Edit/deploy

RUN rm -rf /app/vendor/JoyAI-Video-Edit/deploy/joyomni_ops /app/vendor/JoyAI-Video-Edit/deploy/*.patch \
    && mkdir -p /models/checkpoints /tmp/metamorph-cache

# Hottest source layers last (editable install only adds ~20 KB metadata on top of cached .venv)
COPY apps/engine-py/pyproject.toml ./apps/engine-py/pyproject.toml
COPY apps/engine-py/src ./apps/engine-py/src

RUN --mount=from=uv-bin,source=/uv,target=/usr/local/bin/uv \
    --mount=type=bind,source=pyproject.toml,target=/app/pyproject.toml \
    --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    UV_LINK_MODE=copy uv pip install --python /app/.venv/bin/python --no-deps \
        --editable ./apps/engine-py \
    && python -c "from pathlib import Path; import gc, torch, torchvision, torchaudio, transformers, diffusers, cv2, numpy, PIL, scipy, munch, metamorph_engine, metamorph_engine.main, joyomni_ops, sageattention; from metamorph_engine.webrtc.codecs import extract_i420_from_sample, make_i420_gst_buffer; from metamorph_engine.webrtc.runtime import GstRuntime, is_gstreamer_available; assert is_gstreamer_available(); rt = GstRuntime.get(); assert all(rt.Gst.ElementFactory.find(x) is not None for x in ('webrtcbin', 'dtlssrtpenc', 'dtlssrtpdec', 'sctpenc', 'sctpdec', 'nicesrc', 'nicesink', 'x264enc', 'avdec_h264', 'rtph264pay', 'rtph264depay', 'aspectratiocrop', 'opusenc', 'opusdec', 'rtpopuspay', 'rtpopusdepay')); crop = rt.Gst.ElementFactory.make('aspectratiocrop', None); rt.Gst.util_set_object_arg(crop, 'aspect-ratio', '16/9'); frame = numpy.zeros((180, 160), dtype=numpy.uint8); buf = make_i420_gst_buffer(rt.Gst, rt.GstVideo, frame, 160, 120, 0, 66000000); caps = rt.Gst.Caps.from_string('video/x-raw,format=I420,width=160,height=120,framerate=15/1'); out = extract_i420_from_sample(rt.Gst.Sample.new(buf, caps, None, None), rt.Gst, rt.GstVideo); assert out is not None and out[1:] == (160, 120); del out, buf, crop; gc.collect(); version = rt.Gst.version_string(); GstRuntime.stop_if_running(); assert Path('/usr/lib/x86_64-linux-gnu/gstreamer-1.0/libgstnvcodec.so').is_file(); assert Path('/app/vendor/seed-vc/configs/hifigan.yml').is_file(); assert numpy.__version__ == '2.2.6' and PIL.__version__ == '12.2.0'; print('full runtime ok:', torch.__version__, version, numpy.__version__, PIL.__version__)"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=5 \
    CMD curl -fsS "http://127.0.0.1:${ENGINE_PORT}/health" >/dev/null || exit 1

ENTRYPOINT ["metamorph-engine"]
