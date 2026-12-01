# syntax=docker/dockerfile:1.7
# Multi-target Dockerfile for metamorph-engine:
#   - mock  : Lightweight CPU mock image for local apps/api & apps/web dev
#   - voice : Slim CUDA 12.8 runtime image for voice-only instances (Seed-VC)
#   - full  : Full CUDA 12.8 devel image for RV2V + voice instances (JoyAI-Video-Edit + joyomni_ops + Seed-VC)
#
# Always build with the repository root as build context:
#   docker build -f apps/engine-py/Dockerfile --target full -t metamorph-engine:full .

FROM ghcr.io/astral-sh/uv:0.12 AS uv-bin

# ==============================================================================
# Stage 1: Lightweight CPU mock backend
# ==============================================================================
FROM python:3.12-slim AS mock

COPY --from=uv-bin /uv /uvx /usr/local/bin/

ENV DEBIAN_FRONTEND=noninteractive \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    ENGINE_BACKEND=mock \
    ENGINE_HOST=0.0.0.0 \
    ENGINE_PORT=8000

RUN --mount=type=cache,id=apt-debian-cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,id=apt-debian-lists,target=/var/lib/apt/lists,sharing=locked \
    rm -f /etc/apt/apt.conf.d/docker-clean \
    && apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl

WORKDIR /app

COPY pyproject.toml uv.lock .python-version ./
COPY packages/shared-py/pyproject.toml ./packages/shared-py/pyproject.toml
COPY apps/engine-py/pyproject.toml ./apps/engine-py/pyproject.toml

RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-workspace --package metamorph-engine

COPY apps/engine-py/docker/entrypoint.sh ./docker/entrypoint.sh
COPY apps/engine-py/scripts ./scripts
RUN chmod +x /app/docker/entrypoint.sh /app/scripts/download_models.sh /app/scripts/prewarm_cache.sh /app/scripts/prune_xlsr.py /app/scripts/optimize_voice_checkpoints.py

COPY packages/shared-py/src ./packages/shared-py/src
COPY apps/engine-py/src ./apps/engine-py/src

RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --inexact --package metamorph-engine

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${ENGINE_PORT}/health" >/dev/null || exit 1

ENTRYPOINT ["/app/docker/entrypoint.sh"]

# ==============================================================================
# Stage 2a: Voice-only builder (Python 3.12 slim + cu128 PyTorch + pruned weights)
# ==============================================================================
FROM python:3.12-slim AS voice-builder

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
        ca-certificates

WORKDIR /app

# 1) Create venv and install heavy pinned CUDA/PyTorch/voice stack BEFORE reading uv.lock
RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    uv venv /app/.venv \
    && uv pip install --python /app/.venv/bin/python \
        --extra-index-url https://download.pytorch.org/whl/cu128 \
        --index-strategy unsafe-best-match \
        torch==2.9.1+cu128 \
        torchaudio==2.9.1+cu128 \
        av==13.1.0 \
        einops==0.8.2 \
        "huggingface-hub>=0.28.1,<1.0" \
        munch==4.0.0 \
        pyyaml>=6.0.2 \
        scipy>=1.13.0 \
        transformers==4.46.3

# 2) Bake pruned XLSR-L12 + stripped full-precision Seed-VC checkpoints (independent of uv.lock & src/)
ARG BUNDLE_VOICE_WEIGHTS=1
COPY apps/engine-py/scripts ./scripts

RUN --mount=type=cache,id=hf-cache,target=/root/.cache/huggingface \
    chmod +x /app/scripts/download_models.sh /app/scripts/prewarm_cache.sh /app/scripts/prune_xlsr.py /app/scripts/optimize_voice_checkpoints.py \
    && mkdir -p /app/bundled_models \
    && if [ "${BUNDLE_VOICE_WEIGHTS}" = "1" ]; then \
        ENGINE_VOICE_CACHE_DIR=/app/bundled_models/seed-vc \
        /app/scripts/download_models.sh --voice --skip-campplus --prune-xlsr --remove-unpruned-xlsr --optimize-voice-ckpts; \
    fi

# 3) Sync remaining locked runtime deps without clobbering pinned CUDA/PyTorch wheels, then prune .venv
RUN --mount=type=bind,source=pyproject.toml,target=/app/pyproject.toml \
    --mount=type=bind,source=uv.lock,target=/app/uv.lock \
    --mount=type=bind,source=.python-version,target=/app/.python-version \
    --mount=type=bind,source=packages/shared-py/pyproject.toml,target=/app/packages/shared-py/pyproject.toml \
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
    && find /app/.venv/lib/python3.12/site-packages -type f -name '*.pyc' -delete

# ==============================================================================
# Stage 2b: Voice-only runtime image (Seed-VC on python:3.12-slim + cu128 wheels)
# ==============================================================================
FROM python:3.12-slim AS voice

ENV DEBIAN_FRONTEND=noninteractive \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    ENGINE_BACKEND=gpu \
    ENGINE_ASYNC_STARTUP=true \
    ENGINE_ENABLE_VOICE=true \
    ENGINE_ENABLE_VIDEO=false \
    ENGINE_VENDOR_DIR=/app/vendor \
    ENGINE_HOST=0.0.0.0 \
    ENGINE_PORT=8000

RUN --mount=type=cache,id=apt-debian-cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,id=apt-debian-lists,target=/var/lib/apt/lists,sharing=locked \
    rm -f /etc/apt/apt.conf.d/docker-clean \
    && apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl

WORKDIR /app

# Coldest / largest layers first
COPY --from=voice-builder /app/bundled_models /app/bundled_models
COPY --from=voice-builder /app/.venv /app/.venv
COPY vendor/seed-vc ./vendor/seed-vc
COPY apps/engine-py/docker/entrypoint.sh ./docker/entrypoint.sh
COPY apps/engine-py/scripts ./scripts

RUN chmod +x /app/docker/entrypoint.sh /app/scripts/download_models.sh /app/scripts/prewarm_cache.sh /app/scripts/prune_xlsr.py /app/scripts/optimize_voice_checkpoints.py \
    && mkdir -p /models

# Hottest source layers last (editable install only adds ~20 KB metadata on top of cached .venv)
COPY packages/shared-py/pyproject.toml ./packages/shared-py/pyproject.toml
COPY apps/engine-py/pyproject.toml ./apps/engine-py/pyproject.toml
COPY packages/shared-py/src ./packages/shared-py/src
COPY apps/engine-py/src ./apps/engine-py/src

RUN --mount=from=uv-bin,source=/uv,target=/usr/local/bin/uv \
    --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    UV_LINK_MODE=copy uv pip install --python /app/.venv/bin/python --no-deps \
        --editable ./packages/shared-py \
        --editable ./apps/engine-py \
    && python -c "import torch, torchaudio, transformers, av, scipy, einops, munch, yaml, huggingface_hub, metamorph_engine"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${ENGINE_PORT}/health" >/dev/null || exit 1

ENTRYPOINT ["/app/docker/entrypoint.sh"]

# ==============================================================================
# Stage 3: Full GPU builder (CUDA 12.8 devel + joyomni_ops + optional kernels)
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
        libglib2.0-0 \
        ninja-build

WORKDIR /app

# 1) Python 3.12 + heavy pinned PyTorch/CUDA/ML stack (immune to MAX_JOBS, CUDA_ARCHS, and uv.lock)
RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    uv python install 3.12 \
    && uv venv /app/.venv --python 3.12 \
    && uv pip install --python /app/.venv/bin/python \
        --extra-index-url https://download.pytorch.org/whl/cu128 \
        --index-strategy unsafe-best-match \
        torch==2.9.1+cu128 \
        torchvision==0.24.1+cu128 \
        torchaudio==2.9.1+cu128 \
        transformers==5.20.2 \
        peft==0.21.2 \
        accelerate==1.15.0 \
        diffusers==0.37.1 \
        einops==0.8.2 \
        numpy==2.2.6 \
        pillow==12.2.0 \
        opencv-python-headless==4.13.0.92 \
        av==13.1.0 \
        loguru==0.7.3 \
        huggingface-hub>=0.28.1 \
        munch==4.0.0 \
        pyyaml>=6.0.2 \
        scipy>=1.13.0 \
        "nvidia-nvjpeg-cu12>=12.3.5,<13" \
        ninja==1.13.0 \
        packaging \
        "setuptools<82" \
        wheel

# 2) Build joyomni_ops (FP8 GEMM via pinned CUTLASS commit dcf215af when BUILD_FP8=1)
# Default targets sm_120a (RTX 5090 / RTX PRO 6000 Blackwell)
ARG CUDA_ARCHS="120a"
ARG BUILD_FP8=1
ARG MAX_JOBS=8
COPY vendor/JoyAI-Video-Edit/deploy/joyomni_ops /tmp/joyomni_ops

RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    if [ "${BUILD_FP8}" = "1" ]; then \
        git clone --filter=blob:none https://github.com/NVIDIA/cutlass.git /tmp/cutlass \
        && git -C /tmp/cutlass checkout dcf215af \
        && MAX_JOBS="${MAX_JOBS}" \
           JOYOMNI_OPS_CUTLASS_DIR=/tmp/cutlass \
           JOYOMNI_OPS_CUDA_ARCHS="${CUDA_ARCHS}" \
           uv pip install --python /app/.venv/bin/python --no-build-isolation --no-deps /tmp/joyomni_ops \
        && rm -rf /tmp/cutlass; \
    else \
        MAX_JOBS="${MAX_JOBS}" \
        JOYOMNI_OPS_NO_FP8=1 \
        JOYOMNI_OPS_CUDA_ARCHS="${CUDA_ARCHS}" \
        uv pip install --python /app/.venv/bin/python --no-build-isolation --no-deps /tmp/joyomni_ops; \
    fi \
    && rm -rf /tmp/joyomni_ops

# 3) Optional SageAttention 2.2.0 (scoped below joyomni_ops so patch/flag changes never rebuild CUTLASS)
ARG INSTALL_SAGE_ATTN=1
ARG SAGE_CUDA_ARCH_LIST="12.0"
ARG SAGE_EXT_PARALLEL=1
COPY vendor/JoyAI-Video-Edit/deploy/sageattention-cudagraph-stream.patch /tmp/sageattention-cudagraph-stream.patch

RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    if [ "${INSTALL_SAGE_ATTN}" = "1" ]; then \
        git clone https://github.com/thu-ml/SageAttention.git /tmp/SageAttention \
        && cd /tmp/SageAttention \
        && git checkout d1a57a546c3d395b1ffcbeecc66d81db76f3b4b5 \
        && git apply /tmp/sageattention-cudagraph-stream.patch \
        && MAX_JOBS="${MAX_JOBS}" \
           TORCH_CUDA_ARCH_LIST="${SAGE_CUDA_ARCH_LIST}" \
           EXT_PARALLEL="${SAGE_EXT_PARALLEL}" \
           NVCC_APPEND_FLAGS="--threads ${MAX_JOBS}" \
           uv pip install --python /app/.venv/bin/python --no-build-isolation --no-deps . \
        && cd /app \
        && rm -rf /tmp/SageAttention; \
    fi \
    && rm -f /tmp/sageattention-cudagraph-stream.patch

# 4) Optional flash-attn-4 (recommended for B200 / sm_100)
ARG INSTALL_FA4=0
RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    if [ "${INSTALL_FA4}" = "1" ]; then \
        uv pip install --python /app/.venv/bin/python \
            flash-attn-4==4.0.0b13 \
            nvidia-cutlass-dsl==4.5.1 \
            quack-kernels==0.4.1 \
            apache-tvm-ffi==0.1.12; \
    fi

# 5) Sync remaining locked runtime deps from uv.lock without clobbering pinned numpy/pillow/CUDA wheels, then prune
RUN --mount=type=bind,source=pyproject.toml,target=/app/pyproject.toml \
    --mount=type=bind,source=uv.lock,target=/app/uv.lock \
    --mount=type=bind,source=.python-version,target=/app/.python-version \
    --mount=type=bind,source=packages/shared-py/pyproject.toml,target=/app/packages/shared-py/pyproject.toml \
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
    && rm -rf \
        /app/.venv/lib/python3.12/site-packages/torch/test \
        /app/.venv/lib/python3.12/site-packages/torch/share \
    && find /app/.venv/lib/python3.12/site-packages -type f -name '*.a' -delete \
    && find /app/.venv/lib/python3.12/site-packages -type d -name '__pycache__' -prune -exec rm -rf {} + \
    && find /app/.venv/lib/python3.12/site-packages -type f -name '*.pyc' -delete

# ==============================================================================
# Stage 4: Final full GPU image (JoyAI-Video-Edit + Seed-VC on ubuntu:22.04)
# ==============================================================================
FROM ubuntu:22.04 AS full

ENV DEBIAN_FRONTEND=noninteractive \
    UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    PATH="/app/.venv/bin:$PATH" \
    LD_LIBRARY_PATH="/app/.venv/lib/python3.12/site-packages/nvidia/cuda_runtime/lib:/app/.venv/lib/python3.12/site-packages/nvidia/cublas/lib:/app/.venv/lib/python3.12/site-packages/nvidia/cudnn/lib:/app/.venv/lib/python3.12/site-packages/nvidia/nvjpeg/lib:/app/.venv/lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib:/app/.venv/lib/python3.12/site-packages/nvidia/nvjitlink/lib:/app/.venv/lib/python3.12/site-packages/torch/lib" \
    PYTHONUNBUFFERED=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    ENGINE_BACKEND=gpu \
    ENGINE_ASYNC_STARTUP=true \
    ENGINE_ENABLE_VOICE=true \
    ENGINE_ENABLE_VIDEO=true \
    ENGINE_VENDOR_DIR=/app/vendor \
    ENGINE_HOST=0.0.0.0 \
    ENGINE_PORT=8000

RUN --mount=type=cache,id=apt-ubuntu22-cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,id=apt-ubuntu22-lists,target=/var/lib/apt/lists,sharing=locked \
    rm -f /etc/apt/apt.conf.d/docker-clean \
    && apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        g++ \
        gcc \
        libglib2.0-0 \
        zstd

WORKDIR /app

# Coldest / largest layers first
COPY --from=full-builder /opt/uv-python /opt/uv-python
COPY --from=full-builder /app/.venv /app/.venv
COPY vendor/seed-vc ./vendor/seed-vc
COPY vendor/JoyAI-Video-Edit/deploy ./vendor/JoyAI-Video-Edit/deploy
COPY apps/engine-py/docker/entrypoint.sh ./docker/entrypoint.sh
COPY apps/engine-py/scripts ./scripts

RUN chmod +x /app/docker/entrypoint.sh /app/scripts/download_models.sh /app/scripts/prewarm_cache.sh /app/scripts/prune_xlsr.py /app/scripts/optimize_voice_checkpoints.py \
    && mkdir -p /models

# Hottest source layers last (editable install only adds ~20 KB metadata on top of cached .venv)
COPY packages/shared-py/pyproject.toml ./packages/shared-py/pyproject.toml
COPY apps/engine-py/pyproject.toml ./apps/engine-py/pyproject.toml
COPY packages/shared-py/src ./packages/shared-py/src
COPY apps/engine-py/src ./apps/engine-py/src

ARG INSTALL_SAGE_ATTN=1
RUN --mount=from=uv-bin,source=/uv,target=/usr/local/bin/uv \
    --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    UV_LINK_MODE=copy uv pip install --python /app/.venv/bin/python --no-deps \
        --editable ./packages/shared-py \
        --editable ./apps/engine-py \
    && python -c "import ctypes, torch, torchvision, torchaudio, transformers, diffusers, av, cv2, numpy, PIL, scipy, metamorph_engine, joyomni_ops; assert numpy.__version__ == '2.2.6' and PIL.__version__ == '12.2.0'; ctypes.CDLL('libnvjpeg.so.12'); print('full runtime ok:', torch.__version__, numpy.__version__, PIL.__version__)" \
    && if [ "${INSTALL_SAGE_ATTN}" = "1" ]; then python -c "import sageattention"; fi

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=5 \
    CMD curl -fsS "http://127.0.0.1:${ENGINE_PORT}/health" >/dev/null || exit 1

ENTRYPOINT ["/app/docker/entrypoint.sh"]
