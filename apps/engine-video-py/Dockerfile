# syntax=docker/dockerfile:1.7
# Dockerfile for metamorph-engine-video (CUDA 12.8 image for RTX 5090 JoyAI-Video-Edit + joyomni_ops)
#
# Always build with the repository root as build context:
#   docker build -f apps/engine-video-py/Dockerfile --target gpu -t metamorph-engine-video:gpu .

FROM ghcr.io/astral-sh/uv:0.12 AS uv-bin

# ==============================================================================
# Stage 1: Video-only GPU builder (CUDA 12.8 devel + joyomni_ops + SageAttention)
# ==============================================================================
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04 AS gpu-builder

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

# 1) Python 3.12 + heavy pinned PyTorch/CUDA/video ML stack
RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    uv python install 3.12 \
    && uv venv /app/.venv --python 3.12 \
    && uv pip install --python /app/.venv/bin/python \
        --extra-index-url https://download.pytorch.org/whl/cu128 \
        --index-strategy unsafe-best-match \
        torch==2.9.1+cu128 \
        torchvision==0.24.1+cu128 \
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
        hf-transfer>=0.1.9 \
        hf-xet>=1.1.0 \
        PyNvVideoCodec>=2.0.0 \
        pyyaml>=6.0.2 \
        "nvidia-nvjpeg-cu12>=12.3.5,<13" \
        ninja==1.13.0 \
        packaging \
        "setuptools<82" \
        wheel

# 2) Build joyomni_ops (FP8 GEMM via pinned CUTLASS commit dcf215af) targeting RTX 5090 (sm_120a)
ARG MAX_JOBS=8
COPY vendor/JoyAI-Video-Edit/deploy/joyomni_ops /tmp/joyomni_ops
COPY apps/engine-video-py/patches/joyomni_ops-broadcast-norm.patch /tmp/joyomni_ops-broadcast-norm.patch

RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    cd /tmp/joyomni_ops \
    && git apply /tmp/joyomni_ops-broadcast-norm.patch \
    && cd /app \
    && git clone --filter=blob:none https://github.com/NVIDIA/cutlass.git /tmp/cutlass \
    && git -C /tmp/cutlass checkout dcf215af \
    && MAX_JOBS="${MAX_JOBS}" \
       JOYOMNI_OPS_CUTLASS_DIR=/tmp/cutlass \
       JOYOMNI_OPS_CUDA_ARCHS="120a" \
       uv pip install --python /app/.venv/bin/python --no-build-isolation --no-deps /tmp/joyomni_ops \
    && rm -rf /tmp/cutlass /tmp/joyomni_ops /tmp/joyomni_ops-broadcast-norm.patch

# 3) SageAttention 2.2.0 for RTX 5090 (sm_120)
ARG SAGE_EXT_PARALLEL=1
COPY vendor/JoyAI-Video-Edit/deploy/sageattention-cudagraph-stream.patch /tmp/sageattention-cudagraph-stream.patch

RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    git clone https://github.com/thu-ml/SageAttention.git /tmp/SageAttention \
    && cd /tmp/SageAttention \
    && git checkout d1a57a546c3d395b1ffcbeecc66d81db76f3b4b5 \
    && git apply /tmp/sageattention-cudagraph-stream.patch \
    && MAX_JOBS="${MAX_JOBS}" \
       TORCH_CUDA_ARCH_LIST="12.0" \
       EXT_PARALLEL="${SAGE_EXT_PARALLEL}" \
       NVCC_APPEND_FLAGS="--threads ${MAX_JOBS}" \
       uv pip install --python /app/.venv/bin/python --no-build-isolation --no-deps . \
    && cd /app \
    && rm -rf /tmp/SageAttention /tmp/sageattention-cudagraph-stream.patch

# 4) Sync remaining locked runtime deps from uv.lock without clobbering pinned numpy/pillow/CUDA wheels, then prune
RUN --mount=type=bind,source=pyproject.toml,target=/app/pyproject.toml \
    --mount=type=bind,source=uv.lock,target=/app/uv.lock \
    --mount=type=bind,source=.python-version,target=/app/.python-version \
    --mount=type=bind,source=packages/shared-py/pyproject.toml,target=/app/packages/shared-py/pyproject.toml \
    --mount=type=bind,source=apps/engine-video-py/pyproject.toml,target=/app/apps/engine-video-py/pyproject.toml \
    --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    uv export --frozen --no-dev --no-emit-workspace --no-hashes --no-header --no-annotate \
        --package metamorph-engine-video \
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
# Stage 3: Final video-only GPU runtime image (JoyAI-Video-Edit on ubuntu:22.04)
# ==============================================================================
FROM ubuntu:22.04 AS gpu

ENV DEBIAN_FRONTEND=noninteractive \
    UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    PATH="/app/.venv/bin:$PATH" \
    LD_LIBRARY_PATH="/app/.venv/lib/python3.12/site-packages/nvidia/cuda_runtime/lib:/app/.venv/lib/python3.12/site-packages/nvidia/cublas/lib:/app/.venv/lib/python3.12/site-packages/nvidia/cudnn/lib:/app/.venv/lib/python3.12/site-packages/nvidia/nvjpeg/lib:/app/.venv/lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib:/app/.venv/lib/python3.12/site-packages/nvidia/nvjitlink/lib:/app/.venv/lib/python3.12/site-packages/torch/lib" \
    PYTHONUNBUFFERED=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,video \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    ENGINE_ASYNC_STARTUP=true \
    ENGINE_VENDOR_DIR=/app/vendor \
    ENGINE_HOST=0.0.0.0 \
    ENGINE_PORT=8000 \
    JOYOMNI_PE_BACKEND=none \
    JOYOMNI_FP8_IMG=1 \
    JOYOMNI_FP8_TXT=1 \
    JOYOMNI_CUDA_GRAPH=1 \
    JOYOMNI_FA4_ATTN=0 \
    JOYOMNI_SAGE_ATTN=1 \
    JOYOMNI_FP8_FAST_ACCUM=1 \
    JOYOMNI_LOW_VRAM=1 \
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
        libglib2.0-0 \
        zstd

WORKDIR /app

# Coldest / largest layers first
COPY --from=gpu-builder /opt/uv-python /opt/uv-python
COPY --from=gpu-builder /app/.venv /app/.venv
COPY vendor/JoyAI-Video-Edit/deploy ./vendor/JoyAI-Video-Edit/deploy
COPY apps/engine-video-py/scripts/prewarm_cache.sh ./scripts/prewarm_cache.sh
COPY apps/engine-video-py/scripts/quantize_dit_fp8.py ./scripts/quantize_dit_fp8.py

RUN chmod +x /app/scripts/prewarm_cache.sh /app/scripts/quantize_dit_fp8.py \
    && mkdir -p /models/checkpoints /tmp/metamorph-cache

# Hottest source layers last (editable install only adds ~20 KB metadata on top of cached .venv)
COPY packages/shared-py/pyproject.toml ./packages/shared-py/pyproject.toml
COPY apps/engine-video-py/pyproject.toml ./apps/engine-video-py/pyproject.toml
COPY packages/shared-py/src ./packages/shared-py/src
COPY apps/engine-video-py/src ./apps/engine-video-py/src

RUN --mount=from=uv-bin,source=/uv,target=/usr/local/bin/uv \
    --mount=type=bind,source=pyproject.toml,target=/app/pyproject.toml \
    --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    UV_LINK_MODE=copy uv pip install --python /app/.venv/bin/python --no-deps \
        --editable ./packages/shared-py \
        --editable ./apps/engine-video-py \
    && python -c "import ctypes, importlib.util, torch, torchvision, transformers, diffusers, av, cv2, numpy, PIL, metamorph_engine_video, joyomni_ops, sageattention; assert numpy.__version__ == '2.2.6' and PIL.__version__ == '12.2.0'; assert importlib.util.find_spec('PyNvVideoCodec') is not None; ctypes.CDLL('libnvjpeg.so.12'); print('video runtime ok:', torch.__version__, numpy.__version__, PIL.__version__)"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=5 \
    CMD curl -fsS "http://127.0.0.1:${ENGINE_PORT}/health" >/dev/null || exit 1

ENTRYPOINT ["metamorph-engine-video"]
