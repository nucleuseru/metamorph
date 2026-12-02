# syntax=docker/dockerfile:1.7
# Dockerfile for metamorph-engine-voice (CUDA 12.8 runtime image for Seed-VC)
#
# Always build with the repository root as build context:
#   docker build -f apps/engine-voice-py/Dockerfile --target gpu -t metamorph-engine-voice:gpu .

FROM ghcr.io/astral-sh/uv:0.12 AS uv-bin

# ==============================================================================
# Stage 1: Voice-only GPU builder (Python 3.12 slim + cu128 PyTorch + pruned weights)
# ==============================================================================
FROM python:3.12-slim AS gpu-builder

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

# 2) Bake pruned XLSR-L12 + stripped full-precision Seed-VC checkpoints into /models
COPY apps/engine-voice-py/scripts ./scripts

RUN --mount=type=cache,id=hf-cache,target=/root/.cache/huggingface \
    chmod +x /app/scripts/download_models.sh /app/scripts/prune_xlsr.py /app/scripts/optimize_voice_checkpoints.py \
    && mkdir -p /models \
    && ENGINE_VOICE_CACHE_DIR=/models \
        /app/scripts/download_models.sh --skip-campplus --prune-xlsr --remove-unpruned-xlsr --optimize-voice-ckpts

# 3) Sync remaining locked runtime deps without clobbering pinned CUDA/PyTorch wheels, then prune .venv
RUN --mount=type=bind,source=pyproject.toml,target=/app/pyproject.toml \
    --mount=type=bind,source=uv.lock,target=/app/uv.lock \
    --mount=type=bind,source=.python-version,target=/app/.python-version \
    --mount=type=bind,source=packages/shared-py/pyproject.toml,target=/app/packages/shared-py/pyproject.toml \
    --mount=type=bind,source=apps/engine-voice-py/pyproject.toml,target=/app/apps/engine-voice-py/pyproject.toml \
    --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    uv export --frozen --no-dev --no-emit-workspace --no-hashes --no-header --no-annotate \
        --package metamorph-engine-voice \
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
# Stage 2b: Voice-only GPU runtime image (Seed-VC on python:3.12-slim + cu128 wheels)
# ==============================================================================
FROM python:3.12-slim AS gpu

ENV DEBIAN_FRONTEND=noninteractive \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    ENGINE_ASYNC_STARTUP=true \
    ENGINE_VENDOR_DIR=/app/vendor \
    ENGINE_VOICE_MODEL_DIR=/models \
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
COPY --from=gpu-builder /models /models
COPY --from=gpu-builder /app/.venv /app/.venv
COPY vendor/seed-vc ./vendor/seed-vc

# Hottest source layers last (editable install only adds ~20 KB metadata on top of cached .venv)
COPY packages/shared-py/pyproject.toml ./packages/shared-py/pyproject.toml
COPY apps/engine-voice-py/pyproject.toml ./apps/engine-voice-py/pyproject.toml
COPY packages/shared-py/src ./packages/shared-py/src
COPY apps/engine-voice-py/src ./apps/engine-voice-py/src

RUN --mount=from=uv-bin,source=/uv,target=/usr/local/bin/uv \
    --mount=type=bind,source=pyproject.toml,target=/app/pyproject.toml \
    --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    UV_LINK_MODE=copy uv pip install --python /app/.venv/bin/python --no-deps \
        --editable ./packages/shared-py \
        --editable ./apps/engine-voice-py \
    && python -c "import torch, torchaudio, transformers, av, scipy, einops, munch, yaml, metamorph_engine_voice"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${ENGINE_PORT}/health" >/dev/null || exit 1

ENTRYPOINT ["metamorph-engine-voice"]
