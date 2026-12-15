#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="${HOME}/metamorph"
MODE=""
VENV_DIR="${BASE_DIR}/.venv"
CACHE_DIR="${BASE_DIR}/cache"
VIDEO_MODEL_DIR="${BASE_DIR}/models/checkpoints"
JOYOMNI_WHEEL_URL="${ENGINE_JOYOMNI_WHEEL_URL:-}"
JOYOMNI_WHEEL_UPLOAD_URL="${ENGINE_JOYOMNI_WHEEL_UPLOAD_URL:-}"
VOICE_MODELS_URL="${ENGINE_VOICE_MODELS_URL:-}"
VOICE_MODELS_UPLOAD_URL="${ENGINE_VOICE_MODELS_UPLOAD_URL:-}"
VENV_CACHE_URL="${ENGINE_VENV_CACHE_URL:-}"
VENV_CACHE_UPLOAD_URL="${ENGINE_VENV_CACHE_UPLOAD_URL:-}"
JWKS_URL=""
PORT="8000"
START_ENGINE=0
VERIFY=0

usage() {
  cat <<EOF
Usage: setup_gpu_vm.sh --mode <voice|full> [options]

Prepare any Linux NVIDIA GPU VM for real-time metamorph-engine inference:
  - voice : Any CUDA GPU >= 4 GB VRAM, CC >= 7.0 (Seed-VC, auto cu124/cu126/cu128 + fp16/bf16)
  - full  : Ada / Hopper / Blackwell (sm_89+) GPU >= 32 GB VRAM, CUDA 12.8+ (JoyAI + Seed-VC)

Options:
  --mode <voice|full>              Target engine mode (required)
  --venv-dir <dir>                 Python 3.12 venv (default: ${VENV_DIR})
  --cache-dir <dir>                Local SSD cache dir (default: ${CACHE_DIR})
  --video-model-dir <dir>          JoyAI checkpoint dir (default: ${VIDEO_MODEL_DIR})
  --joyomni-wheel-url <url>        Presigned S3 GET URL for prebuilt joyomni_ops wheel
  --joyomni-wheel-upload-url <url> Presigned S3 PUT URL to cache built joyomni_ops wheel
  --voice-models-url <url>         Presigned S3 GET URL for pruned voice-models.tar.gz
  --voice-models-upload-url <url>  Presigned S3 PUT URL to cache pruned voice-models.tar.gz
  --venv-cache-url <url>           Presigned S3 GET URL for cached .venv tar.zst
  --venv-cache-upload-url <url>    Presigned S3 PUT URL to cache pruned .venv tar.zst
  --jwks-url <url>                 Optional apps/api JWKS URL for ENGINE_JWT_JWKS_URL
  --port <port>                    HTTP/WS bind port (default: 8000)
  --verify                         Verify Python imports after install
  --start                          Launch metamorph-engine after setup
  -h, --help                       Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="${2:?--mode requires a value}"; shift 2 ;;
    --venv-dir) VENV_DIR="${2:?--venv-dir requires a value}"; shift 2 ;;
    --cache-dir) CACHE_DIR="${2:?--cache-dir requires a value}"; shift 2 ;;
    --video-model-dir) VIDEO_MODEL_DIR="${2:?--video-model-dir requires a value}"; shift 2 ;;
    --joyomni-wheel-url) JOYOMNI_WHEEL_URL="${2:?}"; shift 2 ;;
    --joyomni-wheel-upload-url) JOYOMNI_WHEEL_UPLOAD_URL="${2:?}"; shift 2 ;;
    --voice-models-url) VOICE_MODELS_URL="${2:?}"; shift 2 ;;
    --voice-models-upload-url) VOICE_MODELS_UPLOAD_URL="${2:?}"; shift 2 ;;
    --venv-cache-url) VENV_CACHE_URL="${2:?}"; shift 2 ;;
    --venv-cache-upload-url) VENV_CACHE_UPLOAD_URL="${2:?}"; shift 2 ;;
    --jwks-url) JWKS_URL="${2:?}"; shift 2 ;;
    --port) PORT="${2:?}"; shift 2 ;;
    --verify) VERIFY=1; shift ;;
    --start) START_ENGINE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ "$MODE" == "voice" || "$MODE" == "full" ]] || { echo "Error: --mode must be 'voice' or 'full'" >&2; exit 2; }

log_step() { echo "==> [+${SECONDS}s] $*"; }

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
[[ -d "${REPO_ROOT}/vendor/seed-vc/modules" ]] || { echo "Error: vendor/seed-vc missing; run git submodule update --init --recursive" >&2; exit 1; }
[[ "$MODE" != "full" || -d "${REPO_ROOT}/vendor/JoyAI-Video-Edit/deploy" ]] || { echo "Error: vendor/JoyAI-Video-Edit missing; run git submodule update --init --recursive" >&2; exit 1; }

command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1 || { echo "Error: no accessible NVIDIA GPU driver (nvidia-smi failed)." >&2; exit 1; }

IFS=',' read -r GPU_NAME VRAM_MIB CC <<<"$(nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits | head -n1)"
GPU_NAME="${GPU_NAME## }"; GPU_NAME="${GPU_NAME%% }"
VRAM_MIB="${VRAM_MIB//[[:space:]]/}"
CC="${CC//[[:space:]]/}"
DRIVER_CUDA="$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n1 || true)"

[[ "$CC" =~ ^([0-9]+)\.([0-9]+)$ ]] || { echo "Error: could not read GPU compute capability (got '${CC}')." >&2; exit 1; }
CC_MAJ="${BASH_REMATCH[1]}"; CC_MIN="${BASH_REMATCH[2]}"
if (( CC_MAJ >= 9 )); then CUDA_ARCH="${CC_MAJ}${CC_MIN}a"; else CUDA_ARCH="${CC_MAJ}${CC_MIN}"; fi
IS_GEFORCE=0; [[ "${GPU_NAME,,}" == *"geforce"* ]] && IS_GEFORCE=1
ENGINE_DTYPE="bfloat16"; [[ "$MODE" == "voice" && "$CC_MAJ" -lt 8 ]] && ENGINE_DTYPE="float16"
ENGINE_VOICE_DIFFUSION_STEPS="20"; [[ "$CC_MAJ" -lt 8 ]] && ENGINE_VOICE_DIFFUSION_STEPS="15"

log_step "GPU: ${GPU_NAME} (sm_${CUDA_ARCH}, VRAM: ${VRAM_MIB} MiB, driver CUDA: ${DRIVER_CUDA:-unknown})"

if [[ "$MODE" == "voice" ]]; then
  (( CC_MAJ >= 7 )) || { echo "Error: --mode voice requires compute capability >= 7.0 (found ${CC})." >&2; exit 1; }
  [[ "$VRAM_MIB" =~ ^[0-9]+$ ]] && (( VRAM_MIB < 4000 )) && { echo "Error: --mode voice requires >= 4 GB VRAM." >&2; exit 1; }
  DRV_MAJ="${DRIVER_CUDA%%.*}"; DRV_MIN="${DRIVER_CUDA#*.}"
  if [[ -z "$DRIVER_CUDA" ]] || (( DRV_MAJ > 12 || (DRV_MAJ == 12 && DRV_MIN >= 8) )); then CUDA_TAG="cu128"
  elif (( DRV_MAJ == 12 && DRV_MIN >= 6 )); then CUDA_TAG="cu126"
  else CUDA_TAG="cu124"; fi
else
  DRV_MAJ="${DRIVER_CUDA%%.*}"; DRV_MIN="${DRIVER_CUDA#*.}"
  [[ -z "$DRIVER_CUDA" ]] || (( DRV_MAJ > 12 || (DRV_MAJ == 12 && DRV_MIN >= 8) )) || { echo "Error: --mode full requires driver CUDA >= 12.8 (found ${DRIVER_CUDA})." >&2; exit 1; }
  (( CC_MAJ > 8 || (CC_MAJ == 8 && CC_MIN >= 9) )) || { echo "Error: --mode full requires Ada/Hopper/Blackwell (sm_89+, found ${CC})." >&2; exit 1; }
  [[ "$VRAM_MIB" =~ ^[0-9]+$ ]] && (( VRAM_MIB < 30000 )) && { echo "Error: --mode full requires >= 32 GB VRAM (found ${VRAM_MIB} MiB)." >&2; exit 1; }
fi

export PATH="$HOME/.local/bin:$PATH"
export UV_LINK_MODE=copy
unset UV_SYSTEM_PYTHON
if ! command -v uv >/dev/null 2>&1; then
  log_step "Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi

ensure_zstd() {
  command -v zstd >/dev/null 2>&1 && return 0
  local apt_cmd=(apt-get)
  [[ "$EUID" -ne 0 ]] && command -v sudo >/dev/null 2>&1 && apt_cmd=(sudo -n apt-get)
  if command -v apt-get >/dev/null 2>&1; then
    log_step "Installing zstd..."
    DEBIAN_FRONTEND=noninteractive "${apt_cmd[@]}" update -qq && \
      DEBIAN_FRONTEND=noninteractive "${apt_cmd[@]}" install -y -qq --no-install-recommends zstd >/dev/null
  fi
}

PYTHON_VER="3.12.14"
mkdir -p "$CACHE_DIR"
BUILD_JOBS="${MAX_JOBS:-$(( $(nproc) > 8 ? 8 : $(nproc) ))}"
[[ -n "$VENV_CACHE_URL" || -n "$VENV_CACHE_UPLOAD_URL" ]] && ensure_zstd

PYTHON_DL_PID=""
if ! uv python find "$PYTHON_VER" >/dev/null 2>&1; then
  log_step "Installing Python ${PYTHON_VER} (background)..."
  uv python install "$PYTHON_VER" >/dev/null 2>&1 &
  PYTHON_DL_PID=$!
fi

VOICE_MODEL_DIR="${CACHE_DIR}/voice-models"
mkdir -p "$VOICE_MODEL_DIR"
voice_models_ready() {
  [[ -f "${VOICE_MODEL_DIR}/DiT_uvit_tat_xlsr_ema.pth" && -f "${VOICE_MODEL_DIR}/hift.pt" && -f "${VOICE_MODEL_DIR}/facebook__wav2vec2-xls-r-300m-l12-fp16/model.safetensors" ]]
}
VOICE_DL_PID=""
if voice_models_ready; then
  log_step "Voice models already cached at ${VOICE_MODEL_DIR}"
elif [[ -n "$VOICE_MODELS_URL" ]]; then
  log_step "Downloading pruned voice models from S3 (background)..."
  (curl -fsSL "$VOICE_MODELS_URL" | tar -xzf - -C "$VOICE_MODEL_DIR") &
  VOICE_DL_PID=$!
fi

VENV_DL_PID=""
if [[ ! -x "${VENV_DIR}/bin/python" && -n "$VENV_CACHE_URL" ]]; then
  log_step "Downloading cached Python venv from S3 (background)..."
  mkdir -p "$VENV_DIR"
  (curl -fsSL "$VENV_CACHE_URL" | zstd -T0 -dc | tar -xf - -C "$VENV_DIR") &
  VENV_DL_PID=$!
fi

if [[ -n "${PYTHON_DL_PID:-}" ]]; then
  wait "$PYTHON_DL_PID"
fi
PY_BIN="$(uv python find "$PYTHON_VER")"

VENV_RESTORED=0
if [[ -n "${VENV_DL_PID:-}" ]]; then
  if wait "$VENV_DL_PID" && [[ -e "${VENV_DIR}/bin/python" ]]; then
    ln -sf "$PY_BIN" "${VENV_DIR}/bin/python"
    ln -sf python "${VENV_DIR}/bin/python3"
    ln -sf python "${VENV_DIR}/bin/python3.12"
    if [[ -f "${VENV_DIR}/pyvenv.cfg" ]]; then
      sed -i "s|^home = .*|home = $(dirname "$PY_BIN")|" "${VENV_DIR}/pyvenv.cfg"
    fi
    PTH_FILE="$(find "${VENV_DIR}" -name '*metamorph_engine*.pth' 2>/dev/null | head -n1 || true)"
    if [[ -n "$PTH_FILE" ]]; then
      printf '%s\n' "${REPO_ROOT}/apps/engine-py/src" > "$PTH_FILE"
    else
      uv pip install --python "${VENV_DIR}/bin/python" --no-deps --editable "${REPO_ROOT}/apps/engine-py"
    fi
    VENV_RESTORED=1
    log_step "Restored Python venv from S3 cache"
  else
    log_step "S3 venv cache download failed; will build venv locally"
    rm -rf "$VENV_DIR"
  fi
fi

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  log_step "Creating Python ${PYTHON_VER} venv at ${VENV_DIR}..."
  uv venv "$VENV_DIR" --python "$PY_BIN" --relocatable
fi
PYTHON_BIN="${VENV_DIR}/bin/python"

require_nvcc_128() {
  if ! command -v nvcc >/dev/null 2>&1; then
    for d in /usr/local/cuda-12.8 /usr/local/cuda-12.9 /usr/local/cuda; do
      [[ -x "${d}/bin/nvcc" ]] && { export PATH="${d}/bin:${PATH}" CUDA_HOME="$d"; break; }
    done
  fi
  local ver; ver="$(nvcc --version 2>/dev/null | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n1 || true)"
  [[ -n "$ver" ]] && (( ${ver%%.*} > 12 || (${ver%%.*} == 12 && ${ver#*.} >= 8) )) || { echo "Error: nvcc >= 12.8 required (found '${ver:-missing}')." >&2; exit 1; }
}

if [[ "$MODE" == "voice" ]]; then
  if [[ "$VENV_RESTORED" -eq 0 ]]; then
    log_step "Installing voice stack (${CUDA_TAG})..."
    uv pip install --python "$PYTHON_BIN" \
      --extra-index-url "https://download.pytorch.org/whl/${CUDA_TAG}" --index-strategy unsafe-best-match \
      "torch==2.9.1+${CUDA_TAG}" "torchaudio==2.9.1+${CUDA_TAG}" \
      "einops==0.8.2" "huggingface-hub>=0.28.1,<1.0" "munch==4.0.0" "pyyaml>=6.0.2" "scipy>=1.13.0" "silero-vad>=5.1.2" "transformers==4.46.3" \
      --editable "${REPO_ROOT}/apps/engine-py"
  fi
else
  if [[ "$VENV_RESTORED" -eq 0 ]]; then
    if ! command -v zstd >/dev/null 2>&1 || ! command -v g++ >/dev/null 2>&1 || ! command -v cmake >/dev/null 2>&1; then
      APT=(apt-get); [[ "$EUID" -ne 0 ]] && command -v sudo >/dev/null 2>&1 && APT=(sudo -n apt-get)
      command -v apt-get >/dev/null 2>&1 && DEBIAN_FRONTEND=noninteractive "${APT[@]}" update -qq && \
        DEBIAN_FRONTEND=noninteractive "${APT[@]}" install -y -qq --no-install-recommends build-essential cmake libglib2.0-0 zstd >/dev/null || true
    fi

    log_step "Installing full GPU ML stack (cu128)..."
    uv pip install --python "$PYTHON_BIN" \
      --extra-index-url "https://download.pytorch.org/whl/cu128" --index-strategy unsafe-best-match \
      "torch==2.9.1+cu128" "torchvision==0.24.1+cu128" "torchaudio==2.9.1+cu128" \
      "transformers==5.20.2" "accelerate==1.15.0" "diffusers==0.37.1" "einops==0.8.2" \
      "numpy==2.2.6" "pillow==12.2.0" "opencv-python-headless==4.13.0.92" "av==13.1.0" "loguru==0.7.3" \
      "huggingface-hub>=0.28.1" "hf-xet>=1.1.0" "munch==4.0.0" "PyNvVideoCodec>=2.0.0" \
      "pyyaml>=6.0.2" "scipy>=1.13.0" "silero-vad>=5.1.2" "ninja==1.13.0" "packaging" "setuptools<82" "wheel" \
      --editable "${REPO_ROOT}/apps/engine-py"
  fi

  WHEEL_DIR="${CACHE_DIR}/wheels-sm${CUDA_ARCH}-py312-cu128"
  mkdir -p "$WHEEL_DIR"

  if ! "$PYTHON_BIN" -c "import joyomni_ops" >/dev/null 2>&1; then
    if ! compgen -G "${WHEEL_DIR}/joyomni_ops-*.whl" >/dev/null && [[ -n "$JOYOMNI_WHEEL_URL" ]]; then
      log_step "Downloading prebuilt joyomni_ops wheel from S3..."
      JOYOMNI_VER="$(sed -n 's/.*version="\([^"]*\)".*/\1/p' "${REPO_ROOT}/vendor/JoyAI-Video-Edit/deploy/joyomni_ops/setup.py" 2>/dev/null | head -n1 || true)"
      JOYOMNI_VER="${JOYOMNI_VER:-0.1.0}"
      FALLBACK_WHL="${WHEEL_DIR}/joyomni_ops-${JOYOMNI_VER}-cp312-cp312-linux_x86_64.whl"
      curl -fsSL "$JOYOMNI_WHEEL_URL" -o "$FALLBACK_WHL" || rm -f "$FALLBACK_WHL"
    fi

    if ! compgen -G "${WHEEL_DIR}/joyomni_ops-*.whl" >/dev/null; then
      require_nvcc_128
      log_step "Building joyomni_ops wheel for sm_${CUDA_ARCH}..."
      rm -rf /tmp/cutlass /tmp/joyomni_ops
      cp -r "${REPO_ROOT}/vendor/JoyAI-Video-Edit/deploy/joyomni_ops" /tmp/joyomni_ops
      if [[ -f "${REPO_ROOT}/apps/engine-py/patches/joyomni_ops-broadcast-norm.patch" ]]; then
        (cd /tmp/joyomni_ops && git apply "${REPO_ROOT}/apps/engine-py/patches/joyomni_ops-broadcast-norm.patch")
      fi
      git clone --filter=blob:none https://github.com/NVIDIA/cutlass.git /tmp/cutlass && git -C /tmp/cutlass checkout dcf215af
      MAX_JOBS="${BUILD_JOBS}" JOYOMNI_OPS_CUTLASS_DIR=/tmp/cutlass JOYOMNI_OPS_CUDA_ARCHS="${CUDA_ARCH}" \
        uv build --wheel --no-build-isolation --python "$PYTHON_BIN" --out-dir "$WHEEL_DIR" /tmp/joyomni_ops
      rm -rf /tmp/cutlass /tmp/joyomni_ops
      BUILT_WHL="$(compgen -G "${WHEEL_DIR}/joyomni_ops-*.whl" | head -n1 || true)"
      [[ -n "$JOYOMNI_WHEEL_UPLOAD_URL" && -n "$BUILT_WHL" ]] && \
        curl -fsSL -X PUT -H "Content-Type: application/octet-stream" --upload-file "$BUILT_WHL" "$JOYOMNI_WHEEL_UPLOAD_URL" || true
    fi
    uv pip install --python "$PYTHON_BIN" --no-deps "${WHEEL_DIR}"/joyomni_ops-*.whl
  fi

  if [[ "$IS_GEFORCE" -eq 1 ]] && ! "$PYTHON_BIN" -c "import sageattention" >/dev/null 2>&1; then
    if ! compgen -G "${WHEEL_DIR}/sageattention-*.whl" >/dev/null; then
      require_nvcc_128
      log_step "Building patched SageAttention 2.2.0 wheel for GeForce (sm_${CC_MAJ}.${CC_MIN})..."
      rm -rf /tmp/SageAttention
      git clone https://github.com/thu-ml/SageAttention.git /tmp/SageAttention
      git -C /tmp/SageAttention checkout d1a57a546c3d395b1ffcbeecc66d81db76f3b4b5
      git -C /tmp/SageAttention apply "${REPO_ROOT}/vendor/JoyAI-Video-Edit/deploy/sageattention-cudagraph-stream.patch"
      MAX_JOBS="${BUILD_JOBS}" TORCH_CUDA_ARCH_LIST="${CC_MAJ}.${CC_MIN}" EXT_PARALLEL=1 NVCC_APPEND_FLAGS="--threads 1" \
        uv build --wheel --no-build-isolation --python "$PYTHON_BIN" --out-dir "$WHEEL_DIR" /tmp/SageAttention
      rm -rf /tmp/SageAttention
    fi
    uv pip install --python "$PYTHON_BIN" --no-deps "${WHEEL_DIR}"/sageattention-*.whl
  fi
fi

if [[ "$VENV_RESTORED" -eq 0 && -n "$VENV_CACHE_UPLOAD_URL" ]]; then
  log_step "Pruning Python venv before caching..."
  if [[ "$MODE" == "voice" ]]; then
    uv pip uninstall --python "$PYTHON_BIN" triton >/dev/null 2>&1 || true
    rm -rf "${VENV_DIR}"/lib/python*/site-packages/torch/include \
      "${VENV_DIR}"/lib/python*/site-packages/nvidia/*/include \
      "${VENV_DIR}"/lib/python*/site-packages/nvidia/*/bin
    find "${VENV_DIR}/lib" -type f -name '*.a' -delete 2>/dev/null || true
  fi
  rm -rf "${VENV_DIR}"/lib/python*/site-packages/torch/test \
    "${VENV_DIR}"/lib/python*/site-packages/torch/share
  find "${VENV_DIR}" -type d -name '__pycache__' -prune -exec rm -rf {} + 2>/dev/null || true
  find "${VENV_DIR}" -type f -name '*.pyc' -delete 2>/dev/null || true

  log_step "Packing and uploading Python venv cache to S3..."
  if tar -cf - -C "$VENV_DIR" . | zstd -T0 -3 -o /tmp/venv-cache.tar.zst && \
     curl -fsSL -X PUT -H "Content-Type: application/zstd" --upload-file /tmp/venv-cache.tar.zst "$VENV_CACHE_UPLOAD_URL"; then
    log_step "Uploaded Python venv cache to S3"
  else
    log_step "Warning: failed to upload Python venv cache to S3 (continuing)"
  fi
  rm -f /tmp/venv-cache.tar.zst
fi

if [[ -n "${VOICE_DL_PID:-}" ]]; then
  if wait "$VOICE_DL_PID"; then
    log_step "Voice models downloaded from S3 cache"
  else
    log_step "S3 voice models download failed; will prepare locally"
  fi
fi
if ! voice_models_ready; then
  log_step "Preparing pruned Seed-VC + XLSR-L12 models..."
  "$PYTHON_BIN" "${REPO_ROOT}/apps/engine-py/scripts/prepare_voice_models.py" --dest "$VOICE_MODEL_DIR"
  if [[ -n "$VOICE_MODELS_UPLOAD_URL" ]]; then
    log_step "Uploading pruned voice models cache to S3..."
    tar -czf /tmp/voice-models.tar.gz -C "$VOICE_MODEL_DIR" . && \
      curl -fsSL -X PUT -H "Content-Type: application/gzip" --upload-file /tmp/voice-models.tar.gz "$VOICE_MODELS_UPLOAD_URL" || true
    rm -f /tmp/voice-models.tar.gz
  fi
fi

if [[ "$MODE" == "full" ]]; then
  SPAN_PATH="${CACHE_DIR}/span_x2.safetensors"
  if [[ ! -f "$SPAN_PATH" ]]; then
    log_step "Downloading SPAN 2x upscaler weights..."
    "$PYTHON_BIN" -c "import shutil; from huggingface_hub import hf_hub_download; shutil.copyfile(hf_hub_download('Phips/2xNomosUni_span_multijpg', '2xNomosUni_span_multijpg.safetensors'), '${SPAN_PATH}')"
  fi
  mkdir -p "$VIDEO_MODEL_DIR" "${CACHE_DIR}/compile-cache-sm${CUDA_ARCH}"
fi

if [[ "$VERIFY" -eq 1 ]]; then
  log_step "Verifying Python imports..."
  if [[ "$MODE" == "voice" ]]; then
    "$PYTHON_BIN" -c "import torch, torchaudio, transformers, metamorph_engine; print('voice runtime ok:', torch.__version__, 'cuda:', torch.cuda.is_available())"
  else
    "$PYTHON_BIN" - "$IS_GEFORCE" <<'PY'
import importlib.util, sys, torch, torchvision, torchaudio, transformers, diffusers, av, cv2, numpy, PIL, metamorph_engine, joyomni_ops
assert numpy.__version__ == "2.2.6" and PIL.__version__ == "12.2.0"
assert importlib.util.find_spec("PyNvVideoCodec") is not None
if sys.argv[1] == "1":
    import sageattention  # noqa: F401
print("full runtime ok:", torch.__version__, "fp8:", joyomni_ops.has_fp8())
PY
  fi
fi

ENV_FILE="${VENV_DIR}/engine-${MODE}.env"
{
  printf 'export PATH=%q:"$PATH"\n' "${VENV_DIR}/bin"
  printf 'export ENGINE_HOST=%q\nexport ENGINE_PORT=%q\n' "0.0.0.0" "$PORT"
  printf 'export ENGINE_ENABLE_VOICE=%q\nexport ENGINE_ENABLE_VIDEO=%q\n' "true" "$([[ "$MODE" == "full" ]] && echo "true" || echo "false")"
  printf 'export ENGINE_DTYPE=%q\nexport ENGINE_VOICE_DIFFUSION_STEPS=%q\nexport ENGINE_VENDOR_DIR=%q\nexport ENGINE_VOICE_MODEL_DIR=%q\n' "$ENGINE_DTYPE" "$ENGINE_VOICE_DIFFUSION_STEPS" "${REPO_ROOT}/vendor" "$VOICE_MODEL_DIR"
  printf 'export ENGINE_STARTUP_IDLE_TIMEOUT_S=%q\nexport ENGINE_DISCONNECT_TIMEOUT_S=%q\n' "3600" "3600"
  [[ -n "$JWKS_URL" ]] && printf 'export ENGINE_JWT_JWKS_URL=%q\n' "$JWKS_URL"
  [[ -n "${HF_TOKEN:-}" ]] && printf 'export HF_TOKEN=%q\n' "$HF_TOKEN"
  if [[ "$MODE" == "full" ]]; then
    printf 'export ENGINE_VIDEO_MODEL_DIR=%q\nexport ENGINE_VIDEO_UPSCALER_MODEL_PATH=%q\n' "$VIDEO_MODEL_DIR" "${CACHE_DIR}/span_x2.safetensors"
    printf 'export ENGINE_VIDEO_CACHE_DIR=%q\nexport ENGINE_VIDEO_COMPILE_MODE=%q\n' "${CACHE_DIR}/compile-cache-sm${CUDA_ARCH}" "auto"
    printf 'export HF_XET_HIGH_PERFORMANCE=1\nexport JOYOMNI_PE_BACKEND=none\nexport JOYOMNI_FP8_IMG=1\nexport JOYOMNI_FP8_TXT=1\nexport JOYOMNI_CUDA_GRAPH=1\nexport PYTORCH_ALLOC_CONF=expandable_segments:True\n'
  fi
} > "$ENV_FILE"

log_step "Setup complete! Env file: ${ENV_FILE}"
if [[ "$START_ENGINE" -eq 1 ]]; then
  set -a && source "$ENV_FILE" && set +a
  exec "${VENV_DIR}/bin/metamorph-engine"
fi
echo "Start: source \"${ENV_FILE}\" && \"${VENV_DIR}/bin/metamorph-engine\""
