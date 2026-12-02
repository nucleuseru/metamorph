#!/usr/bin/env bash
set -euo pipefail

# Pre-warm TorchInductor/Triton/CUDA compile caches for JoyAI-Video-Edit on RTX 5090
# and upload the compressed `.tar.zst` archive to S3 via an API-issued presigned PUT URL.

COMPILE_MODE="${ENGINE_VIDEO_COMPILE_MODE:-max-autotune-no-cudagraphs}"
BOTH_ORIENTATIONS="${ENGINE_VIDEO_WARMUP_BOTH_ORIENTATIONS:-false}"
CACHE_DIR="${ENGINE_VIDEO_CACHE_DIR:-/tmp/metamorph-cache}"
API_URL="${PREWARM_API_URL:-}"
SECRET="${ENGINE_PREWARM_SECRET:-}"
RES="840x480"
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage: prewarm_cache.sh [options]

Pre-warm JoyAI-Video-Edit compile caches on RTX 5090 and upload the `.tar.zst` archive
to S3 using a presigned PUT URL from POST <api-url>/internal/engine/cache/upload-url.

Options:
  --res <WxH>           Resolution to pre-warm (default: 840x480)
  --compile-mode <mode> torch.compile mode (default: max-autotune-no-cudagraphs)
  --both-orientations   Warm up both landscape and portrait orientations
  --api-url <url>       API base URL (or set PREWARM_API_URL)
  --secret <secret>     Prewarm secret (or set ENGINE_PREWARM_SECRET)
  --dry-run             Print actions without executing warmup or upload
  -h, --help            Show this help
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --res) RES="$2"; shift 2 ;;
        --compile-mode) COMPILE_MODE="$2"; shift 2 ;;
        --both-orientations) BOTH_ORIENTATIONS="true"; shift ;;
        --api-url) API_URL="$2"; shift 2 ;;
        --secret) SECRET="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

WIDTH="${RES%x*}"
HEIGHT="${RES#*x}"
API_URL="${API_URL%/}"

if [ "$DRY_RUN" = "0" ] && { [ -z "$API_URL" ] || [ -z "$SECRET" ]; }; then
    echo "Error: --api-url (or PREWARM_API_URL) and --secret (or ENGINE_PREWARM_SECRET) are required." >&2
    exit 2
fi

PYTHON_BIN="${PYTHON_BIN:-}"
if [ -z "$PYTHON_BIN" ]; then
    if [ -x /app/.venv/bin/python ]; then
        PYTHON_BIN="/app/.venv/bin/python"
    elif command -v python3 >/dev/null 2>&1; then
        PYTHON_BIN="python3"
    else
        PYTHON_BIN="python"
    fi
fi

ARCHIVE_PATH="/tmp/rtx5090-${WIDTH}x${HEIGHT}.tar.zst"

if [ "$DRY_RUN" = "1" ]; then
    echo "[dry-run] Warmup JoyAI ${WIDTH}x${HEIGHT} (mode=${COMPILE_MODE}, both_orientations=${BOTH_ORIENTATIONS}) -> ${CACHE_DIR}"
    echo "[dry-run] Pack ${ARCHIVE_PATH} and upload via ${API_URL:-<api-url>}/internal/engine/cache/upload-url"
    exit 0
fi

echo "[prewarm_cache] Warming up JoyAI ${WIDTH}x${HEIGHT} (mode=${COMPILE_MODE}, both_orientations=${BOTH_ORIENTATIONS})"
ENGINE_BACKEND=gpu \
ENGINE_VIDEO_WIDTH="$WIDTH" \
ENGINE_VIDEO_HEIGHT="$HEIGHT" \
ENGINE_VIDEO_COMPILE_MODE="$COMPILE_MODE" \
ENGINE_VIDEO_WARMUP_BOTH_ORIENTATIONS="$BOTH_ORIENTATIONS" \
ENGINE_VIDEO_CACHE_DIR="$CACHE_DIR" \
"$PYTHON_BIN" -c "
from metamorph_engine_video.config import VideoEngineSettings
from metamorph_engine_video.pipelines.video_joyai import JoyAIVideoPipeline

pipe = JoyAIVideoPipeline(VideoEngineSettings())
pipe.warmup()
pipe.close()
"

printf '%s\n' "$COMPILE_MODE" > "$CACHE_DIR/.metamorph_compile_mode"
tar --zstd -cf "$ARCHIVE_PATH" -C "$CACHE_DIR" .

UPLOAD_URL="$(curl -fsSL -X POST "${API_URL}/internal/engine/cache/upload-url" \
    -H "Authorization: Bearer ${SECRET}" \
    -H "Content-Type: application/json" \
    -d "{\"width\":${WIDTH},\"height\":${HEIGHT}}" \
    | "$PYTHON_BIN" -c "import json, sys; print(json.load(sys.stdin)['uploadUrl'])")"

echo "[prewarm_cache] Uploading ${ARCHIVE_PATH} to S3..."
curl -fsSL -X PUT -H "Content-Type: application/zstd" --upload-file "$ARCHIVE_PATH" "$UPLOAD_URL"
rm -f "$ARCHIVE_PATH"
echo "[prewarm_cache] Upload complete."
