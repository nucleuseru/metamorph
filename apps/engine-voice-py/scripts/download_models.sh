#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST="/models"
FORCE=0
DRY_RUN=0
PRUNE_XLSR=1
REMOVE_UNPRUNED_XLSR=0
OPTIMIZE_VOICE_CKPTS=0
SKIP_CAMPPLUS=0

usage() {
    cat <<'EOF'
Usage: download_models.sh [options]

Download Seed-VC v1 real-time checkpoints (XLSR, DiT, HiFT) into a model volume directory.

Options:
  --dest <dir>            Destination directory (default: /models)
  --prune-xlsr            Prune XLSR-300M to 12 layers float16 safetensors (default: on)
  --no-prune-xlsr         Skip offline XLSR pruning
  --remove-unpruned-xlsr  Delete the unpruned 24-layer fp32 XLSR directory after pruning
  --optimize-voice-ckpts  Strip non-inference training keys from Seed-VC DiT checkpoint (preserves float32 weights)
  --skip-campplus         Skip downloading campplus_cn_common.bin (already vendored in vendor/seed-vc)
  --force                 Re-download even if destination files already exist
  --dry-run               Print download actions without executing
  -h, --help              Show this help
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --dest) DEST="$2"; shift 2 ;;
        --prune-xlsr) PRUNE_XLSR=1; shift ;;
        --no-prune-xlsr) PRUNE_XLSR=0; shift ;;
        --remove-unpruned-xlsr) REMOVE_UNPRUNED_XLSR=1; shift ;;
        --optimize-voice-ckpts) OPTIMIZE_VOICE_CKPTS=1; shift ;;
        --skip-campplus) SKIP_CAMPPLUS=1; shift ;;
        --force) FORCE=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

run_or_echo() {
    if [ "$DRY_RUN" = "1" ]; then
        printf '[dry-run] %s\n' "$*"
    else
        "$@"
    fi
}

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

hf_download_file() {
    local repo="$1"
    local filename="$2"
    local local_dir="$3"
    local force_py="False"
    if [ "$FORCE" = "1" ]; then
        force_py="True"
    fi
    run_or_echo "$PYTHON_BIN" -c "
from huggingface_hub import hf_hub_download
hf_hub_download(repo_id='$repo', filename='$filename', local_dir='$local_dir', force_download=$force_py)
"
}

hf_download_repo() {
    local repo="$1"
    local local_dir="$2"
    local revision="${3:-}"
    local include_json="${4:-}"
    local force_py="False"
    if [ "$FORCE" = "1" ]; then
        force_py="True"
    fi
    local rev_arg=""
    if [ -n "$revision" ]; then
        rev_arg=", revision='$revision'"
    fi
    local allow_arg=""
    if [ -n "$include_json" ]; then
        allow_arg=", allow_patterns=$include_json"
    fi
    run_or_echo "$PYTHON_BIN" -c "
from huggingface_hub import snapshot_download
snapshot_download(repo_id='$repo', local_dir='$local_dir', force_download=$force_py$rev_arg$allow_arg)
"
}

SEED_DIR="${ENGINE_VOICE_CACHE_DIR:-$DEST}"
echo "[download_models] Downloading Seed-VC real-time checkpoints to $SEED_DIR"
run_or_echo mkdir -p "$SEED_DIR"
hf_download_file "Plachta/Seed-VC" "DiT_uvit_tat_xlsr_ema.pth" "$SEED_DIR"
hf_download_file "Plachta/Seed-VC" "config_dit_mel_seed_uvit_xlsr_tiny.yml" "$SEED_DIR"
hf_download_file "FunAudioLLM/CosyVoice-300M" "hift.pt" "$SEED_DIR"
if [ "$SKIP_CAMPPLUS" = "0" ]; then
    hf_download_file "funasr/campplus" "campplus_cn_common.bin" "$SEED_DIR"
fi

XLSR_DIR="$SEED_DIR/facebook__wav2vec2-xls-r-300m"
XLSR_PRUNED_DIR="$SEED_DIR/facebook__wav2vec2-xls-r-300m-l12-fp16"
if [ "$FORCE" = "0" ] && [ -f "$XLSR_PRUNED_DIR/model.safetensors" ]; then
    echo "[download_models] Pruned XLSR already present at $XLSR_PRUNED_DIR; skipping raw download."
else
    hf_download_repo "facebook/wav2vec2-xls-r-300m" "$XLSR_DIR" "" '["config.json","preprocessor_config.json","pytorch_model.bin","model.safetensors"]'
fi

if [ "$PRUNE_XLSR" = "1" ]; then
    prune_args=(--src "$XLSR_DIR" --dest "$XLSR_PRUNED_DIR" --layers 12)
    if [ "$REMOVE_UNPRUNED_XLSR" = "1" ]; then
        prune_args+=(--remove-src)
    fi
    if [ "$DRY_RUN" = "1" ]; then
        printf '[dry-run] %s %s %s\n' "$PYTHON_BIN" "$SCRIPT_DIR/prune_xlsr.py" "${prune_args[*]}"
    elif [ ! -f "$XLSR_PRUNED_DIR/model.safetensors" ] || [ "$FORCE" = "1" ]; then
        echo "[download_models] Pruning XLSR-300M -> 12 layers float16 safetensors at $XLSR_PRUNED_DIR"
        "$PYTHON_BIN" "$SCRIPT_DIR/prune_xlsr.py" "${prune_args[@]}"
    fi
fi

if [ "$OPTIMIZE_VOICE_CKPTS" = "1" ]; then
    if [ "$DRY_RUN" = "1" ]; then
        printf '[dry-run] %s %s --cache-dir %s\n' "$PYTHON_BIN" "$SCRIPT_DIR/optimize_voice_checkpoints.py" "$SEED_DIR"
    else
        echo "[download_models] Stripping non-inference keys from Seed-VC DiT checkpoint in $SEED_DIR"
        "$PYTHON_BIN" "$SCRIPT_DIR/optimize_voice_checkpoints.py" --cache-dir "$SEED_DIR"
    fi
fi

echo "[download_models] Done."
