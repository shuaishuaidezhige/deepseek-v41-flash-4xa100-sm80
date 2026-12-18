#!/usr/bin/env bash
# Download and verify official DeepSeek-V4.1-Flash-1214 weights (48 safetensors shards, ~476 GiB).
#
# Supports:
#   - HuggingFace Hub (default, accelerated via hf_transfer when installed)
#   - HuggingFace Mirror (set HF_ENDPOINT=https://hf-mirror.com)
#   - ModelScope (set DOWNLOAD_SOURCE=modelscope)
#
# Usage:
#   ./scripts/download_weights.sh /data/huggingface/DeepSeek-V4.1-Flash-1214
#   HF_ENDPOINT=https://hf-mirror.com ./scripts/download_weights.sh /data/huggingface/DeepSeek-V4.1-Flash-1214
#   DOWNLOAD_SOURCE=modelscope ./scripts/download_weights.sh /data/huggingface/DeepSeek-V4.1-Flash-1214
set -euo pipefail

DEST_DIR="${1:-${MODEL_SRC_DIR:-/data/huggingface/DeepSeek-V4.1-Flash-1214}}"
REPO_ID="${MODEL_REPO_ID:-deepseek-ai/DeepSeek-V4.1-Flash-1214}"
SOURCE="${DOWNLOAD_SOURCE:-huggingface}"
WORKERS="${DOWNLOAD_WORKERS:-8}"

mkdir -p "${DEST_DIR}"
echo "[download] Source   : ${SOURCE}"
echo "[download] Repo ID  : ${REPO_ID}"
echo "[download] Dest Dir : ${DEST_DIR}"

# Check available disk space (warn if < 520 GiB free)
AVAIL_GB=$(df -BG "${DEST_DIR}" 2>/dev/null | awk 'NR==2 {gsub(/G/,"",$4); print $4}' || echo "0")
if [ "${AVAIL_GB}" -gt 0 ] && [ "${AVAIL_GB}" -lt 520 ]; then
  echo "[download] WARNING: Only ${AVAIL_GB} GiB free on target filesystem; ~476 GiB required for all 48 shards." >&2
fi

case "${SOURCE}" in
  huggingface|hf)
    export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
    if command -v hf >/dev/null 2>&1; then
      hf download "${REPO_ID}" --local-dir "${DEST_DIR}" --max-workers "${WORKERS}"
    elif command -v huggingface-cli >/dev/null 2>&1; then
      huggingface-cli download "${REPO_ID}" --local-dir "${DEST_DIR}" --max-workers "${WORKERS}"
    else
      echo "[download] ERROR: Neither 'hf' nor 'huggingface-cli' found." >&2
      echo "[download] Install with: pip install -U 'huggingface_hub[cli,hf_transfer]'" >&2
      exit 1
    fi
    ;;
  modelscope|ms)
    if command -v modelscope >/dev/null 2>&1; then
      modelscope download --model "${REPO_ID}" --local_dir "${DEST_DIR}"
    else
      echo "[download] ERROR: 'modelscope' CLI not found. Install with: pip install -U modelscope" >&2
      exit 1
    fi
    ;;
  *)
    echo "[download] ERROR: Unknown DOWNLOAD_SOURCE='${SOURCE}' (use 'huggingface' or 'modelscope')." >&2
    exit 1
    ;;
esac

# Verify index.json and shard completeness
python3 - "${DEST_DIR}" <<'PY'
import json, pathlib, sys

dest = pathlib.Path(sys.argv[1])
index_file = dest / "model.safetensors.index.json"
if not index_file.is_file():
    print(f"[download] ERROR: Missing {index_file}", file=sys.stderr)
    sys.exit(1)

weight_map = json.loads(index_file.read_bytes()).get("weight_map", {})
expected = sorted(set(weight_map.values()))
missing = [s for s in expected if not (dest / s).is_file() or (dest / s).stat().st_size == 0]
if missing:
    print(f"[download] ERROR: Missing or empty shards ({len(missing)}/{len(expected)}): {missing[:5]}", file=sys.stderr)
    sys.exit(1)

total_bytes = sum((dest / s).stat().st_size for s in expected)
print(f"[download] VERIFIED OK: {len(expected)} safetensors shards ({total_bytes / (1<<30):.1f} GiB) ready in {dest}")
PY
