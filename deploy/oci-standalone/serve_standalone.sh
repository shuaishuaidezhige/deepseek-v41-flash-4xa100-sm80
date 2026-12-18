#!/usr/bin/env bash
# Launch DeepSeek-V4.1-Flash-1214 using the extracted OCI standalone runtime.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DS="${OCI_WORK_DIR:-/opt/ds1214-sm80}"

# shellcheck disable=SC1091
source "${DS}/env.sh"
# shellcheck source=scripts/profiles.sh
source "${REPO_ROOT}/scripts/profiles.sh"

PROFILE="${DS1214_PROFILE:-512k-hostkv}"
apply_ds1214_profile "${PROFILE}"

STAGE_TO_RAM="${STAGE_TO_RAM:-1}"
MODEL_SRC_DIR="${MODEL_SRC_DIR:-/root/.cache/huggingface/DeepSeek-V4.1-Flash-1214}"
MODEL_RAM_DIR="${MODEL_RAM_DIR:-/mnt/ram/DeepSeek-V4.1-Flash-1214}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-deepseek-ai/DeepSeek-V4.1-Flash-1214}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"

if [ "${STAGE_TO_RAM}" = "1" ]; then
  "${DS}/bin/python" "${REPO_ROOT}/scripts/stage_weights.py" \
    --src "${MODEL_SRC_DIR}" \
    --dst "${MODEL_RAM_DIR}"
  MODEL_PATH="${MODEL_RAM_DIR}"
else
  MODEL_PATH="${MODEL_SRC_DIR}"
fi

rm -f /dev/shm/vllm_dsv41_host_kv_*.bin

if [ "${NEEDS_HOSTKV_PATCH}" = "1" ]; then
  "${DS}/bin/python" "${REPO_ROOT}/patches/apply_01_prefill_local_gather.py"
fi

exec "${DS}/bin/python" -m vllm.entrypoints.cli.main serve "${MODEL_PATH}" \
  --host "${HOST}" --port "${PORT}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --tensor-parallel-size 4 --disable-custom-all-reduce --dtype bfloat16 \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
  --kv-cache-memory-bytes "${KV_CACHE_MEMORY_BYTES}" \
  --kv-cache-dtype auto \
  --enable-prefix-caching --enable-prompt-tokens-details \
  --engram-config '{"cpu_offload":true}' \
  --speculative-config "${SPEC_CFG}" \
  --compilation-config "${COMP_CFG}" \
  --enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41 "$@"
