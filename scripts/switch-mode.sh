#!/usr/bin/env bash
# Zero-rebuild live mode switcher inside a running container or bare-metal host.
# Usage: switch-mode.sh {512k-hostkv|1m-hostkv|1m-gpu|256k-gpu|baseline}
set -euo pipefail

MODE="${1:-}"
case "$MODE" in
  512k-hostkv|1m-hostkv|1m-gpu|256k-gpu|256k|baseline) ;;
  *)
    echo "Usage: $0 {512k-hostkv|1m-hostkv|1m-gpu|256k-gpu|baseline}" >&2
    exit 1
    ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DS1214_HOME="${DS1214_HOME:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
# shellcheck source=scripts/profiles.sh
source "${DS1214_HOME}/scripts/profiles.sh"
apply_ds1214_profile "${MODE}"

MODEL_PATH="${MODEL:-${MODEL_RAM_DIR:-/mnt/ram/DeepSeek-V4.1-Flash-1214}}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-deepseek-ai/DeepSeek-V4.1-Flash-1214}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"

echo "[switch-mode] Stopping current vLLM processes..."
pkill -TERM -f "[v]llm serve|[V]LLM::EngineCore|[V]LLM::Worker_TP" 2>/dev/null || true
for _ in $(seq 1 30); do
  if ! pgrep -f "[v]llm serve|[V]LLM::EngineCore|[V]LLM::Worker_TP" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done
pkill -KILL -f "[v]llm serve|[V]LLM::EngineCore|[V]LLM::Worker_TP" 2>/dev/null || true
rm -f /dev/shm/vllm_dsv41_host_kv_*.bin

PATCH_SCRIPT="${DS1214_HOME}/patches/apply_01_prefill_local_gather.py"
if [ "${NEEDS_HOSTKV_PATCH}" = "1" ] && [ -f "${PATCH_SCRIPT}" ]; then
  python3 "${PATCH_SCRIPT}"
fi

LOG_DIR="${LOG_DIR:-/tmp/ds1214}"
mkdir -p "${LOG_DIR}"
LOG="${LOG_DIR}/server-${MODE}.log"

VLLM_ARGS=(
  serve "${MODEL_PATH}"
  --host "${HOST}" --port "${PORT}"
  --served-model-name "${SERVED_MODEL_NAME}"
  --tensor-parallel-size 4 --disable-custom-all-reduce --dtype bfloat16
  --max-model-len "${MAX_MODEL_LEN}"
  --max-num-seqs "${MAX_NUM_SEQS}"
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}"
  --kv-cache-memory-bytes "${KV_CACHE_MEMORY_BYTES}"
  --kv-cache-dtype auto
  --enable-prefix-caching --enable-prompt-tokens-details
  --engram-config '{"cpu_offload":true}'
  --speculative-config "${SPEC_CFG}"
  --compilation-config "${COMP_CFG}"
  --enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41
)
if [ -n "${VLLM_API_KEY:-}" ]; then
  VLLM_ARGS+=(--api-key "${VLLM_API_KEY}")
fi

echo "[switch-mode] Launching mode=${MODE} (max_model_len=${MAX_MODEL_LEN}, max_num_seqs=${MAX_NUM_SEQS}) -> ${LOG}"
nohup vllm "${VLLM_ARGS[@]}" > "${LOG}" 2>&1 < /dev/null &
PID=$!
echo "${PID}" > "${LOG_DIR}/server.pid"

for i in $(seq 1 360); do
  if ! kill -0 "${PID}" 2>/dev/null; then
    echo "[switch-mode] ERROR: vLLM exited early! Tail of ${LOG}:" >&2
    tail -n 60 "${LOG}" >&2
    exit 1
  fi
  if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "[switch-mode] READY mode=${MODE} pid=${PID} startup=${i}s"
    grep -iE "GPU KV cache size|Host KV|Graph capturing finished" "${LOG}" | tail -n 8 || true
    nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader || true
    exit 0
  fi
  sleep 1
done

echo "[switch-mode] TIMEOUT waiting for /health on port ${PORT}" >&2
exit 1
