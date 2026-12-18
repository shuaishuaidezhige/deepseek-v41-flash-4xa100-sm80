#!/usr/bin/env bash
# Clean PID-1 entrypoint for DeepSeek-V4.1-Flash-1214 on 4x A100 80GB PCIe (SM80).
#
# Improvements over legacy SSH-as-PID1 bootstrap:
#   - No runtime apt-get and no hardcoded SSH keys.
#   - Runs vLLM directly as PID 1 (unless ENABLE_SSH=1 in debug overlay), so
#     Kubernetes/Docker SIGTERM drains cleanly and crash loops surface immediately.
#   - Automatically cleans stale Host KV files in /dev/shm on start and exit.
set -euo pipefail

DS1214_HOME="${DS1214_HOME:-/opt/ds1214}"
# shellcheck source=scripts/profiles.sh
source "${DS1214_HOME}/scripts/profiles.sh"

PROFILE="${DS1214_PROFILE:-512k-hostkv}"
apply_ds1214_profile "${PROFILE}"

MODEL_SRC_DIR="${MODEL_SRC_DIR:-/root/.cache/huggingface/DeepSeek-V4.1-Flash-1214}"
MODEL_RAM_DIR="${MODEL_RAM_DIR:-/mnt/ram/DeepSeek-V4.1-Flash-1214}"
STAGE_TO_RAM="${STAGE_TO_RAM:-1}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-deepseek-ai/DeepSeek-V4.1-Flash-1214}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"

echo "=================================================================="
echo "[ds1214] Profile          : ${PROFILE}"
echo "[ds1214] Max Model Len    : ${MAX_MODEL_LEN}"
echo "[ds1214] Max Num Seqs     : ${MAX_NUM_SEQS}"
echo "[ds1214] Host KV Offload  : ${VLLM_DSV41_HOST_KV_OFFLOAD:-0}"
echo "[ds1214] Stage to RAM     : ${STAGE_TO_RAM}"
echo "=================================================================="

nvidia-smi --query-gpu=index,name,memory.total,pci.bus_id --format=csv || true
df -h /dev/shm "${MODEL_SRC_DIR}" "$(dirname "${MODEL_RAM_DIR}")" 2>/dev/null || true

# 1. Stage weights into tmpfs (/mnt/ram) or serve directly from local NVMe/disk
if [ "${STAGE_TO_RAM}" = "1" ]; then
  python3 "${DS1214_HOME}/scripts/stage_weights.py" \
    --src "${MODEL_SRC_DIR}" \
    --dst "${MODEL_RAM_DIR}"
  MODEL_PATH="${MODEL_RAM_DIR}"
else
  MODEL_PATH="${MODEL_SRC_DIR}"
  echo "[ds1214] STAGE_TO_RAM=0 -> serving directly from ${MODEL_PATH}"
fi
export MODEL="${MODEL_PATH}"

# 2. Clean stale Host KV shared-memory files from previous runs
rm -f /dev/shm/vllm_dsv41_host_kv_*.bin

# 3. Verify / apply idempotent TP4 Host KV prefill local-gather patch when needed
PATCH_SCRIPT="${DS1214_HOME}/patches/apply_01_prefill_local_gather.py"
if [ "${NEEDS_HOSTKV_PATCH}" = "1" ]; then
  if [ -f "${PATCH_SCRIPT}" ]; then
    python3 "${PATCH_SCRIPT}"
  else
    echo "[ds1214] ERROR: Host KV profile '${PROFILE}' requires ${PATCH_SCRIPT}" >&2
    exit 1
  fi
fi

# 4. Assemble vLLM CLI arguments
VLLM_ARGS=(
  serve "${MODEL_PATH}"
  --host "${HOST}"
  --port "${PORT}"
  --served-model-name "${SERVED_MODEL_NAME}"
  --tensor-parallel-size 4
  --disable-custom-all-reduce
  --dtype bfloat16
  --max-model-len "${MAX_MODEL_LEN}"
  --max-num-seqs "${MAX_NUM_SEQS}"
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}"
  --kv-cache-memory-bytes "${KV_CACHE_MEMORY_BYTES}"
  --kv-cache-dtype auto
  --enable-prefix-caching
  --enable-prompt-tokens-details
  --engram-config '{"cpu_offload":true}'
  --speculative-config "${SPEC_CFG}"
  --compilation-config "${COMP_CFG}"
  --enable-auto-tool-choice
  --tool-call-parser deepseek_v41
  --reasoning-parser deepseek_v41
)

if [ -n "${VLLM_API_KEY:-}" ]; then
  VLLM_ARGS+=(--api-key "${VLLM_API_KEY}")
fi

# Extra user-supplied vLLM flags (optional)
if [ "$#" -gt 0 ]; then
  VLLM_ARGS+=("$@")
fi

# Optional debug SSH mode (ONLY when built with Dockerfile.debug and ENABLE_SSH=1)
if [ "${ENABLE_SSH:-0}" = "1" ]; then
  if [ ! -x /usr/sbin/sshd ]; then
    echo "[ds1214] ERROR: ENABLE_SSH=1 requires Dockerfile.debug (openssh-server not installed)." >&2
    exit 1
  fi
  install -d -m 755 /run/sshd
  install -d -m 700 /run/deepseek-ssh
  if [ ! -s /run/deepseek-ssh/hostkey ]; then
    ssh-keygen -q -t ed25519 -N '' -f /run/deepseek-ssh/hostkey
  fi
  if [ -n "${SSH_AUTHORIZED_KEYS:-}" ]; then
    printf '%s\n' "${SSH_AUTHORIZED_KEYS}" > /run/deepseek-ssh/authorized_keys
    chmod 600 /run/deepseek-ssh/authorized_keys
  elif [ ! -s /run/deepseek-ssh/authorized_keys ]; then
    echo "[ds1214] ERROR: ENABLE_SSH=1 requires mounted /run/deepseek-ssh/authorized_keys or SSH_AUTHORIZED_KEYS env." >&2
    exit 1
  fi
  cat > /run/deepseek-ssh/config <<'SSHCFG'
Port 22
HostKey /run/deepseek-ssh/hostkey
PidFile /run/deepseek-ssh/pid
AuthorizedKeysFile /run/deepseek-ssh/authorized_keys
PermitRootLogin prohibit-password
AllowUsers root
PubkeyAuthentication yes
AuthenticationMethods publickey
PasswordAuthentication no
KbdInteractiveAuthentication no
UsePAM yes
AllowAgentForwarding no
AllowTcpForwarding local
GatewayPorts no
X11Forwarding no
PermitTunnel no
Subsystem sftp internal-sftp
SSHCFG
  /usr/sbin/sshd -t -f /run/deepseek-ssh/config
  /usr/sbin/sshd -f /run/deepseek-ssh/config
  echo "[ds1214] Debug sshd started on port 22 (key-only)."
fi

cleanup() {
  rm -f /dev/shm/vllm_dsv41_host_kv_*.bin
}
trap cleanup EXIT

echo "[ds1214] Launching: vllm ${VLLM_ARGS[*]}"
exec vllm "${VLLM_ARGS[@]}"
