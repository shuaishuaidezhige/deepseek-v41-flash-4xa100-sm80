#!/usr/bin/env bash
# Unified serving profile matrix for DeepSeek-V4.1-Flash-1214 on 4x A100 80GB PCIe (SM80).
# Sourced by entrypoint.sh, switch-mode.sh, and serve_standalone.sh.

apply_ds1214_profile() {
  local profile="${1:-512k-hostkv}"

  # Common tuned runtime environment defaults
  export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
  export VLLM_NO_USAGE_STATS="${VLLM_NO_USAGE_STATS:-1}"
  export DO_NOT_TRACK="${DO_NOT_TRACK:-1}"
  export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
  export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
  export VLLM_DSV41_OPT_PROFILE="${VLLM_DSV41_OPT_PROFILE:-auto}"
  export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="${VLLM_SPARSE_INDEXER_MAX_LOGITS_MB:-64}"
  export VLLM_DSV4_MXFP4_DECODE_MAX_TOKENS="${VLLM_DSV4_MXFP4_DECODE_MAX_TOKENS:-192}"
  export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
  export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:False}"
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
  export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
  export MAX_JOBS="${MAX_JOBS:-8}"
  export PYTHONUNBUFFERED=1

  # Reset profile-specific variables before applying the requested profile
  unset VLLM_DSV41_HOST_KV_OFFLOAD VLLM_DSV41_OFFLOAD_INDEXER_BLOCK_SIZE VLLM_DSV41_SUBWIDTH_GRAPHS

  # Default vLLM flags shared across profiles
  KV_CACHE_MEMORY_BYTES="${KV_CACHE_MEMORY_BYTES:-2400000000}"
  MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-3072}"
  SPEC_CFG='{"method":"dspark","num_speculative_tokens":5,"use_local_argmax_reduction":true,"enable_adaptive_verification":true}'
  NEEDS_HOSTKV_PATCH=0

  local full_subwidth="1,2,3,4,5,6,7,8,12,16,20,24,32:1-5"
  local full_comp_cfg='{"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,3,4,5,6,7,8,12,16,20,24,32],"max_decode_cudagraph_capture_requests":32,"max_decode_cudagraph_capture_tokens":192}'

  case "$profile" in
    512k-hostkv)
      # Recommended production default: 512K context + 6.4M-12.2M Host KV pool + c=32
      NEEDS_HOSTKV_PATCH=1
      export VLLM_DSV41_HOST_KV_OFFLOAD=1
      export VLLM_DSV41_OFFLOAD_INDEXER_BLOCK_SIZE=1024
      export VLLM_DSV41_SUBWIDTH_GRAPHS="$full_subwidth"
      MAX_MODEL_LEN=524288
      MAX_NUM_SEQS=32
      COMP_CFG="$full_comp_cfg"
      ;;
    1m-hostkv)
      # Full 1M context + multi-session Host KV pool (~6.1x-11.6x @ 1M) + c=32
      NEEDS_HOSTKV_PATCH=1
      export VLLM_DSV41_HOST_KV_OFFLOAD=1
      export VLLM_DSV41_OFFLOAD_INDEXER_BLOCK_SIZE=1024
      export VLLM_DSV41_SUBWIDTH_GRAPHS="$full_subwidth"
      MAX_MODEL_LEN=1048576
      MAX_NUM_SEQS=32
      COMP_CFG="$full_comp_cfg"
      ;;
    1m-gpu)
      # Peak 1M cold-prefill & c=32 decode throughput (pure GPU KV, no Host KV offload)
      export VLLM_DSV41_SUBWIDTH_GRAPHS="$full_subwidth"
      MAX_MODEL_LEN=1048576
      MAX_NUM_SEQS=32
      COMP_CFG="$full_comp_cfg"
      ;;
    256k-gpu|256k)
      # Balanced pure GPU KV (256K context, ~1.48M-2.56M KV tokens, c=32)
      export VLLM_DSV41_SUBWIDTH_GRAPHS="$full_subwidth"
      MAX_MODEL_LEN=262144
      MAX_NUM_SEQS=32
      COMP_CFG="$full_comp_cfg"
      ;;
    baseline)
      # Untuned reference configuration (128K context, c=8, legacy CUDA graph capture)
      MAX_MODEL_LEN=131072
      MAX_NUM_SEQS=8
      COMP_CFG='{"cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":48}'
      ;;
    *)
      echo "[profiles] ERROR: Unknown DS1214_PROFILE='${profile}'." >&2
      echo "[profiles] Supported: 512k-hostkv | 1m-hostkv | 1m-gpu | 256k-gpu | baseline" >&2
      return 1
      ;;
  esac

  export MAX_MODEL_LEN MAX_NUM_SEQS MAX_NUM_BATCHED_TOKENS KV_CACHE_MEMORY_BYTES SPEC_CFG COMP_CFG NEEDS_HOSTKV_PATCH
}
