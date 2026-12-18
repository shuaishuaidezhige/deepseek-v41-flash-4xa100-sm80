# ==============================================================================
# Production-hardened vLLM SM80 image for DeepSeek-V4.1-Flash-1214 on 4x A100
#
# Improvements over runtime-scripted deployments:
#   1. Bakes in the idempotent TP4 Host-KV prefill local-gather patch at build
#      time (with py_compile verification) instead of hot-patching from a PVC.
#   2. Zero runtime apt-get / internet dependency on container startup.
#   3. No SSH server and no hardcoded SSH keys in the production image.
#   4. Clean PID-1 entrypoint with graceful SIGTERM handling and real HTTP /health.
#   5. Profile-driven configuration (512k-hostkv | 1m-hostkv | 1m-gpu | 256k-gpu | baseline).
# ==============================================================================

ARG BASE_IMAGE=canoziia/vllm-sm80@sha256:ef827782c11520b69839cd3896b8c5cc56fcb7ee9cd7f00cca0c322674c69e14
FROM ${BASE_IMAGE}

LABEL org.opencontainers.image.title="DeepSeek-V4.1-Flash-1214 4x A100 SM80" \
      org.opencontainers.image.description="Optimized vLLM SM80 runtime for DeepSeek-V4.1-Flash-1214 on 4x NVIDIA A100 80GB PCIe" \
      org.opencontainers.image.licenses="MIT"

ENV DS1214_HOME=/opt/ds1214 \
    DS1214_PROFILE=512k-hostkv \
    STAGE_TO_RAM=1 \
    MODEL_SRC_DIR=/root/.cache/huggingface/DeepSeek-V4.1-Flash-1214 \
    MODEL_RAM_DIR=/mnt/ram/DeepSeek-V4.1-Flash-1214 \
    SERVED_MODEL_NAME=deepseek-ai/DeepSeek-V4.1-Flash-1214 \
    HOST=0.0.0.0 \
    PORT=8000 \
    HF_HUB_OFFLINE=1 \
    VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1 \
    PYTHONUNBUFFERED=1

WORKDIR ${DS1214_HOME}

# Copy patches, runtime scripts, and functional/benchmark verification utilities
COPY patches/apply_01_prefill_local_gather.py ${DS1214_HOME}/patches/apply_01_prefill_local_gather.py
COPY scripts/profiles.sh \
     scripts/entrypoint.sh \
     scripts/stage_weights.py \
     scripts/switch-mode.sh \
     scripts/healthcheck.sh \
     ${DS1214_HOME}/scripts/
COPY benchmarks/prompts.py \
     benchmarks/verify_functional.py \
     benchmarks/warmup.py \
     benchmarks/bench_compare.py \
     benchmarks/bench_longctx.py \
     benchmarks/bench_mixed.py \
     benchmarks/bench_hw_collectives.py \
     benchmarks/bench_post_collapse.py \
     benchmarks/summarize.py \
     ${DS1214_HOME}/benchmarks/

RUN chmod 755 ${DS1214_HOME}/scripts/*.sh \
    && chmod 644 ${DS1214_HOME}/scripts/*.py ${DS1214_HOME}/patches/*.py ${DS1214_HOME}/benchmarks/*.py \
    # Bake in the TP4 Host KV prefill local-gather patch at build time and verify bytecode
    && python3 ${DS1214_HOME}/patches/apply_01_prefill_local_gather.py \
    && python3 -m py_compile ${DS1214_HOME}/scripts/stage_weights.py ${DS1214_HOME}/benchmarks/*.py \
    && ln -sf ${DS1214_HOME}/scripts/switch-mode.sh /usr/local/bin/ds1214-switch-mode

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=900s --retries=3 \
    CMD ["/opt/ds1214/scripts/healthcheck.sh"]

ENTRYPOINT ["/opt/ds1214/scripts/entrypoint.sh"]
