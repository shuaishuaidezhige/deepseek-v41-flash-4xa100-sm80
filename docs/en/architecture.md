# System Architecture, Resource Budget & Mode Selection

[**English**](architecture.md) | [**简体中文**](../zh/architecture.md) | [← Back to README](../../README.md)

---

## 1. Hardware & Software Baseline

| Component | Verified Specification | Notes |
| --- | --- | --- |
| **GPUs** | 4× NVIDIA A100 80GB PCIe (SM80) | Same NUMA node, P2P enabled via PCIe Gen4 switch, **no NVLink** |
| **PCIe Switch** | Broadcom PEX880xx PCIe Gen4 (`1000:c010`) | Requires `iommu=pt` + `pci=disable_acs_redir` for full 95.35 GB/s Ring P2P |
| **Host CPU & RAM** | Dual-socket Xeon Gold 6354, ≥ 1 TiB RAM | Container requests 16+ CPU cores, 768 GiB–1 TiB memory |
| **Host OS / Driver** | Debian 12 (Linux 6.1), NVIDIA Driver `590.48.01` | Any modern Linux 6.1+ with matching NVIDIA container toolkit |
| **Base Image** | `canoziia/vllm-sm80@sha256:ef827782...` | vLLM `0.34.1rc1.dev337`, Python `3.14`, PyTorch `2.14.0+cu130`, CUDA `13.2` |
| **Model Weights** | `deepseek-ai/DeepSeek-V4.1-Flash-1214` | Official 48 safetensors shards (~476 GiB total), Engram CPU offload |

Auto-enabled SM80 kernels verified from runtime logs:
- `AMPERE_SPARSE_MLA_DSV41` (sparse MLA decode kernel for SM80)
- `nvfp4_ds_mla` (NVFP4 MLA attention path)
- Breakable CUDA graphs (`FULL_DECODE_ONLY`) + CuTe PCIe AllReduce (`AmpereAllReduce`)
- DSpark speculative decoding (`num_speculative_tokens=5`, `use_local_argmax_reduction=true`, `enable_adaptive_verification=true`)

---

## 2. Memory Budget (VRAM, System RAM & `/dev/shm`)

Running 48 shards (~476 GiB) on 4× 80 GiB GPUs (320 GiB total VRAM) with Engram CPU offload leaves very tight VRAM headroom on each A100 (~79.2 / 81.9 GiB used after graph capture). Planning VRAM and Host RAM budgets accurately prevents OOMs and preemptions:

### Per-GPU VRAM Breakdown (`~81,920 MiB` total per A100)

| Component | Per-GPU Allocation | Notes |
| --- | ---: | --- |
| Model weights (TP4 + Engram CPU offload) | `~74.8 GiB` | Loaded in BF16/NVFP4 hybrid layout |
| Fixed KV Cache Budget (`--kv-cache-memory-bytes`) | `2.24 GiB` (`2,400,000,000 B`) | In Host KV mode: `0.24 GiB` Hot-Buffer/Staging + `1.99 GiB` Indexer K & SWA pool |
| CUDA Graph Pool (`c=1..32, K=0..5`) | `1.09–1.46 GiB` | `1.09 GiB` (Host KV) / `1.46 GiB` (pure GPU) vs `0.46 GiB` (baseline `c=8`) |
| PyTorch / NCCL / Activation Headroom | `~1.0–1.5 GiB` | Keep `PYTORCH_ALLOC_CONF=expandable_segments:False` |
| **Peak Steady-State VRAM** | **`~79.2–79.5 / 80.0 GiB`** | Stable with `0` preemptions up to `c=32` |

### Host RAM Breakdown (`1 TiB` container limit)

| Volume / Region | Recommended Size | Purpose |
| --- | ---: | --- |
| `/mnt/ram` (`tmpfs`) | `512 GiB` | Stages all 48 weight shards (~476 GiB) from network storage (CephFS/NFS) for fast restart and zero storage jitter |
| `/dev/shm` (`tmpfs`) | `256 GiB` | Shared Host KV pool (`8.43 GiB` for 12,274 blocks = `6.41M–12.21M` tokens) + PyTorch/NCCL IPC |
| Process RSS + Engram CPU Offload | `~180–220 GiB` | Engram CPU-offloaded tables + Python/vLLM host memory |

> **Servers with `< 768 GiB` RAM**: If your model weights live on fast local NVMe SSDs/RAID, set `STAGE_TO_RAM=0` in `.env` or Deployment YAML to eliminate the `512 GiB` `/mnt/ram` tmpfs requirement completely.

---

## 3. Serving Profile Matrix (`DS1214_PROFILE`)

All five profiles are defined in a single source of truth ([`scripts/profiles.sh`](../../scripts/profiles.sh)) and can be selected via `DS1214_PROFILE` or hot-switched inside a running container using `ds1214-switch-mode <profile>`:

| Profile | `max_model_len` | `max_num_seqs` | Host KV Offload | KV Capacity (Tokens) | Best For |
| --- | ---: | ---: | :---: | --- | --- |
| **`512k-hostkv`** *(Recommended Default)* | `524,288` | `32` | **Enabled** (+TP4 patch) | **`6.41M–12.21M`** (`8.43 GiB` shm) | **Multi-tenant production**: huge prefix-cache pool, `c=32` (`2,726 tok/s` code), zero preemptions, protects against 1M OOM abuse |
| **`1m-hostkv`** | `1,048,576` | `32` | **Enabled** (+TP4 patch) | **`6.41M–12.21M`** (`6.1x–11.6x` @ 1M) | Multi-user **1M-context** workloads needing concurrent long-document prefix caching |
| **`1m-gpu`** | `1,048,576` | `32` | Disabled | `~1.48M–2.56M` (GPU) | **Peak single-request 1M prefill** (`9,802 tok/s` @ 970K) and **peak `c=32` decode** (`2,847 tok/s` structured) when concurrent long-context volume is moderate |
| **`256k-gpu`** | `262,144` | `32` | Disabled | `1.48M–2.56M` (GPU) | Short/medium context (`<= 256K`) with lowest TTFT (`21.2s` @ 256K) and zero `/dev/shm` KV I/O |
| **`baseline`** | `131,072` | `8` | Disabled | `1.03M–2.50M` (GPU) | Untuned A/B reference matching stock startup flags |

---

## 4. Why We Redesigned the Container & K8s Manifests

The original experimental manifest worked, but had several production hazards that this open-source release eliminates:

| Aspect | Legacy Ad-Hoc Manifest | This Open-Source Architecture |
| --- | --- | --- |
| **Patch Delivery** | Runtime patch executed from external PVC directory (`/root/.cache/huggingface/...`) | Baked into `docker/Dockerfile` at build time with `py_compile` verification (or mounted via immutable K8s `ConfigMap` in stock-image mode) |
| **Startup Internet Access** | Ran `apt-get update && apt-get install openssh-server` on every Pod start | **Zero runtime `apt-get`**, works in 100% air-gapped environments |
| **PID 1 & Signal Handling** | Backgrounded `run.sh &` and ran `sshd -D` as PID 1; vLLM crash left Pod `Ready`! | `exec vllm serve` as true **PID 1** with `trap cleanup EXIT` for `/dev/shm` hygiene |
| **Kubernetes Probes** | `readinessProbe: tcpSocket: port 22` (marked Pod Ready 12 min before vLLM loaded!) | Real HTTP `startupProbe` (up to 20 min) + `readinessProbe` + `livenessProbe` on `GET /health` |
| **SSH & Secrets** | Hardcoded SSH public key directly inside Deployment YAML | Zero SSH in production image; optional `Dockerfile.debug` requires external Secret mount |
| **Weight Staging** | Required custom `.download-.../manifest.json` | Auto-detects manifest SHA-256, falls back to standard HF `model.safetensors.index.json`, or skips RAM staging (`STAGE_TO_RAM=0`) |
