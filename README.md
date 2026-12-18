<div align="center">

# DeepSeek-V4.1-Flash-1214 on 4× NVIDIA A100 80GB PCIe (SM80)

**Production Deployment, Container Image, PCIe ACS/IOMMU Tuning & 1M-Context Serving Stack**

[**English**](README.md) | [**简体中文**](README_CN.md)

[![Hardware](https://img.shields.io/badge/GPU-4x%20A100%2080GB%20PCIe%20%28SM80%29-76B900?style=flat-square&logo=nvidia)](docs/en/architecture.md)
[![Engine](https://img.shields.io/badge/Engine-vLLM%20SM80%20%2B%20DSpark%205-blue?style=flat-square)](docker/Dockerfile)
[![Context](https://img.shields.io/badge/Context-512K%20%2F%201M%20Tokens-purple?style=flat-square)](docs/en/benchmarks.md)
[![Throughput](https://img.shields.io/badge/c%3D32%20Peak-2%2C847%20tok%2Fs-brightgreen?style=flat-square)](docs/en/benchmarks.md)
[![P2P Ring](https://img.shields.io/badge/4--GPU%20Ring%20P2P-95.35%20GB%2Fs%20%284.57x%29-orange?style=flat-square)](docs/en/pcie-acs-iommu-sop.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE)

</div>

---

End-to-end, sanitized, production-ready deployment kit for serving **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** (official 48-shard weights, ~476 GiB) on **4× NVIDIA A100 80GB PCIe (no NVLink)** using vLLM SM80 (`canoziia/vllm-sm80`).

Through a **reversible host PCIe ACS + IOMMU passthrough fix**, **exact sub-width CUDA Graph capture (`c=1..32, K=0..5`)**, **TP4 Host KV Offload local-gather patching**, and **production container hardening**, this stack unlocks:

- **4.57× 4-GPU simultaneous Ring P2P bandwidth**: `5.22 GB/s/GPU` (`20.86 GB/s` agg) → **`23.84 GB/s/GPU` (`95.35 GB/s` agg)** on Broadcom PEX880xx PCIe Gen4 switches.
- **+47.5% to +49.8% concurrency-8 decode throughput**: `937 → 1,401 tok/s` (code), `996 → 1,491 tok/s` (structured), `637 → 839 tok/s` (prose).
- **Up to 2,847 tok/s aggregate decode at `c=32`** (`2,408 tok/s` wall-clock on code in `512k-hostkv`, **0 preemptions**), up from stock `max_num_seqs=8`.
- **2× faster long-context cold prefill** (`5,827 → 11,679 tok/s` @ 128K; `6,013 → 12,277 tok/s` @ 256K) and **100% Needle-in-a-Haystack accuracy up to 970K (~1M) tokens** with `< 2.85s` warm prefix-cache TTFT.
- **5×–6× larger KV cache pool** via `/dev/shm` Host KV Offload (`1.03M–2.50M` → **`6.41M–12.21M tokens`** using only `8.43 GiB` host RAM).

---

## Key Benchmark Results

All numbers below are measured on **4× NVIDIA A100 80GB PCIe** (same NUMA node, Xeon Gold 6354 host, no NVLink, Driver `590.48.01`, CUDA `13.2`, PyTorch `2.14.0+cu130`, `temperature=0`, `enable_thinking=False`, 512 output tokens). Raw JSONL/TXT datasets are archived in [`benchmarks/results/`](benchmarks/results/).

### 1. Hardware PCIe Interconnect Unlock (`iommu=pt` + `disable_acs_redir`)

| Hardware Metric | Default (`DMA-FQ` + ACS On) | Tuned (`identity` + ACS Off) | Improvement |
| --- | ---: | ---: | ---: |
| Pairwise Bidirectional P2P (16 MB) | `20.76 GB/s` | **`47.86–47.97 GB/s`** | **2.31×** |
| 4-GPU Simultaneous Ring P2P (per GPU) | `5.22 GB/s` | **`23.84 GB/s`** | **4.57×** |
| 4-GPU Simultaneous Ring P2P (aggregate) | `20.86 GB/s` | **`95.35 GB/s`** | **4.57×** |
| 86× CuTe PCIe AllReduce / step (`M=48`) | — | **`3.31 ms`** (`38.5 µs`/AR) | **2.27× faster than NCCL auto (`7.53 ms`)** |

### 2. End-to-End Inference Throughput (`decode_sum` / `wall` in tok/s)

| Stage / Profile | `c=1` Code (`decode` / `ITL`) | `c=8` Code (`decode_sum` / `wall`) | `c=8` Structured (`decode_sum` / `wall`) | `c=8` Prose (`decode_sum` / `wall`) | `c=32` Peak (`code` / `struct` / `prose`) | Max Context & KV Pool |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Stock Baseline** (`B0`, Pre-ACS, `c=8`) | `471` / `10.6 ms` | `937.3` / `848.3` | `995.7` / `816.5` | `637.3` / `597.4` | N/A (`max_num_seqs=8`) | `128K` (`1.03M–2.50M` GPU) |
| **Software Tuned** (`FINAL`, Pre-ACS, `c=32`) | `487.5` / `10.6 ms` | `978.1` / `863.1` | `1,034.9` / `849.5` | `654.9` / `631.1` | `1,360` / `1,390` / `1,178` | `256K` (`1.48M–2.56M` GPU) |
| **Post-ACS `256k-gpu`** (5-round median) | **`523.7`** / **`9.56 ms`** | **`1,382.3`** / **`1,210.7`** | **`1,491.4`** / **`1,173.4`** | **`836.4`** / **`770.1`** | `2,623` / `2,770` / `1,710` | `256K` (`1.48M–2.56M` GPU) |
| **Post-ACS `512k-hostkv`** *(Recommended)* | `~510` / `9.6 ms` | `1,364.3` / `1,180.0` | `1,466.4` / `1,145.4` | `832.4` / `764.7` | **`2,725.5`** / `2,756.3` / `1,687.9` | **`512K` (`6.41M–12.21M` Host KV)** |
| **Post-ACS `1m-gpu`** *(Peak 1M Speed)* | `~515` / `9.6 ms` | **`1,400.8`** / **`1,242.8`** | `1,485.5` / **`1,176.9`** | **`838.9`** / `770.6` | `2,634.1` / **`2,847.3`** / `1,701.5` | **`1M` (GPU KV)** |
| **Post-ACS `1m-hostkv`** *(Max 1M Capacity)* | `~510` / `9.6 ms` | `1,387.1` / `1,220.9` | `1,484.1` / `1,149.7` | `830.1` / `765.8` | `2,630.6` / `2,780.4` / `1,694.4` | **`1M` (`6.41M–12.21M` Host KV)** |

### 3. Long-Context & Needle-in-a-Haystack Verification (Post-ACS)

| Context | Mode | Cold TTFT | Cold Prefill Speed | Warm Prefix-Cache TTFT | Warm Decode Speed | Needle Pass |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| **128K** | `1m-gpu` / `512k-hostkv` | `11.14s` / `13.07s` | **`11,679`** / `9,951 tok/s` | **`0.65s`** | **`280–283 tok/s`** | **100% PASS** |
| **256K** | `256k-gpu` / `1m-gpu` | `21.18s` / `21.32s` | **`12,277`** / `12,200 tok/s` | **`0.92s`** / `0.97s` | **`304`** / `273 tok/s` | **100% PASS** |
| **512K** | `1m-gpu` / `512k-hostkv` | `46.12s` / `61.74s` | **`11,276`** / `8,423 tok/s` | **`1.56s`** / `1.84s` | `273` / **`299 tok/s`** | **100% PASS** |
| **970K (~1M)** | `1m-gpu` / `1m-hostkv` | `98.97s` / `123.33s` | **`9,802`** / `7,866 tok/s` | **`2.84s`** / `2.81s` | `241` / **`257 tok/s`** | **100% PASS** |

---

## System Architecture

```mermaid
flowchart TB
    Client["OpenAI-Compatible Clients / Gateway"] -->|"HTTP :8000 (/v1/chat/completions, /health, /metrics)"| VLLM

    subgraph Host["Host Server (Single NUMA Domain · Linux iommu=pt · ACS Redir Disabled)"]
        subgraph RAM["System Memory (~1 TiB RAM)"]
            Storage["Persistent Storage (CephFS / NFS / NVMe)<br/>48 Safetensors Shards (~476 GiB)"] -->|"Parallel Atomic Stage + SHA-256 / Index Check<br/>(POSIX_FADV_DONTNEED)"| Tmpfs["/mnt/ram tmpfs (512 GiB)"]
            Engram["Engram CPU Offload Table"]
            HostKV["/dev/shm Shared Host KV Pool<br/>8.43 GiB -> 6.41M-12.21M tokens"]
        end

        subgraph Container["Optimized vLLM SM80 Container (docker/Dockerfile)"]
            VLLM["PID 1: vllm serve (TP=4, BF16, DSpark-5, Subwidth Graphs c=1..32)<br/>+ Baked-in TP4 Local-Gather Prefill Patch"]
        end

        subgraph Switch["Broadcom PEX880xx PCIe Gen4 Switch (Non-Blocking · 95.35 GB/s Ring)"]
            G0["A100 80GB #0<br/>~79.2 GiB VRAM"] <-->|"47.9 GB/s bidir"| G1["A100 80GB #1<br/>~79.2 GiB VRAM"]
            G1 <-->|"47.9 GB/s bidir"| G2["A100 80GB #2<br/>~79.2 GiB VRAM"]
            G2 <-->|"47.9 GB/s bidir"| G3["A100 80GB #3<br/>~79.2 GiB VRAM"]
            G3 <-->|"47.9 GB/s bidir"| G0
        end

        Tmpfs --> VLLM
        Engram <--> VLLM
        HostKV <-->|"Local Rank Gather (Zero Cross-Rank Deadlock)"| VLLM
        VLLM <--> Switch
    end
```

---

## Engineering & Image Optimizations (Beyond Raw Scripts)

Compared with ad-hoc deployment YAMLs, this open-source release introduces **6 structural improvements**:

1. **Build-Time Patched Production Image ([`docker/Dockerfile`](docker/Dockerfile))**: Bakes the idempotent TP4 Host-KV prefill fix (`apply_01_prefill_local_gather.py`) into the image with `py_compile` validation—eliminating runtime `apt-get`, internet dependency on Pod boot, and external PVC patch drift.
2. **Zero-SSH Production Hardening + Real HTTP Probes**: Runs `vllm serve` cleanly as **PID 1** (graceful `SIGTERM` + `/dev/shm` cleanup) with real Kubernetes `startupProbe` / `readinessProbe` / `livenessProbe` on `GET /health`. Optional SSH debugging is isolated in [`docker/Dockerfile.debug`](docker/Dockerfile.debug) with zero hardcoded keys.
3. **Universal Weight Stager ([`scripts/stage_weights.py`](scripts/stage_weights.py))**: Auto-detects manifest SHA-256 verification, falls back seamlessly to standard HuggingFace `model.safetensors.index.json` validation, or bypasses tmpfs entirely (`STAGE_TO_RAM=0`) on NVMe hosts with `< 768 GiB` RAM.
4. **Single-Source Profile Matrix ([`scripts/profiles.sh`](scripts/profiles.sh))**: Switch among `512k-hostkv`, `1m-hostkv`, `1m-gpu`, `256k-gpu`, and `baseline` via a single `DS1214_PROFILE` variable across Docker Compose, Kubernetes, and OCI Standalone—or hot-switch live with `ds1214-switch-mode`.
5. **Four Ready-to-Run Deployment Paths**:
   - **Custom Image + Docker Compose** ([`deploy/docker-compose/`](deploy/docker-compose/docker-compose.yml))
   - **Custom Image + Kubernetes / Kustomize** ([`deploy/kubernetes/deployment.yaml`](deploy/kubernetes/deployment.yaml))
   - **Stock Upstream Image + Kubernetes ConfigMap** ([`deploy/kubernetes/deployment-stock-image.yaml`](deploy/kubernetes/deployment-stock-image.yaml)) — no image rebuild required!
   - **Rootless / Image-Locked OCI Standalone Runtime** ([`deploy/oci-standalone/`](deploy/oci-standalone/README.md)) — extracts pinned OCI layers + `patchelf` into user space.
6. **Automated Privacy & CI Guard ([`scripts/privacy_check.py`](scripts/privacy_check.py) + [`.github/workflows/ci.yml`](.github/workflows/ci.yml))**: Blocks accidental commits of RFC1918 private IPs, SSH keys, API tokens, local user paths, or internal hostnames.

---

## Repository Structure

```text
deepseek-v41-flash-4xa100-sm80/
├── README.md / README_CN.md           # Bilingual GitHub landing pages (EN / ZH)
├── CONTRIBUTING.md                    # Community contribution & benchmark submission guide
├── Makefile                           # Common download, build, deploy, verify, bench & lint commands
├── .env.example                       # Parameterized environment template
├── docker/
│   ├── Dockerfile                     # Production hardened image (TP4 patch baked in)
│   ├── Dockerfile.debug               # Optional OpenSSH debug overlay (zero baked keys)
│   └── build.sh                       # Reproducible amd64 image build & push script
├── patches/
│   └── apply_01_prefill_local_gather.py
├── scripts/
│   ├── download_weights.sh            # HuggingFace (hf_transfer/mirror) & ModelScope downloader + 48-shard check
│   ├── entrypoint.sh                  # Clean PID-1 entrypoint + graceful /dev/shm cleanup
│   ├── profiles.sh                    # Unified 5-profile serving matrix
│   ├── stage_weights.py               # Universal parallel atomic RAM weight stager
│   ├── switch-mode.sh                 # Live zero-rebuild profile switcher
│   ├── healthcheck.sh                 # HTTP /health readiness check
│   └── privacy_check.py               # Automated pre-publish secret/IP leak scanner
├── deploy/
│   ├── docker-compose/                # Bare-metal 4x A100 Docker Compose
│   ├── kubernetes/                    # Custom-image & stock-image K8s manifests + Service
│   ├── monitoring/                    # Prometheus ServiceMonitor & production alert rules
│   └── oci-standalone/                # Rootless OCI rootfs extractor + patchelf runtime
├── examples/
│   ├── client_openai.py               # Zero-dependency Python client (fast, reasoning, tool calling)
│   └── curl_examples.sh               # Copy-pasteable curl snippets
├── benchmarks/
│   ├── prompts.py                     # Code / Structured / Prose / Chinese prompts
│   ├── verify_functional.py           # 5-stage API, QA, stream & tool-call verifier
│   ├── warmup.py                      # CUDA graph & JIT warmup helper
│   ├── bench_compare.py               # Multi-concurrency JSONL benchmark
│   ├── bench_longctx.py               # 128K-970K Cold/Warm + Needle-in-a-Haystack
│   ├── bench_mixed.py                 # 7 decode streams + concurrent 32K prefill
│   ├── bench_hw_collectives.py        # HBM2e, NUMA, P2P pairwise/ring & 4-GPU AllReduce
│   ├── bench_post_collapse.py         # CuTe Lamport post_collapse & PCIe DMA Ring microbench
│   ├── summarize.py                   # Unified JSONL summarizer
│   └── results/                       # Archived verified raw JSONL/TXT results
└── docs/
    ├── en/                            # Architecture, PCIe SOP, Optimization Deep Dive, Benchmarks, Troubleshooting
    └── zh/                            # Full Chinese counterparts of every technical doc
```

---

## Quick Start

### Step 0: Download & Verify Official Model Weights (48 Shards, ~476 GiB)

Skip if you already have `deepseek-ai/DeepSeek-V4.1-Flash-1214` stored locally or on your cluster PVC:

```bash
# HuggingFace Hub (uses hf_transfer when installed)
./scripts/download_weights.sh /data/huggingface/DeepSeek-V4.1-Flash-1214

# Or via HuggingFace Mirror / ModelScope
HF_ENDPOINT=https://hf-mirror.com ./scripts/download_weights.sh /data/huggingface/DeepSeek-V4.1-Flash-1214
# DOWNLOAD_SOURCE=modelscope ./scripts/download_weights.sh /data/huggingface/DeepSeek-V4.1-Flash-1214
```

### Step 1 (Strongly Recommended): Unlock PCIe Switch P2P Bandwidth on the Host

If your 4× A100 PCIe GPUs sit behind a PCIe switch (e.g., Broadcom PEX880xx) with default Linux `DMA-FQ` + ACS redirect enabled, **do not skip this step**—it alone delivers a **4.57× P2P jump** and **+40% to +50% end-to-end throughput**.

Follow the 100% reversible GRUB-only guide: **[Host PCIe ACS + IOMMU Passthrough SOP](docs/en/pcie-acs-iommu-sop.md)**.

> If you cannot reboot the host yet, set `VLLM_DSV41_AMPERE_AR_RING_MIN_ROWS=192` in your `.env` / Deployment YAML as a temporary mitigation until ACS is disabled.

### Step 2: Build the Optimized Container Image (or Skip to Stock Image)

```bash
cp .env.example .env
# Edit IMAGE_NAME and MODEL_SRC_DIR in .env

# Build production image locally (amd64)
make build IMAGE_NAME=ghcr.io/<your-org>/deepseek-v41-flash-sm80:latest

# Optionally push to your registry (or trigger .github/workflows/docker-publish.yml)
make push IMAGE_NAME=ghcr.io/<your-org>/deepseek-v41-flash-sm80:latest
```

### Step 3: Deploy

<details>
<summary><b>Option A — Docker Compose (Bare-Metal 4× A100)</b></summary>

```bash
cp .env.example .env
# Set MODEL_SRC_DIR=/path/to/DeepSeek-V4.1-Flash-1214 and DS1214_PROFILE=512k-hostkv
docker compose -f deploy/docker-compose/docker-compose.yml --env-file .env up -d
docker logs -f deepseek-v41-flash-1214
```

</details>

<details>
<summary><b>Option B — Kubernetes with Custom Image (Recommended for Clusters)</b></summary>

```bash
# Edit image & PVC name in deploy/kubernetes/deployment.yaml
kubectl create namespace vllm --dry-run=client -o yaml | kubectl apply -f -
kubectl apply -k deploy/kubernetes
kubectl -n vllm get pods -w
```

</details>

<details>
<summary><b>Option C — Kubernetes with Stock Upstream Image (Zero Image Build)</b></summary>

```bash
kubectl create namespace vllm --dry-run=client -o yaml | kubectl apply -f -
kubectl -n vllm create configmap ds1214-patches \
  --from-file=patches/apply_01_prefill_local_gather.py \
  --dry-run=client -o yaml | kubectl apply -f -
kubectl -n vllm create configmap ds1214-scripts \
  --from-file=scripts/profiles.sh \
  --from-file=scripts/entrypoint.sh \
  --from-file=scripts/stage_weights.py \
  --from-file=scripts/switch-mode.sh \
  --from-file=scripts/healthcheck.sh \
  --dry-run=client -o yaml | kubectl apply -f -
kubectl apply -f deploy/kubernetes/deployment-stock-image.yaml
kubectl apply -f deploy/kubernetes/service.yaml
```

</details>

<details>
<summary><b>Option D — Rootless / Image-Locked OCI Standalone Runtime</b></summary>

See [`deploy/oci-standalone/README.md`](deploy/oci-standalone/README.md) for fetching pinned OCI layers and running Python 3.14 + CUDA 13.2 in user space via `patchelf`.

</details>

### Step 4: Verify, Call the API & Benchmark

```bash
# 5-stage functional test (/health, /v1/models, QA, streaming, tool calling)
make verify BASE_URL=http://127.0.0.1:8000

# Quick client examples (fast mode, reasoning mode, tool calling)
python3 examples/client_openai.py --base-url http://127.0.0.1:8000
bash examples/curl_examples.sh

# 5-round concurrency benchmark (c=8, c=4)
make bench-compare BASE_URL=http://127.0.0.1:8000

# Long-context + Needle-in-a-Haystack test
python3 benchmarks/bench_longctx.py --base-url http://127.0.0.1:8000 --lengths 128k,256k,512k

# Summarize archived reference datasets offline
python3 benchmarks/summarize.py benchmarks/results/B0-5r.jsonl benchmarks/results/FINAL-5r.jsonl benchmarks/results/POST_ACS_FINAL-5r.jsonl
```

### Step 5 (Optional): Production Prometheus Monitoring

Apply [`deploy/monitoring/prometheus-rules.yaml`](deploy/monitoring/prometheus-rules.yaml) to scrape `/metrics` and alert automatically on KV preemptions (`vllm:num_preemptions_total`), KV pool saturation (`> 85%`), queue backlog, and P95 inter-token latency spikes.

---

## Documentation Index

| Topic | English | 简体中文 |
| --- | --- | --- |
| System Architecture, Memory Budget & Mode Selection | [docs/en/architecture.md](docs/en/architecture.md) | [docs/zh/architecture.md](docs/zh/architecture.md) |
| Host PCIe ACS + IOMMU Passthrough SOP (4.57× P2P) | [docs/en/pcie-acs-iommu-sop.md](docs/en/pcie-acs-iommu-sop.md) | [docs/zh/pcie-acs-iommu-sop.md](docs/zh/pcie-acs-iommu-sop.md) |
| Optimization Deep Dive & Full Ablation Study (E1–E8 + Post-ACS) | [docs/en/optimization-deep-dive.md](docs/en/optimization-deep-dive.md) | [docs/zh/optimization-deep-dive.md](docs/zh/optimization-deep-dive.md) |
| Reproducible Benchmarks & Full Result Tables | [docs/en/benchmarks.md](docs/en/benchmarks.md) | [docs/zh/benchmarks.md](docs/zh/benchmarks.md) |
| Troubleshooting, FAQ & Multi-Hardware Adaptation (8× A100 / SXM4) | [docs/en/troubleshooting.md](docs/en/troubleshooting.md) | [docs/zh/troubleshooting.md](docs/zh/troubleshooting.md) |
| Community Contributions & Benchmark Submissions | [CONTRIBUTING.md](CONTRIBUTING.md) | [CONTRIBUTING.md](CONTRIBUTING.md) |

---

## Acknowledgements & Upstream Credits

- **[canoziia/vllm-sm80](https://github.com/canoziia/vllm-sm80)** — Upstream SM80 vLLM build (`AMPERE_SPARSE_MLA_DSV41`, `nvfp4_ds_mla`, CuTe PCIe AllReduce, breakable CUDA graphs, and Host KV offload support).
- **[domrockt/dsv41-sm80-hostkv](https://github.com/domrockt/dsv41-sm80-hostkv)** — Origin of the TP4 Host KV prefill local-gather patch (`01_prefill_local_gather.py`) and the 3-category speculative-decoding benchmark methodology (`code` / `structured` / `prose`).
- **[vLLM](https://github.com/vllm-project/vllm)** & **[DeepSeek-AI](https://github.com/deepseek-ai)** — Core inference engine and DeepSeek-V4.1-Flash model weights.

## License

This project is released under the [MIT License](LICENSE). Model weights remain governed by DeepSeek's upstream model license.
