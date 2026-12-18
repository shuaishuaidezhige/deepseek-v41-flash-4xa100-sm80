# Optimization Deep Dive & Single-Variable Ablation Study (E1–E8 + Post-ACS)

[**English**](optimization-deep-dive.md) | [**简体中文**](../zh/optimization-deep-dive.md) | [← Back to README](../../README.md)

---

This document records the disciplined, single-variable ablation process used to diagnose bottlenecks on **4× NVIDIA A100 80GB PCIe (no NVLink)** and design our final production configuration.

---

## 1. Starting Point: Why Was Stock Performance Lagging?

At baseline (`B0`: `max_model_len=131072`, `max_num_seqs=8`, `max_cudagraph_capture_size=48`, default host PCIe ACS enabled):

- Scaling from `c=4` to `c=8` increased code `decode_sum` by only **+20.6%** (`776.9 → 937.3 tok/s`) and structured output by **+25.3%** (`794.6 → 995.7 tok/s`), far below the expected `+40%–45%` scaling seen on non-ACS PCIe switches.
- Single-stream (`c=1`) code decode was `~471 tok/s`, already healthy, proving the bottleneck scaled with **batch size & collective payload (`M`)** rather than single-GPU compute.

---

## 2. Complete Single-Variable Ablation Matrix (Pre-ACS E1–E8 → Post-ACS)

Every row below isolates a specific hypothesis on identical prompts (`temperature=0`, `enable_thinking=False`, 512 output tokens):

| Exp | Change Tested | `c=8` Code (`dec` / `wall`) | `c=8` Struct (`dec` / `wall`) | `c=8` Prose (`dec` / `wall`) | Verdict & Engineering Takeaway |
| --- | --- | ---: | ---: | ---: | --- |
| **`B0`** | Stock baseline (`c=8`, `128K`, legacy graph `48`) | `937.3` / `848.3` | `995.7` / `816.5` | `637.3` / `597.4` | Reference baseline (5-round median) |
| **`E1`** | `VLLM_DSV41_AMPERE_AR_RING_MIN_ROWS=192` | `983.2` / `885.6` | `1,016.2` / `832.6` | `636.3` / `597.9` | **Keep ONLY pre-ACS**: avoids 6-hop Ring penalty under ACS bounce (+4.9% code); **revert to default `48` after disabling ACS!** |
| **`E2`** | Unset `OMP_NUM_THREADS=4` + `ENGRAM_NUMA_INTERLEAVE=0` | `979.2` / `872.2` | `1,018.1` / `829.9` | `636.2` / `595.3` | **Drop**: slightly hurts wall-clock vs `OMP_NUM_THREADS=4` |
| **`E3`** | Exact CUDA Graph request buckets `[1..8]` + `SUBWIDTH_GRAPHS="1..8:1-5"` | `986.6` / `892.4` | `1,034.2` / `848.2` | `645.3` / `607.4` | **KEEP**: eliminates deprecated `max_cudagraph_capture_size` & covers every exact `K=0..5` width (+3.9% struct, +2% prose) |
| **`E4a`** | `VLLM_DSPARK_DRAFT_HEAD_FP8=0` | `958.6` / `865.2` | `1,011.8` / `837.7` | `641.6` / `601.4` | **Drop**: disabling FP8 draft head regresses `c=8` code (-2.8%) and struct (-2.2%) |
| **`E4b`** | `num_speculative_tokens=3` (DSpark 3 vs 5) | `947.6` / `872.5` | `981.3` / `856.0` | `566.8` / `537.9` | **Drop**: hurts prose severely (-12.2%) and reduces code/struct decode_sum; DSpark 5 with adaptive verification wins everywhere |
| **`E5a`** | `max_num_batched_tokens=4096` (vs `3072`) | `964.2` / `870.8` | `1,041.4` / `853.4` | `636.7` / `591.6` | **Drop**: during mixed workload (7 decode + 32K prefill), causes `762.5 ms` max decode stall (vs `410.2 ms` in E5b) |
| **`E5b`** | Chunked prefill scheduler interval tuning (`3072`) | `984.1` / `887.8` | `1,021.5` / `839.8` | `648.2` / `607.4` | **Insight**: keeping `max_num_batched_tokens=3072` cuts decode stall during concurrent 32K prefill nearly in half (`762.5 → 410.2 ms`) |
| **`E6`** | Expand `max_num_seqs=32`, capture `[1..8,12,16,20,24,32]:1-5`, `max_tokens=192` | `960.7` / `877.0` | `1,037.3` / `850.2` | `636.8` / `594.6` | **KEEP**: unlocks `c=16/20/32` with full `K=5` speculative graphs and **zero regression** at `c=8` |
| **`E7`** | Enable Host KV Offload (`1M` ctx) + TP4 `apply_01_prefill_local_gather.py` | `949.6` / `852.3` | `1,016.7` / `825.9` | `636.5` / `594.2` | **KEEP (Host KV profiles)**: expands KV pool **5×–6×** (`6.41M–12.21M` tokens in `8.43 GiB` `/dev/shm`) with minimal `<2%` short-request overhead |
| **`E8` / `FINAL`** | Pure GPU `256K` + `c=32` + full subwidth graphs (Pre-ACS) | `978.1` / `863.1` | `1,034.9` / `849.5` | `654.9` / `631.1` | Software-only ceiling under ACS-throttled PCIe (`+4.4%` code, `+3.9%` struct, unlocks `c=32`) |
| **`POST_ACS`** | **Host `iommu=pt` + `disable_acs_redir=pci:1000:c010`** + default Ring (`48`) | **`1,382.3–1,400.8`** / **`1,210.7–1,242.8`** | **`1,484.1–1,491.4`** / **`1,173.4–1,176.9`** | **`836.4–838.9`** / **`770.1–774.1`** | **BREAKTHROUGH**: **4.57×** P2P Ring, **+47.5%–49.8%** `c=8`, **2×** `c=32` (`2,847 tok/s`), **2×** long-ctx cold prefill! |

---

## 3. Deep Technical Explanation of the 4 Winning Optimizations

### Optimization 1: Unlocking Hardware PCIe P2P (`iommu=pt` + `disable_acs_redir`)

In TP4 inference, DeepSeek-V4.1-Flash executes **~86 AllReduce / `post_collapse` collectives per decode step** (hidden size `H=5120`, BF16). Under Linux default `DMA-FQ` + PCIe switch ACS redirect:
- Every peer-to-peer DMA transfer bounces up the single Gen4 x16 uplink to the CPU Root Complex and back down.
- 4-GPU simultaneous Ring P2P collapsed to **`5.22 GB/s/GPU` (`20.86 GB/s` agg)** — turning 86 collectives/step into the dominant wall-clock bottleneck at `c >= 4` and completely choking `c=16..32` (`FINAL` pre-ACS stalled at `~1,360 tok/s` at `c=32`!).
- After enabling `iommu=pt` + `pci=disable_acs_redir=pci:1000:c010`:
  - 4-GPU Ring P2P jumped to **`23.84 GB/s/GPU` (`95.35 GB/s` agg)** (**4.57×**).
  - CuTe PCIe AllReduce (`M=48`, CUDA Graph replay) dropped to **`38.5 µs` (`3.31 ms` for 86× AR/step)** — **2.27× faster than NCCL P2P auto (`7.53 ms`)** and **5.06× faster than NCCL SHM (`16.74 ms`)**!
  - `c=32` aggregate throughput doubled from `~1,360–1,390 tok/s` to **`2,725–2,847 tok/s`**.

### Optimization 2: Exact Bucket & Sub-Width CUDA Graphs (`c=1..32, K=0..5`)

With adaptive speculative verification (`enable_adaptive_verification=true`), DSpark dynamically varies the verification width `K ∈ {0, 1, 2, 3, 4, 5}` depending on task predictability (e.g., `avg_ver_k ≈ 4.92` on code/structured, `avg_ver_k ≈ 1.01–2.9` on prose).
- Stock `max_cudagraph_capture_size=48` only covered up to `c=8` and used legacy padding buckets.
- Configuring:
  ```json
  {
    "cudagraph_mode": "FULL_DECODE_ONLY",
    "decode_cudagraph_capture_request_sizes": [1,2,3,4,5,6,7,8,12,16,20,24,32],
    "max_decode_cudagraph_capture_requests": 32,
    "max_decode_cudagraph_capture_tokens": 192
  }
  ```
  paired with `VLLM_DSV41_SUBWIDTH_GRAPHS="1,2,3,4,5,6,7,8,12,16,20,24,32:1-5"` ensures:
  1. Every exact concurrency `1..8` and stepped high-concurrency bucket `12..32` hits a dedicated CUDA graph at **all** adaptive draft widths (`K=0..5`) with zero eager fallback.
  2. Setting `max_decode_cudagraph_capture_tokens=192` unlocks full `K=5` speculative verification (`32 × 6 = 192`) at `c=32`, keeping `mean_acc_len ≈ 4.57` even at 32 simultaneous streams!
  3. Total graph VRAM cost stays compact (`1.09 GiB` in Host KV mode, `1.46 GiB` in GPU-only mode, captured in `19–22s`).

### Optimization 3: Safe TP4 Host KV Offload (`apply_01_prefill_local_gather.py`)

With only `2.4 GB` per GPU left for KV cache after loading 476 GiB of weights, GPU-only KV holds `1.03M–2.56M` tokens (fine for moderate concurrency, tight under multiple 512K–1M sessions).
- Enabling `VLLM_DSV41_HOST_KV_OFFLOAD=1` + `VLLM_DSV41_OFFLOAD_INDEXER_BLOCK_SIZE=1024` reserves `0.24 GiB` GPU staging + `1.99 GiB` GPU Indexer/SWA pool and allocates a single shared **`8.43 GiB`** Host KV pool in `/dev/shm`, expanding total KV capacity to **`6.41M–12.21M tokens`** (`6.11x–11.65x` concurrency even at 1M context!).
- **Critical TP4 Fix**: On TP4, `host_kv_offload.py`'s distributed prefill `all_gather` (triggered when `num_unique >= 768`) can misalign rows or hang due to ~4% per-rank sparse top-k tie divergence. Baking in [`patches/apply_01_prefill_local_gather.py`](../../patches/apply_01_prefill_local_gather.py) forces every TP rank to gather its own exact rows directly from `/dev/shm`, delivering **100% Needle-in-a-Haystack pass at 128K, 256K, 512K, and 970K** with zero hangs.

### Optimization 4: Production Container & Lifecycle Engineering

Beyond raw engine flags, our custom [`docker/Dockerfile`](../../docker/Dockerfile) + [`scripts/entrypoint.sh`](../../scripts/entrypoint.sh) optimizes operational reliability:
- **Zero boot-time network dependency**: No `apt-get`, no external patch downloads.
- **Parallel SHA-256 / Index-verified tmpfs weight staging** (`STAGE_WORKERS=6` + `POSIX_FADV_DONTNEED`): Prevents slow network storage from stalling model load or thrashing host page cache, while remaining optional (`STAGE_TO_RAM=0`) for NVMe-backed hosts.
- **True PID 1 + Real `/health` probes**: Eliminates false-ready Pods during the 10–13 min cold weight-staging window and ensures `/dev/shm/vllm_dsv41_host_kv_*.bin` is always cleaned on shutdown.
