# Troubleshooting, FAQ & Multi-Hardware Adaptation Guide

[**English**](troubleshooting.md) | [**简体中文**](../zh/troubleshooting.md) | [← Back to README](../../README.md)

---

This guide covers the most common real-world pitfalls encountered when deploying `DeepSeek-V4.1-Flash-1214` on 4×/8× A100 servers, plus concrete adaptation recipes for different hardware topologies.

---

## 1. Quick Diagnostic Matrix (`bench_hw_collectives.py`)

Before tuning vLLM flags, stop vLLM briefly and run `python3 benchmarks/bench_hw_collectives.py`. Use this table to diagnose your PCIe interconnect immediately:

| Metric | Red (Severe Bottleneck) | Yellow (Partial) | Green (Healthy PCIe Gen4 Switch) | Root Cause / Action |
| --- | --- | --- | --- | --- |
| **4-GPU Ring P2P (per GPU)** | `< 8 GB/s` (e.g. `5.2 GB/s`) | `10–18 GB/s` | **`22–24 GB/s`** (`90–96 GB/s` agg) | Red = Linux `DMA-FQ` + PCIe ACS redirect bouncing through CPU Root Complex. Apply [PCIe ACS/IOMMU SOP](pcie-acs-iommu-sop.md). |
| **Pairwise Bidir P2P (16 MB)** | `< 22 GB/s` | `25–38 GB/s` | **`46–48 GB/s`** | Red = ACS redirect or cross-NUMA (`SYS`) topology. Check `nvidia-smi topo -m`. |
| **86× CuTe AllReduce (`M=48`)** | `> 8 ms` | `4.5–7.5 ms` | **`3.2–3.5 ms`** (`~38 µs`/AR) | If still high after disabling ACS, ensure `VLLM_DSV41_AMPERE_AR_RING_MIN_ROWS` is **unset** (default `48`). |
| **GPU HBM2e Copy (256 MiB)** | `< 1,400 GB/s` | `1,400–1,550 GB/s` | **`~1,650 GB/s`** | Low HBM bandwidth indicates thermal throttling or ECC/power-cap limits (`nvidia-smi -q -d PERFORMANCE`). |

---

## 2. Top 8 Real-World Failure Modes & Fixes

### Q1. Kubernetes Pod gets `OOMKilled` during startup weight staging!
- **Why**: In Linux cgroups, **`tmpfs` (`emptyDir: medium: Memory`) counts directly against container `resources.limits.memory`**! Staging ~476 GiB into `/mnt/ram` + `8.43 GiB` Host KV in `/dev/shm` + `~200 GiB` Engram CPU offload & Python RSS needs **`~720–800 GiB` total** (`limits.memory: 1Ti` recommended).
- **Fix**:
  - If your node has `>= 1 TiB` RAM: keep `limits.memory: 1Ti` and `STAGE_TO_RAM=1`.
  - If your node has `< 768 GiB` RAM (e.g., 512 GiB host) and fast local NVMe storage: set **`STAGE_TO_RAM=0`** and remove the `/mnt/ram` tmpfs mount! Container memory drops to `~250–300 GiB`.

### Q2. `c=8` decode throughput is stuck at `~950 tok/s` and `c=32` stalls at `~1,360 tok/s`!
- **Why**: Your host still has default PCIe ACS redirect and/or `DMA-FQ` enabled, capping 4-GPU Ring P2P to `~5.2 GB/s/GPU`.
- **Fix**:
  1. **Permanent fix (+45%–50% at `c=8`, 2× at `c=32`)**: Follow [docs/en/pcie-acs-iommu-sop.md](pcie-acs-iommu-sop.md).
  2. **Temporary no-reboot mitigation**: Set `VLLM_DSV41_AMPERE_AR_RING_MIN_ROWS=192` in `.env` or Deployment YAML (+4.9% at `c=8`). **Remember to unset it after disabling ACS!**

### Q3. My PCIe Switch is NOT Broadcom PEX880xx (`1000:c010`) — what GRUB flag should I use?
- **Fix**: Run `lspci -nn | grep -iE 'PLX|Broadcom|PEX|Switchtec|Microsemi|Astera|PCI bridge'` to find your switch's `[vendor:device]` ID (for example `11f8:4052` for Microchip Switchtec or `10b5:8747` for PLX PEX87xx), then set:
  ```text
  iommu=pt pci=disable_acs_redir=pci:<VENDOR>:<DEVICE>
  ```
  Verify with `lspci -vvv -d <VENDOR>:<DEVICE> | grep -E '^[0-9a-f]{2}:|ACSCtl:'` after reboot that every port shows `ReqRed- CmpltRed-`.

### Q4. Long-context prefill hangs or returns garbled text with `VLLM_DSV41_HOST_KV_OFFLOAD=1` on TP4!
- **Why**: Unpatched `host_kv_offload.py` runs cross-rank `all_gather` during prefill when `num_unique >= 768`, where ~4% per-rank top-k tie divergence causes row misalignment or deadlocks.
- **Fix**: Verify the idempotent patch is active:
  ```bash
  python3 /opt/ds1214/patches/apply_01_prefill_local_gather.py
  # Expected: ALREADY PATCHED: .../host_kv_offload.py
  ```
  And ensure stale `/dev/shm/vllm_dsv41_host_kv_*.bin` files are cleaned before restart (handled automatically by `scripts/entrypoint.sh` and `scripts/switch-mode.sh`).

### Q5. CUDA Out-of-Memory (OOM) during CUDA Graph capture on 80 GB A100!
- **Why**: Each A100 80GB holds ~74.8 GiB of model weights + 2.24 GiB fixed KV budget + 1.1–1.5 GiB CUDA graphs (`~79.2 / 80.0 GiB`). Changing allocator or raising `--kv-cache-memory-bytes` above `2400000000` can trip OOM during graph capture.
- **Fix**:
  - Keep `PYTORCH_ALLOC_CONF=expandable_segments:False` and `--kv-cache-memory-bytes 2400000000`.
  - Use `--engram-config '{"cpu_offload":true}'`.
  - If you need more KV capacity, **do NOT raise GPU KV bytes** — switch to `DS1214_PROFILE=512k-hostkv` or `1m-hostkv`, which actually *reduces* CUDA graph VRAM (`1.46 GiB → 1.09 GiB`) while expanding KV capacity 5×–6× in `/dev/shm`!

### Q6. `reasoning_tokens` is unexpectedly non-zero even when I tried to disable thinking!
- **Why**: Different upstream chat templates and older benchmark scripts used `{"thinking": false}` instead of `{"enable_thinking": false}`.
- **Fix**: Always pass `"chat_template_kwargs": {"enable_thinking": false}` for non-thinking requests (verified by `benchmarks/verify_functional.py`, which asserts `reasoning_tokens == 0`). Pass `{"enable_thinking": true}` when you want explicit reasoning traces in `delta.reasoning_content`.

### Q7. `apply_01_prefill_local_gather.py` fails with `AssertionError: anchor A/B count != 1` after upgrading `canoziia/vllm-sm80`!
- **Why**: You switched from the pinned digest (`sha256:ef827782...`) to a newer upstream `canoziia/vllm-sm80` build where `host_kv_offload.py` was refactored or already fixed upstream.
- **Fix**: Inspect the file inside the new image:
  ```bash
  python3 -c "import inspect, vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.host_kv_offload as m; print(inspect.getsource(m.HostKVOffloadManager.resolve_and_fetch_prefill))"
  ```
  If upstream already disables cross-rank `all_gather` by default, you can skip the patch; otherwise update the anchor in `patches/apply_01_prefill_local_gather.py` and submit a PR!

### Q8. `vllm serve` fails on startup with `Cannot bind` or stale `/dev/shm` quota errors!
- **Fix**: Check for orphaned `VLLM::EngineCore` or `VLLM::Worker_TP` processes (`pgrep -af vllm`), terminate them cleanly, and remove `/dev/shm/vllm_dsv41_host_kv_*.bin`. Always confirm `df -h /dev/shm` shows at least `32 GiB` free (`256 GiB` recommended).

---

## 3. Adapting to Other Multi-GPU Hardware Topologies

### Case A: 8× NVIDIA A100 80GB PCIe Server Running 2× Independent TP4 Replicas
On standard dual-socket 8× A100 PCIe servers (4 GPUs on NUMA 0 behind Switch 0, 4 GPUs on NUMA 1 behind Switch 1):
1. Run `nvidia-smi topo -m` to confirm which 4 GPUs share a `PIX` / `PXB` switch domain (`0,1,2,3` on NUMA 0 and `4,5,6,7` on NUMA 1).
2. **Never split a TP4 replica across `SYS` (CPU QPI/UPI)** — pin Replica 1 to `CUDA_VISIBLE_DEVICES=0,1,2,3` and Replica 2 to `CUDA_VISIBLE_DEVICES=4,5,6,7` (with distinct `--port` / containers and separate `/dev/shm` or isolated containers).
3. Disabling ACS on the switch ports (`docs/en/pcie-acs-iommu-sop.md`) accelerates **both** NUMA halves simultaneously!
4. Note memory sizing: Two concurrent replicas both staging 476 GiB into separate `tmpfs` mounts would require `~1.5 TiB` RAM — instead, mount **one shared read-only tmpfs** on the host (or use `STAGE_TO_RAM=0` on local NVMe RAID) so both replicas share the same 476 GiB page cache!

### Case B: 4× NVIDIA A100 80GB SXM4 (NVLink / HGX)
- **Skip the PCIe ACS/IOMMU SOP**: NVLink bypasses PCIe switches completely (`NV12` in `nvidia-smi topo -m`), so P2P runs at full NVLink bandwidth out of the box.
- **Keep**: Exact Subwidth CUDA Graphs (`c=1..32, K=0..5`), DSpark 5 adaptive verification, and Host KV Offload (`512k-hostkv` / `1m-hostkv`) + `apply_01_prefill_local_gather.py`.
- **Optional A/B test**: Because SXM4 has NVLink, benchmark with and without `--disable-custom-all-reduce` using `benchmarks/bench_compare.py` and feel free to contribute your SXM4 numbers via our Benchmark Issue Template!

### Case C: PCIe GPUs Without a Dedicated Switch (Direct CPU Root Complex `PHB` / `SYS`)
- If `nvidia-smi topo -m` shows `PHB` (same socket, separate Root Ports) or `SYS` (cross-socket), `iommu=pt` still removes DMA translation overhead, though peak 4-GPU P2P will remain bounded by CPU Root Complex / UPI bandwidth rather than a 95 GB/s switch fabric.
- In that topology, benchmark `VLLM_DSV41_AMPERE_AR_RING_MIN_ROWS=192` vs default `48` using `benchmarks/bench_post_collapse.py` and keep whichever gives lower `86× post_collapse` latency.
