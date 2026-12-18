---
name: Hardware Benchmark Report / 社区硬件基准提交
about: Share reproducible DeepSeek-V4.1-Flash benchmarks on your GPU topology
title: "[Benchmark] <GPU Model & Topology> - <Profile>"
labels: benchmark
---

## Hardware & Software Configuration / 软硬件配置
- **GPUs**: (e.g., 4× A100 80GB SXM4 / 4× A100 80GB PCIe / 8× A100 2×TP4)
- **Interconnect**: (NVLink / Broadcom PEX880xx / Microchip Switchtec / PHB / SYS)
- **IOMMU & ACS Status**: (`identity` + `ReqRed-` / `DMA-FQ` / NVLink)
- **Host CPU & RAM**:
- **NVIDIA Driver / CUDA / Image Digest**:
- **Profile (`DS1214_PROFILE`)**:

## 1. `nvidia-smi topo -m` & `bench_hw_collectives.py` Summary
```text
Paste sanitized hardware P2P & AllReduce summary here
```

## 2. `benchmarks/summarize.py` Output (`c=1, 4, 8, 16, 32`)
```text
Paste output of:
python3 benchmarks/summarize.py your-run.jsonl
```

## 3. Long-Context (`bench_longctx.py`) Results (Optional)
```text
Paste 128K / 256K / 512K / 970K results here
```
