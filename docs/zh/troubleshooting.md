# 常见故障排查、FAQ 与多硬件拓扑适配指南

[**English**](../en/troubleshooting.md) | [**简体中文**](troubleshooting.md) | [← 返回中文主页](../../README_CN.md)

---

本文汇总在 4× / 8× A100 服务器部署 `DeepSeek-V4.1-Flash-1214` 时最常遇到的 8 类真实故障与排查方法，以及针对 **8 卡双 NUMA 跑双实例**、**A100 SXM4 (NVLink)**、**不同品牌 PCIe Switch** 的适配建议。

---

## 1. 一分钟硬件自检诊断表（`bench_hw_collectives.py`）

调任何 vLLM 参数之前，建议先短暂停止推理服务并执行 `python3 benchmarks/bench_hw_collectives.py`，对照下表即可一眼定位底层瓶颈：

| 检测指标 | 红灯（严重瓶颈） | 黄灯（部分受限） | 绿灯（健康 Gen4 Switch） | 根因与处理动作 |
| --- | --- | --- | --- | --- |
| **4 卡并行 Ring P2P（单卡）** | `< 8 GB/s`（如 `5.2 GB/s`） | `10–18 GB/s` | **`22–24 GB/s`**（聚合 `90–96 GB/s`） | 红灯 = 宿主机处于 `DMA-FQ` + PCIe ACS 折返状态，按 [PCIe ACS/IOMMU SOP](pcie-acs-iommu-sop.md) 修复。 |
| **两卡双向 P2P（16 MB）** | `< 22 GB/s` | `25–38 GB/s` | **`46–48 GB/s`** | 红灯 = ACS 重定向或跨 NUMA（`SYS`）互联，运行 `nvidia-smi topo -m` 核查。 |
| **单步 86× CuTe AllReduce（`M=48`）** | `> 8 ms` | `4.5–7.5 ms` | **`3.2–3.5 ms`**（`~38 µs`/次） | 关 ACS 后若仍偏慢，检查是否忘了移除旧的 `VLLM_DSV41_AMPERE_AR_RING_MIN_ROWS=192`。 |
| **GPU HBM2e 拷贝（256 MiB）** | `< 1,400 GB/s` | `1,400–1,550 GB/s` | **`~1,650 GB/s`** | 偏低通常意味着过热降频、功耗墙或 ECC 异常（`nvidia-smi -q -d PERFORMANCE`）。 |

---

## 2. 8 大高频踩坑与解决方案

### Q1. Kubernetes Pod 在拷贝权重启动阶段被 `OOMKilled`！
- **原因**：Linux cgroup 中，**`tmpfs`（`emptyDir: medium: Memory`）直接计入容器的 `resources.limits.memory`**。将 ~476 GiB 权重拷入 `/mnt/ram` + `8.43 GiB` `/dev/shm` Host KV + `~200 GiB` Engram CPU Offload 与进程 RSS，总计约需 **`720–800 GiB`**（推荐 `limits.memory: 1Ti`）。
- **解决**：
  - 宿主机内存 `>= 1 TiB`：保持 `limits.memory: 1Ti` 与 `STAGE_TO_RAM=1`。
  - 宿主机内存 `< 768 GiB`（如 512 GiB 服务器）且权重位于本地高速 NVMe 盘：设置 **`STAGE_TO_RAM=0`** 并移除 `/mnt/ram` 挂载，容器内存需求直接降至 `~250–300 GiB`。

### Q2. `c=8` 解码吞吐卡在 `~950 tok/s`，`c=32` 卡在 `~1,360 tok/s` 上不去！
- **原因**：宿主机尚未关闭 PCIe ACS 重定向 / 未开启 `iommu=pt`，4 卡 Ring P2P 被死锁在 `~5.2 GB/s/卡`。
- **解决**：
  1. **治本方案（`c=8` 提升 +45%～50%，`c=32` 翻倍）**：按 [docs/zh/pcie-acs-iommu-sop.md](pcie-acs-iommu-sop.md) 修改 GRUB 并重启。
  2. **暂不能重启时的临时缓解**：在 `.env` 或 YAML 中临时设置 `VLLM_DSV41_AMPERE_AR_RING_MIN_ROWS=192`（`c=8` 约 +4.9%）；**关 ACS 后务必删除该项恢复默认 `48`**。

### Q3. 我的服务器 PCIe Switch 不是 Broadcom `1000:c010` 怎么办？
- **解决**：在宿主机执行 `lspci -nn | grep -iE 'PLX|Broadcom|PEX|Switchtec|Microsemi|Astera|PCI bridge'` 查出实际的 `[vendor:device]` ID（如 Microchip Switchtec 或 PLX PEX87xx），将 GRUB 参数替换为：
  ```text
  iommu=pt pci=disable_acs_redir=pci:<VENDOR>:<DEVICE>
  ```
  重启后用 `lspci -vvv -d <VENDOR>:<DEVICE> | grep -E '^[0-9a-f]{2}:|ACSCtl:'` 验证全部端口出现 `ReqRed- CmpltRed-`。

### Q4. 开启 `VLLM_DSV41_HOST_KV_OFFLOAD=1` 后，TP4 长上下文 Prefill 偶发卡死或输出错乱！
- **原因**：原版 `host_kv_offload.py` 在 `num_unique >= 768` 时会触发跨卡 `all_gather`，而 4 卡稀疏 top-k 存在约 4% 同分 tie 差异，可能导致跨卡行错位或死锁。
- **解决**：确认幂等补丁已生效：
  ```bash
  python3 /opt/ds1214/patches/apply_01_prefill_local_gather.py
  # 预期输出：ALREADY PATCHED: .../host_kv_offload.py
  ```
  同时确保重启前已清理残留的 `/dev/shm/vllm_dsv41_host_kv_*.bin`（`scripts/entrypoint.sh` 与 `scripts/switch-mode.sh` 已自动处理）。

### Q5. 80 GB A100 在 CUDA Graph 捕获阶段报 CUDA OOM！
- **原因**：每张 A100 80GB 加载模型后占用约 `74.8 GiB` + 固定 KV 预算 `2.24 GiB` + CUDA Graph `1.1–1.5 GiB`（总计 `~79.2 / 80.0 GiB`），显存余量非常紧凑，盲目调高 `--kv-cache-memory-bytes` 或更改显存分配器都会触发 OOM。
- **解决**：
  - 务必保持 `PYTORCH_ALLOC_CONF=expandable_segments:False`、`--kv-cache-memory-bytes 2400000000` 和 `--engram-config '{"cpu_offload":true}'`。
  - 如需扩大 KV 容量，**切勿调大 GPU KV 字节数**，而是切换到 `DS1214_PROFILE=512k-hostkv` 或 `1m-hostkv`——Host KV 模式不仅把 KV 扩容 5×–6×，CUDA Graph 显存反而更省（`1.46 GiB → 1.09 GiB`）！

### Q6. 明明传了关闭思考参数，为什么 `reasoning_tokens` 仍大于 0？
- **原因**：不同脚本/旧版本模板曾混用 `{"thinking": false}` 与 `{"enable_thinking": false}`。
- **解决**：在当前版本中请统一传递 `"chat_template_kwargs": {"enable_thinking": false}`（`benchmarks/verify_functional.py` 会自动断言 `reasoning_tokens == 0`）；需要深度思考时传 `{"enable_thinking": true}` 并从 `delta.reasoning_content` 读取思考过程。

### Q7. 升级了新版 `canoziia/vllm-sm80` 镜像后，补丁脚本提示 `anchor A/B count != 1`！
- **原因**：你切换到了非固定 digest（`sha256:ef827782...`）的更新版上游镜像，上游可能已重构或原生合并了该修复。
- **解决**：在新镜像内查看 `resolve_and_fetch_prefill` 源码确认是否已默认关闭跨卡 `all_gather`：
  ```bash
  python3 -c "import inspect, vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.host_kv_offload as m; print(inspect.getsource(m.HostKVOffloadManager.resolve_and_fetch_prefill))"
  ```
  如上游已原生修复可跳过补丁；如仅是代码上下文微调，欢迎更新锚点并提 PR 回馈社区。

### Q8. 启动报错端口被占或 `/dev/shm` 空间不足！
- **解决**：排查并清理残留的 `VLLM::EngineCore` / `VLLM::Worker_TP` 进程（`pgrep -af vllm`），删除残留的 `/dev/shm/vllm_dsv41_host_kv_*.bin`，并确认 `df -h /dev/shm` 至少有 `32 GiB` 可用空间（推荐 `256 GiB`）。

---

## 3. 其他多卡硬件拓扑适配指南

### 场景 A：8× A100 80GB PCIe 整机部署 2 组独立 TP4 实例
常见双路 8 卡 A100 PCIe 机器（NUMA 0 挂 4 卡 + Switch 0，NUMA 1 挂 4 卡 + Switch 1）：
1. 用 `nvidia-smi topo -m` 确认处于同一 `PIX`/`PXB` 交换机下的两组 4 卡（通常为 `0,1,2,3` 与 `4,5,6,7`）。
2. **切勿让单个 TP4 实例跨 `SYS`（CPU UPI）混用两侧 GPU**；将实例 1 绑定 `CUDA_VISIBLE_DEVICES=0,1,2,3`，实例 2 绑定 `CUDA_VISIBLE_DEVICES=4,5,6,7`。
3. 宿主机关闭 PCIe ACS 后，**两侧 4 卡实例会同时获得 4.57× P2P 带宽释放**！
4. 内存优化技巧：若两套实例都部署同款 DeepSeek 模型，切勿各自拷贝两份 476 GiB 到独立 `tmpfs`（会吃掉 ~1 TiB 内存）；可在宿主机预建**一份共享只读 tmpfs** 挂载给两个容器，或基于本地高速 NVMe 设 `STAGE_TO_RAM=0` 共享 OS Page Cache。

### 场景 B：4× NVIDIA A100 80GB SXM4（NVLink / HGX 机型）
- **无需执行 PCIe ACS/IOMMU SOP**：NVLink（`nvidia-smi topo -m` 显示 `NV12`）直接走高速直连，不经过 PCIe Switch。
- **完全复用本仓库其余全部优化**：精确 Subwidth CUDA Graph（`c=1..32, K=0..5`）、DSpark 5 自适应验证、Host KV Offload（`512k-hostkv` / `1m-hostkv`）及 `apply_01_prefill_local_gather.py` 补丁。
- **额外可测项**：SXM4 上可用 `benchmarks/bench_compare.py` 对比开启/关闭 `--disable-custom-all-reduce` 的收益，欢迎通过社区 Benchmark 模板提交你的 SXM4 实测成绩！

### 场景 C：无独立 PCIe Switch、直连 CPU Root Complex（`PHB` / `SYS`）的 4 卡 PCIe 机型
- `iommu=pt` 仍有助于消除 DMA 地址转换开销，但 4 卡峰值 P2P 带宽上限受 CPU Root Complex / UPI 限制，无法达到 Switch 下的 95 GB/s。
- 建议在这类机型上用 `benchmarks/bench_post_collapse.py` 对比 `VLLM_DSV41_AMPERE_AR_RING_MIN_ROWS=192` 与默认值 `48`，以实测 `86× post_collapse` 耗时更低者为准。
