# 优化原理深度解析与完整单变量消融实验（E1–E8 + Post-ACS）

[**English**](../en/optimization-deep-dive.md) | [**简体中文**](optimization-deep-dive.md) | [← 返回中文主页](../../README_CN.md)

---

本文完整记录我们在 **4× NVIDIA A100 80GB PCIe（无 NVLink）** 平台上定位性能瓶颈的严谨单变量消融实验过程，以及最终生产配置与工程化优化的设计依据。

---

## 1. 起点诊断：为什么默认部署吞吐明显偏低？

在原始基线（`B0`：`max_model_len=131072`、`max_num_seqs=8`、`max_cudagraph_capture_size=48`、宿主机默认开启 PCIe ACS）下：

- 并发从 `c=4` 升至 `c=8` 时，代码 `decode_sum` 仅增长 **+20.6%**（`776.9 → 937.3 tok/s`），结构化仅增长 **+25.3%**（`794.6 → 995.7 tok/s`），远低于无 ACS 阻塞 PCIe 交换机应有的 `+40%–45%` 扩展效率。
- 与此同时，单路（`c=1`）代码解码速率已达 `~471 tok/s`，说明瓶颈并非单卡算力不足，而是**随并发批大小与集合通信负载（`M`）剧烈放大的跨卡同步开销**。

---

## 2. 完整单变量消融实验总表（关 ACS 前 E1–E8 → 关 ACS 后）

以下每一行均在相同题库（`temperature=0`、`enable_thinking=False`、512 输出 token）下严格单变量验证：

| 实验编号 | 变量改动 | `c=8` 代码 (`dec` / `wall`) | `c=8` 结构化 (`dec` / `wall`) | `c=8` 散文 (`dec` / `wall`) | 结论与工程取舍 |
| --- | --- | ---: | ---: | ---: | --- |
| **`B0`** | 原始基线（`c=8`、`128K`、旧版图 `48`） | `937.3` / `848.3` | `995.7` / `816.5` | `637.3` / `597.4` | 对照基准（5 轮中位数） |
| **`E1`** | `VLLM_DSV41_AMPERE_AR_RING_MIN_ROWS=192` | `983.2` / `885.6` | `1,016.2` / `832.6` | `636.3` / `597.9` | **仅限关 ACS 前使用**：规避 ACS 折返下的 6 跳 Ring 惩罚（代码 +4.9%）；**关 ACS 后必须撤回恢复默认 `48`** |
| **`E2`** | 取消 `OMP_NUM_THREADS=4` + `ENGRAM_NUMA_INTERLEAVE=0` | `979.2` / `872.2` | `1,018.1` / `829.9` | `636.2` / `595.3` | **舍弃**：墙钟速度略低于固定 `OMP_NUM_THREADS=4` |
| **`E3`** | 精确 CUDA Graph 桶 `[1..8]` + `SUBWIDTH_GRAPHS="1..8:1-5"` | `986.6` / `892.4` | `1,034.2` / `848.2` | `645.3` / `607.4` | **保留**：移除弃用参数并精确覆盖全部 `K=0..5` 宽度（结构化 +3.9%、散文 +2%） |
| **`E4a`** | `VLLM_DSPARK_DRAFT_HEAD_FP8=0` | `958.6` / `865.2` | `1,011.8` / `837.7` | `641.6` / `601.4` | **舍弃**：关闭 FP8 Draft Head 导致 `c=8` 代码倒退 -2.8%、结构化 -2.2% |
| **`E4b`** | `num_speculative_tokens=3`（DSpark 3 对比 5） | `947.6` / `872.5` | `981.3` / `856.0` | `566.8` / `537.9` | **舍弃**：散文暴跌 -12.2%，代码/结构化亦下降；自适应 DSpark 5 全面胜出 |
| **`E5a`** | `max_num_batched_tokens=4096`（对比 `3072`） | `964.2` / `870.8` | `1,041.4` / `853.4` | `636.7` / `591.6` | **舍弃**：混合负载（7 路解码 + 32K Prefill）最大解码卡顿飙升至 `762.5 ms`（E5b 仅 `410.2 ms`） |
| **`E5b`** | 分块 Prefill 调度间隔微调（保持 `3072`） | `984.1` / `887.8` | `1,021.5` / `839.8` | `648.2` / `607.4` | **关键结论**：保持 `max_num_batched_tokens=3072` 可将并发长 Prefill 下的解码尾延迟卡顿减半（`762.5 → 410.2 ms`） |
| **`E6`** | 扩容 `max_num_seqs=32`、精确图 `[1..8,12,16,20,24,32]:1-5`、`max_tokens=192` | `960.7` / `877.0` | `1,037.3` / `850.2` | `636.8` / `594.6` | **保留**：完整解锁 `c=16/20/32` 下全宽 `K=5` 投机图，且对 `c=8` 零回归 |
| **`E7`** | 启用 Host KV Offload（1M）+ TP4 `apply_01_prefill_local_gather.py` | `949.6` / `852.3` | `1,016.7` / `825.9` | `636.5` / `594.2` | **保留（Host KV 模式）**：以 `< 2%` 短文本开销换取 **5×–6× KV 容量**（`6.41M–12.21M` tokens，仅占 `8.43 GiB` `/dev/shm`） |
| **`E8` / `FINAL`** | 纯 GPU `256K` + `c=32` + 全 Subwidth 图（关 ACS 前） | `978.1` / `863.1` | `1,034.9` / `849.5` | `654.9` / `631.1` | 关 ACS 前纯软件优化天花板（代码 +4.4%、结构化 +3.9%，解锁 `c=32`） |
| **`POST_ACS`** | **宿主机 `iommu=pt` + `disable_acs_redir=pci:1000:c010`** + 恢复默认 Ring (`48`) | **`1,382.3–1,400.8`** / **`1,210.7–1,242.8`** | **`1,484.1–1,491.4`** / **`1,173.4–1,176.9`** | **`836.4–838.9`** / **`770.1–774.1`** | **核心突破**：4 卡 Ring P2P **4.57×**，`c=8` **+47.5%～49.8%**，`c=32` **翻倍至 `2,847 tok/s`**，长上下文冷 Prefill **提速 2×**！ |

---

## 3. 四大决定性优化的技术原理解析

### 优化一：释放宿主机 PCIe 交换机 P2P 带宽（`iommu=pt` + `disable_acs_redir`）

TP4 推理中，DeepSeek-V4.1-Flash 每解码一步需执行约 **86 次 AllReduce / `post_collapse` 集合通信**（`H=5120`, BF16）。在 Linux 默认 `DMA-FQ` + PCIe Switch ACS 重定向开启时：
- 所有卡间 P2P DMA 流量都被迫经单一 Gen4 x16 上行口折返 CPU Root Complex，导致 4 卡并行 Ring 带宽暴跌至 **`5.22 GB/s/卡`（聚合 `20.86 GB/s`）**。
- 在关 ACS 前，即使解锁 `c=32`，聚合吞吐也被通信墙死死锁在 `~1,360–1,390 tok/s`。
- 开启 `iommu=pt` + `pci=disable_acs_redir=pci:1000:c010` 后：
  - 4 卡并行 Ring P2P 带宽跃升至 **`23.84 GB/s/卡`（聚合 `95.35 GB/s`）**（**4.57×**）。
  - CUDA Graph 回放下的 CuTe PCIe AllReduce（`M=48`）降至 **`38.5 µs`（每步 86 次仅需 `3.31 ms`）**——比 NCCL P2P auto（`7.53 ms`）快 **2.27×**，比 NCCL SHM（`16.74 ms`）快 **5.06×**。
  - `c=32` 峰值聚合吞吐直接翻倍至 **`2,725–2,847 tok/s`**。

### 优化二：精确并发桶与全宽度 Subwidth CUDA Graph（`c=1..32, K=0..5`）

启用自适应验证（`enable_adaptive_verification=true`）后，DSpark 会按文本可预测性动态调整验证宽度 `K ∈ {0..5}`（代码/结构化平均 `ver_k ≈ 4.92`，散文 `ver_k ≈ 1.01–2.9`）。
- 配置精确捕获桶 `[1,2,3,4,5,6,7,8,12,16,20,24,32]` + `max_decode_cudagraph_capture_tokens=192` + `VLLM_DSV41_SUBWIDTH_GRAPHS="1,2,3,4,5,6,7,8,12,16,20,24,32:1-5"`：
  1. `c=1..8` 每一档与高并发阶梯桶 `12..32` 在任意自适应宽度 `K=0..5` 下均 100% 命中静态 CUDA Graph，彻底消除回退 eager 与多余 padding。
  2. 将 `max_decode_cudagraph_capture_tokens` 设为 `192`（恰好覆盖 `32 × (1+5) = 192`），确保 `c=32` 满并发时仍能跑满 `K=5` 投机验证（`mean_acc_len ≈ 4.57`）。
  3. 捕获总耗时仅 `19–22 秒`，显存开销仅 `1.09 GiB`（Host KV 模式）或 `1.46 GiB`（纯 GPU 模式）。

### 优化三：安全稳定的 TP4 Host KV Offload（`apply_01_prefill_local_gather.py`）

4 卡加载 476 GiB 模型后，每卡仅余 `2.4 GB` 固定 KV 显存预算（纯 GPU 模式下可容纳 `1.03M–2.56M` tokens）。
- 启用 `VLLM_DSV41_HOST_KV_OFFLOAD=1` + `VLLM_DSV41_OFFLOAD_INDEXER_BLOCK_SIZE=1024` 后，仅用 `8.43 GiB` `/dev/shm` 共享内存即可将 KV 池扩容至 **`6.41M–12.21M tokens`**（即使在 1M 上下文下也支持 `6.11x–11.65x` 并发容量）。
- **关键稳定性修复**：原生 `host_kv_offload.py` 在 TP4 下当 `num_unique >= 768` 时会触发跨卡 `all_gather`，而稀疏 top-k 约 4% 的同分 tie 差异可能导致跨卡行错位或死锁。通过在镜像构建期固化 [`patches/apply_01_prefill_local_gather.py`](../../patches/apply_01_prefill_local_gather.py)，强制每个 TP Rank 从 `/dev/shm` 本地读取自身精确索引行，实测 **128K / 256K / 512K / 970K 大海捞针 100% 通过且零卡死**。

### 优化四：生产容器与全生命周期工程加固

除推理引擎调优外，本项目自研的 [`docker/Dockerfile`](../../docker/Dockerfile) + [`scripts/entrypoint.sh`](../../scripts/entrypoint.sh) 解决了落地运维中的全部痛点：
- **零启动期外网依赖**：彻底移除运行时 `apt-get` 与外部 PVC 补丁脚本依赖。
- **通用并行原子权重预热器**（`STAGE_WORKERS=6` + `POSIX_FADV_DONTNEED`）：自动兼容 manifest SHA-256 校验、标准 HuggingFace 索引校验及 `STAGE_TO_RAM=0` 本地 NVMe 直挂。
- **真正 PID 1 + 真实 `/health` 探针 + `/dev/shm` 退出自动清理**：彻底消除容器“假就绪”和残留共享内存泄漏。
