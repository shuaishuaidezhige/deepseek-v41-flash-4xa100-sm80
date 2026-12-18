# 系统架构、资源预算与运行模式选型指南

[**English**](../en/architecture.md) | [**简体中文**](architecture.md) | [← 返回中文主页](../../README_CN.md)

---

## 1. 软硬件基准环境

| 组件 | 实测验证配置 | 说明 |
| --- | --- | --- |
| **GPU** | 4× NVIDIA A100 80GB PCIe (SM80) | 同 NUMA 节点，通过 PCIe Gen4 Switch 支持 P2P，**无 NVLink** |
| **PCIe 交换机** | Broadcom PEX880xx PCIe Gen4（`1000:c010`） | 开启 `iommu=pt` + `pci=disable_acs_redir` 后释放 `95.35 GB/s` 4 卡并行 Ring 带宽 |
| **宿主机 CPU / 内存** | 双路 Xeon Gold 6354，≥ 1 TiB RAM | 容器申请 16+ 核 CPU、768 GiB–1 TiB 内存 |
| **宿主机系统与驱动** | Debian 12（Linux 6.1），NVIDIA Driver `590.48.01` | 任意现代 Linux 6.1+ 搭配对应 NVIDIA Container Toolkit |
| **基础镜像** | `canoziia/vllm-sm80@sha256:ef827782...` | vLLM `0.34.1rc1.dev337`、Python `3.14`、PyTorch `2.14.0+cu130`、CUDA `13.2` |
| **模型权重** | `deepseek-ai/DeepSeek-V4.1-Flash-1214` | 官方原版 48 个 safetensors 分片（约 476 GiB），Engram CPU Offload |

运行日志已实测确认自动启用以下 SM80 关键特性：
- `AMPERE_SPARSE_MLA_DSV41`（SM80 稀疏 MLA 解码算子）
- `nvfp4_ds_mla`（NVFP4 MLA 注意力计算路径）
- 可中断 CUDA Graph（`FULL_DECODE_ONLY`）+ CuTe PCIe AllReduce（`AmpereAllReduce`）
- DSpark 投机解码（`num_speculative_tokens=5`、`use_local_argmax_reduction=true`、`enable_adaptive_verification=true`）

---

## 2. 显存、系统内存与 `/dev/shm` 资源预算

在 4 张 80 GiB A100（合计 320 GiB 显存）上运行 48 分片（~476 GiB）模型并启用 Engram CPU Offload 后，单卡显存余量极度紧凑（图捕获完成后单卡占用约 `79.2 / 81.9 GiB`）。精确控制显存与内存预算，是保证 32 并发下零 OOM、零抢占的核心前提：

### 单卡 VRAM 占用明细（单卡总计 `81,920 MiB`）

| 占用项 | 单卡分配 | 说明 |
| --- | ---: | --- |
| 模型权重（TP4 + Engram CPU Offload） | `~74.8 GiB` | BF16 / NVFP4 混合布局 |
| 固定 KV Cache 预算（`--kv-cache-memory-bytes`） | `2.24 GiB`（`2,400,000,000 B`） | Host KV 模式下划分为 `0.24 GiB` Hot-Buffer/Staging + `1.99 GiB` Indexer K & SWA 池 |
| CUDA Graph 显存开销（`c=1..32, K=0..5`） | `1.09–1.46 GiB` | Host KV 模式 `1.09 GiB` / 纯 GPU 模式 `1.46 GiB`（对比基线 `c=8` 为 `0.46 GiB`） |
| PyTorch / NCCL / 激活值余量 | `~1.0–1.5 GiB` | 务必保持 `PYTORCH_ALLOC_CONF=expandable_segments:False` |
| **稳态峰值显存** | **`~79.2–79.5 / 80.0 GiB`** | 实测 `c=32` 全负载下稳定运行，**`0` 次抢占** |

### 宿主机内存预算（容器上限 `1 TiB`）

| 挂载区域 / 内存用途 | 推荐配额 | 说明 |
| --- | ---: | --- |
| `/mnt/ram`（`tmpfs` 内存盘） | `512 GiB` | 启动时从网络盘（CephFS/NFS）并发拷贝并校验 48 个权重分片（~476 GiB），避免网络盘随机读抖动 |
| `/dev/shm`（`tmpfs` 共享内存） | `256 GiB` | 存放共享 Host KV 池（仅需 `8.43 GiB` 即可提供 12,274 块 = `6.41M–12.21M` tokens）及 PyTorch/NCCL IPC |
| 进程 RSS + Engram CPU Offload | `~180–220 GiB` | Engram CPU 卸载表与 vLLM 主机侧进程内存 |

> **宿主机内存小于 `768 GiB` 的服务器**：若模型权重已存放在本地高速 NVMe SSD/RAID 上，只需在 `.env` 或 K8s YAML 中设置 `STAGE_TO_RAM=0`，即可完全免除 `512 GiB` 的 `/mnt/ram` 内存盘开销。

---

## 3. 五档运行模式选型矩阵（`DS1214_PROFILE`）

五套运行配置统一维护于 [`scripts/profiles.sh`](../../scripts/profiles.sh)，启动时只需指定 `DS1214_PROFILE`，也可在运行中执行 `ds1214-switch-mode <模式>` 一键切换：

| 运行模式 | `max_model_len` | `max_num_seqs` | Host KV Offload | KV 容量（Tokens） | 推荐适用场景 |
| --- | ---: | ---: | :---: | --- | --- |
| **`512k-hostkv`** *(生产推荐默认)* | `524,288` | `32` | **启用**（+TP4 补丁） | **`6.41M–12.21M`**（`8.43 GiB` shm） | **多租户生产主力**：超大前缀缓存池、`c=32` 代码 `2,726 tok/s`、零抢占，同时避免单请求 1M 滥用打爆队列 |
| **`1m-hostkv`** | `1,048,576` | `32` | **启用**（+TP4 补丁） | **`6.41M–12.21M`**（1M 下 `6.1x–11.6x`） | 需要多用户并发进行 **1M 超长文档问答**与长会话前缀复用的业务 |
| **`1m-gpu`** | `1,048,576` | `32` | 关闭 | `~1.48M–2.56M`（纯 GPU） | 追求 **1M 极限冷启动 Prefill 速率**（970K 达 `9,802 tok/s`）与 **`c=32` 峰值解码吞吐**（结构化 `2,847 tok/s`），且超长会话并发数适中 |
| **`256k-gpu`** | `262,144` | `32` | 关闭 | `1.48M–2.56M`（纯 GPU） | 中长上下文（`<= 256K`），冷启动延迟最低（256K 仅 `21.2s`），无任何 `/dev/shm` KV 拷贝开销 |
| **`baseline`** | `131,072` | `8` | 关闭 | `1.03M–2.50M`（纯 GPU） | 原始未调优对照组，用于 A/B 对比复核 |

---

## 4. 相比原始实验脚本的工程化重构对比

| 维度 | 原始实验阶段 YAML | 本开源方案架构 |
| --- | --- | --- |
| **补丁交付** | 启动时从外部 PVC 目录动态执行补丁脚本 | 在 `docker/Dockerfile` 构建期固化并执行 `py_compile` 校验（原版镜像模式则通过不可变 `ConfigMap` 挂载） |
| **离线启动能力** | 每次 Pod 启动在线执行 `apt-get install openssh-server` | **零运行时 `apt-get`**，100% 适配内网/断网生产集群 |
| **PID 1 与退出清理** | 后台起 `run.sh &`、前台以 `sshd` 为 PID 1；vLLM 崩溃后 Pod 仍呈 `Ready` | 以 `exec vllm serve` 作为真正 **PID 1**，退出时 `trap` 自动清理 `/dev/shm` 残留文件 |
| **K8s 健康探针** | 仅检测 TCP 22 端口（模型还没加载完就提前就绪） | 真实 HTTP `startupProbe`（容忍 20 分钟冷预热）+ `readinessProbe` + `livenessProbe`（`GET /health`） |
| **SSH 与密钥安全** | SSH 公钥直接硬编码在 Deployment YAML 中 | 生产镜像零 SSH；可选 `Dockerfile.debug` 严禁内置密钥，必须由外部 Secret 挂载 |
| **权重加载通用性** | 强依赖特定下载器的 `.download-.../manifest.json` | 自动兼容 manifest SHA-256 校验、标准 HuggingFace `model.safetensors.index.json` 校验，以及 `STAGE_TO_RAM=0` 本地直挂 |
