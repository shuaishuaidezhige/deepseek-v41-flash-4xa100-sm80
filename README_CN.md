<div align="center">

# DeepSeek-V4.1-Flash-1214 四卡 NVIDIA A100 80GB PCIe（SM80）生产部署与全栈优化方案

**容器镜像构建 · 宿主机 PCIe ACS/IOMMU 调优 · 512K/1M 长上下文推理 · 自动化评测基准**

[**English**](README.md) | [**简体中文**](README_CN.md)

[![Hardware](https://img.shields.io/badge/GPU-4x%20A100%2080GB%20PCIe%20%28SM80%29-76B900?style=flat-square&logo=nvidia)](docs/zh/architecture.md)
[![Engine](https://img.shields.io/badge/Engine-vLLM%20SM80%20%2B%20DSpark%205-blue?style=flat-square)](docker/Dockerfile)
[![Context](https://img.shields.io/badge/Context-512K%20%2F%201M%20Tokens-purple?style=flat-square)](docs/zh/benchmarks.md)
[![Throughput](https://img.shields.io/badge/c%3D32%20峰值吞吐-2%2C847%20tok%2Fs-brightgreen?style=flat-square)](docs/zh/benchmarks.md)
[![P2P Ring](https://img.shields.io/badge/四卡%20Ring%20P2P-95.35%20GB%2Fs%20%284.57x%29-orange?style=flat-square)](docs/zh/pcie-acs-iommu-sop.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE)

</div>

---

本项目提供一套完整的、已彻底脱敏的生产级开源方案，用于在 **4× NVIDIA A100 80GB PCIe（无 NVLink）** 平台上基于 vLLM SM80（`canoziia/vllm-sm80`）高性能部署官方原版 **`deepseek-ai/DeepSeek-V4.1-Flash-1214`**（48 个分片，约 476 GiB）。

通过**100% 可逆的宿主机 PCIe ACS + IOMMU 直通优化**、**精确 Subwidth CUDA Graph 捕获（`c=1..32, K=0..5`）**、**TP4 Host KV Offload 本地收集补丁**以及**生产级镜像与编排重构**，实现以下实测收益：

- **四卡并行 Ring P2P 带宽跃升 4.57×**：Broadcom PEX880xx PCIe Gen4 交换机下，由 `5.22 GB/s/卡`（合计 `20.86 GB/s`）提升至 **`23.84 GB/s/卡`（合计 `95.35 GB/s`）**。
- **8 并发解码吞吐提升 +47.5% 至 +49.8%**：代码 `937 → 1,401 tok/s`、结构化输出 `996 → 1,491 tok/s`、英文散文 `637 → 839 tok/s`。
- **32 并发峰值聚合吞吐高达 `2,847 tok/s`**（生产推荐 `512k-hostkv` 模式下代码 `wall` 达 **`2,408 tok/s`**，**零抢占 `preemptions=0`**），突破原始基线 `max_num_seqs=8` 限制。
- **长上下文冷启动 Prefill 提速 2×**（128K：`5,827 → 11,679 tok/s`；256K：`6,013 → 12,277 tok/s`），最高支持 **970K（~1M）上下文大海捞针 100% 通过**，前缀缓存热命中 TTFT 低于 `2.85s`。
- **KV Cache 池扩容 5×–6×**：启用 `/dev/shm` Host KV Offload 后，仅占用 `8.43 GiB` 宿主机内存即可将 KV 容量从 `1.03M–2.50M` 扩展至 **`6.41M–12.21M tokens`**。

---

## 核心实测数据总览

以下所有数据均实测于 **4× NVIDIA A100 80GB PCIe**（同 NUMA 节点，Xeon Gold 6354 平台，无 NVLink，驱动 `590.48.01`，CUDA `13.2`，PyTorch `2.14.0+cu130`，`temperature=0`，`enable_thinking=False`，单请求 512 输出 token）。全部原始 JSONL/TXT 结果归档于 [`benchmarks/results/`](benchmarks/results/)。

### 1. 宿主机 PCIe 互连带宽释放（`iommu=pt` + `disable_acs_redir`）

| 底层硬件指标 | 默认状态（`DMA-FQ` + ACS 开启） | 优化后（`identity` + ACS 关闭） | 提升幅度 |
| --- | ---: | ---: | ---: |
| 两卡双向 P2P 带宽（16 MB） | `20.76 GB/s` | **`47.86–47.97 GB/s`** | **2.31×** |
| 四卡并行 Ring P2P（单卡） | `5.22 GB/s` | **`23.84 GB/s`** | **4.57×** |
| 四卡并行 Ring P2P（4 卡聚合） | `20.86 GB/s` | **`95.35 GB/s`** | **4.57×** |
| 单步 86× CuTe PCIe AllReduce（`M=48`） | — | **`3.31 ms`**（`38.5 µs`/次） | **比 NCCL auto (`7.53 ms`) 快 2.27×** |

### 2. 端到端推理吞吐对比（`decode_sum` / `wall`，单位 `tok/s`）

| 优化阶段 / 运行模式 | `c=1` 代码 (`decode` / `ITL`) | `c=8` 代码 (`decode_sum` / `wall`) | `c=8` 结构化 (`decode_sum` / `wall`) | `c=8` 散文 (`decode_sum` / `wall`) | `c=32` 峰值 (`代码` / `结构化` / `散文`) | 最大上下文与 KV 池容量 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **原始基线** (`B0`，关 ACS 前，`c=8`) | `471` / `10.6 ms` | `937.3` / `848.3` | `995.7` / `816.5` | `637.3` / `597.4` | 不支持 (`max_num_seqs=8`) | `128K` (`1.03M–2.50M` GPU) |
| **纯软件调优** (`FINAL`，关 ACS 前，`c=32`) | `487.5` / `10.6 ms` | `978.1` / `863.1` | `1,034.9` / `849.5` | `654.9` / `631.1` | `1,360` / `1,390` / `1,178` | `256K` (`1.48M–2.56M` GPU) |
| **关 ACS + `256k-gpu`**（5 轮中位数） | **`523.7`** / **`9.56 ms`** | **`1,382.3`** / **`1,210.7`** | **`1,491.4`** / **`1,173.4`** | **`836.4`** / **`770.1`** | `2,623` / `2,770` / `1,710` | `256K` (`1.48M–2.56M` GPU) |
| **关 ACS + `512k-hostkv`** *(生产推荐)* | `~510` / `9.6 ms` | `1,364.3` / `1,180.0` | `1,466.4` / `1,145.4` | `832.4` / `764.7` | **`2,725.5`** / `2,756.3` / `1,687.9` | **`512K` (`6.41M–12.21M` Host KV)** |
| **关 ACS + `1m-gpu`** *(1M 极致速度)* | `~515` / `9.6 ms` | **`1,400.8`** / **`1,242.8`** | `1,485.5` / **`1,176.9`** | **`838.9`** / `770.6` | `2,634.1` / **`2,847.3`** / `1,701.5` | **`1M` (纯 GPU KV)** |
| **关 ACS + `1m-hostkv`** *(1M 最大容量)* | `~510` / `9.6 ms` | `1,387.1` / `1,220.9` | `1,484.1` / `1,149.7` | `830.1` / `765.8` | `2,630.6` / `2,780.4` / `1,694.4` | **`1M` (`6.41M–12.21M` Host KV)** |

### 3. 长上下文冷/热 Prefill 与大海捞针验收（关 ACS 后）

| 上下文长度 | 运行模式 | 冷启动 TTFT | 冷启动 Prefill 速率 | 前缀缓存热命中 TTFT | 热命中解码速率 | 大海捞针通过率 |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| **128K** | `1m-gpu` / `512k-hostkv` | `11.14s` / `13.07s` | **`11,679`** / `9,951 tok/s` | **`0.65s`** | **`280–283 tok/s`** | **100% PASS** |
| **256K** | `256k-gpu` / `1m-gpu` | `21.18s` / `21.32s` | **`12,277`** / `12,200 tok/s` | **`0.92s`** / `0.97s` | **`304`** / `273 tok/s` | **100% PASS** |
| **512K** | `1m-gpu` / `512k-hostkv` | `46.12s` / `61.74s` | **`11,276`** / `8,423 tok/s` | **`1.56s`** / `1.84s` | `273` / **`299 tok/s`** | **100% PASS** |
| **970K (~1M)** | `1m-gpu` / `1m-hostkv` | `98.97s` / `123.33s` | **`9,802`** / `7,866 tok/s` | **`2.84s`** / `2.81s` | `241` / **`257 tok/s`** | **100% PASS** |

---

## 系统架构图

```mermaid
flowchart TB
    Client["OpenAI 兼容客户端 / API 网关"] -->|"HTTP :8000 (/v1/chat/completions, /health, /metrics)"| VLLM

    subgraph Host["GPU 宿主机（同 NUMA 域 · Linux iommu=pt · 已关闭 PEX880xx ACS 重定向）"]
        subgraph RAM["宿主机系统内存（~1 TiB RAM）"]
            Storage["持久化存储（CephFS / NFS / NVMe）<br/>48 个官方权重分片（~476 GiB）"] -->|"多线程原子拷贝 + SHA-256/索引校验<br/>（POSIX_FADV_DONTNEED 防页缓存污染）"| Tmpfs["/mnt/ram tmpfs 内存盘（512 GiB）"]
            Engram["Engram CPU Offload 权重表"]
            HostKV["/dev/shm 共享 Host KV 池<br/>8.43 GiB -> 6.41M-12.21M tokens"]
        end

        subgraph Container["优化版 vLLM SM80 生产容器（docker/Dockerfile）"]
            VLLM["PID 1: vllm serve（TP=4, BF16, DSpark-5, 精确 Subwidth 图 c=1..32）<br/>+ 构建期固化的 TP4 Host-KV 本地收集补丁"]
        end

        subgraph Switch["Broadcom PEX880xx PCIe Gen4 交换机（无阻塞直连 · 95.35 GB/s Ring）"]
            G0["A100 80GB #0<br/>~79.2 GiB 显存"] <-->|"47.9 GB/s 双向"| G1["A100 80GB #1<br/>~79.2 GiB 显存"]
            G1 <-->|"47.9 GB/s 双向"| G2["A100 80GB #2<br/>~79.2 GiB 显存"]
            G2 <-->|"47.9 GB/s 双向"| G3["A100 80GB #3<br/>~79.2 GiB 显存"]
            G3 <-->|"47.9 GB/s 双向"| G0
        end

        Tmpfs --> VLLM
        Engram <--> VLLM
        HostKV <-->|"各 TP Rank 本地读取（彻底规避跨卡 all_gather 死锁）"| VLLM
        VLLM <--> Switch
    end
```

---

## 本开源方案的 6 项自主工程化与镜像优化

相比早期把上百行脚本硬编码在 K8s YAML 中的实验方式，本开源仓库对**镜像构建、运行安全、启动稳定性与可维护性**做了全面重构：

1. **构建期固化补丁的生产镜像（[`docker/Dockerfile`](docker/Dockerfile)）**：在 `docker build` 阶段直接打入幂等 TP4 Host-KV 补丁（`apply_01_prefill_local_gather.py`）并执行 `py_compile` 校验，彻底消除 Pod 启动时 `apt-get` 联网安装和依赖外部 PVC 补丁脚本的漂移风险。
2. **零 SSH 生产安全加固 + 真实 HTTP 探针**：以 `vllm serve` 作为真正的 **PID 1**（支持 `SIGTERM` 优雅退出与 `/dev/shm` 残留文件自动清理），将就绪/存活/启动探针全部改为真实的 `GET /health`（替代旧方案只探 TCP 22 端口的假探针）。如需调试 SSH，可使用独立的 [`docker/Dockerfile.debug`](docker/Dockerfile.debug) 并通过 K8s Secret 挂载公钥，镜像中零硬编码密钥。
3. **通用权重预热器（[`scripts/stage_weights.py`](scripts/stage_weights.py)）**：自动识别三种模式——存在下载器 `manifest.json` 时启用 SHA-256 逐分片校验；标准 HuggingFace 权重目录自动按 `model.safetensors.index.json` 校验分片完整性并原子落盘；若宿主机内存不足 768 GiB 或已使用本地高速 NVMe，可设 `STAGE_TO_RAM=0` 直接跳过内存盘拷贝。
4. **单一数据源多模式配置（[`scripts/profiles.sh`](scripts/profiles.sh)）**：通过单一环境变量 `DS1214_PROFILE` 统一驱动 `512k-hostkv`、`1m-hostkv`、`1m-gpu`、`256k-gpu`、`baseline` 五套参数，覆盖 Docker Compose、Kubernetes 与 OCI Standalone，并支持容器内通过 `ds1214-switch-mode` 一键热切模式。
5. **四种开箱即用的部署形态**：
   - **自建优化镜像 + Docker Compose**（[`deploy/docker-compose/`](deploy/docker-compose/docker-compose.yml)）
   - **自建优化镜像 + Kubernetes / Kustomize**（[`deploy/kubernetes/deployment.yaml`](deploy/kubernetes/deployment.yaml)）
   - **免重打镜像：上游原版镜像 + Kubernetes ConfigMap**（[`deploy/kubernetes/deployment-stock-image.yaml`](deploy/kubernetes/deployment-stock-image.yaml)）
   - **受限环境：免 Root / 免换镜像的独立 OCI 根文件系统解包运行时**（[`deploy/oci-standalone/`](deploy/oci-standalone/README.md)）
6. **自动化隐私防泄漏审计与 CI 门禁（[`scripts/privacy_check.py`](scripts/privacy_check.py) + [`.github/workflows/ci.yml`](.github/workflows/ci.yml)）**：每次提交前及 GitHub Actions 自动扫描私网 IP（`10.x`/`172.16-31.x`/`192.168.x`）、SSH 密钥、Token、本机路径与内部节点名，确保开源仓库零敏感信息外泄。

---

## 仓库目录结构

```text
deepseek-v41-flash-4xa100-sm80/
├── README.md / README_CN.md           # 中英文双语 GitHub 主页
├── CONTRIBUTING.md                    # 社区共建与多硬件实测数据提交指南
├── Makefile                           # 一键下载、构建、部署、功能验收、压测与隐私扫描
├── .env.example                       # 参数化环境变量模板
├── docker/
│   ├── Dockerfile                     # 生产加固镜像（内置 TP4 补丁与运行脚本）
│   ├── Dockerfile.debug               # 可选调试叠加镜像（含 OpenSSH，无内置密钥）
│   └── build.sh                       # 可复现 amd64 镜像构建与推送脚本
├── patches/
│   └── apply_01_prefill_local_gather.py
├── scripts/
│   ├── download_weights.sh            # HuggingFace (hf_transfer/镜像) 与 ModelScope 权重下载校验脚本
│   ├── entrypoint.sh                  # 干净的 PID-1 启动入口与 /dev/shm 清理
│   ├── profiles.sh                    # 统一五档运行模式参数表
│   ├── stage_weights.py               # 通用多线程原子权重加载器
│   ├── switch-mode.sh                 # 运行中免重建一键切换模式脚本
│   ├── healthcheck.sh                 # 真实 HTTP /health 探针脚本
│   └── privacy_check.py               # 自动化隐私与敏感信息扫描器
├── deploy/
│   ├── docker-compose/                # 裸机 4×A100 Docker Compose 编排
│   ├── kubernetes/                    # 自建镜像版 & 上游原版 ConfigMap 版 K8s YAML
│   ├── monitoring/                    # Prometheus ServiceMonitor 与生产告警规则
│   └── oci-standalone/                # 受限环境独立 OCI 层解包 + patchelf 运行时
├── examples/
│   ├── client_openai.py               # 零依赖 Python 客户端示例（快速模式、思考模式、工具调用）
│   └── curl_examples.sh               # 开箱即用的 curl 调试命令集
├── benchmarks/
│   ├── prompts.py                     # 代码 / 结构化 / 散文 / 中文评测题库
│   ├── verify_functional.py           # 5 阶段端到端功能验收脚本（含工具调用）
│   ├── warmup.py                      # CUDA Graph 与 JIT 预热脚本
│   ├── bench_compare.py               # 多并发 JSONL 吞吐与接受率压测脚本
│   ├── bench_longctx.py               # 128K-970K 冷/热前缀缓存 + 大海捞针测试
│   ├── bench_mixed.py                 # 7 路解码 + 并发 32K 冷 Prefill 混合干扰测试
│   ├── bench_hw_collectives.py        # 硬件诊断：HBM2e / NUMA / P2P / 4 卡 AllReduce
│   ├── bench_post_collapse.py         # CuTe Lamport post_collapse 与 PCIe DMA Ring 微基准
│   ├── summarize.py                   # 统一 JSONL 结果汇总工具
│   └── results/                       # 已脱敏归档的全部实测原始数据
└── docs/
    ├── zh/                            # 完整中文技术文档（架构、ACS SOP、消融调优、压测、排错适配）
    └── en/                            # 1:1 对应的完整英文技术文档
```

---

## 快速开始

### 第零步：下载并校验官方权重（48 个分片，约 476 GiB）

若你的本地磁盘或集群 PVC 中尚未准备好 `deepseek-ai/DeepSeek-V4.1-Flash-1214` 权重，可直接执行：

```bash
# 使用 HuggingFace Hub（安装 hf_transfer 后自动并发加速）
./scripts/download_weights.sh /data/huggingface/DeepSeek-V4.1-Flash-1214

# 国内网络可使用 HF 镜像站或 ModelScope
HF_ENDPOINT=https://hf-mirror.com ./scripts/download_weights.sh /data/huggingface/DeepSeek-V4.1-Flash-1214
# DOWNLOAD_SOURCE=modelscope ./scripts/download_weights.sh /data/huggingface/DeepSeek-V4.1-Flash-1214
```

### 第一步（强烈建议）：释放宿主机 PCIe 交换机 P2P 带宽

如果你的 4 张 A100 PCIe 位于 PCIe Switch（如 Broadcom PEX880xx）下且宿主机仍为 Linux 默认 `DMA-FQ` + ACS 重定向开启状态，**请务必先完成宿主机引导参数优化**——仅此一步即可带来 **4.57× P2P 带宽飞跃**和 **+40%～+50% 推理吞吐提升**。

详见 100% 可逆的 GRUB 标准操作手册：**[宿主机 PCIe ACS + IOMMU 直通优化 SOP](docs/zh/pcie-acs-iommu-sop.md)**。

> 若当前暂不具备重启宿主机窗口，可在 `.env` 或 K8s YAML 中临时设置 `VLLM_DSV41_AMPERE_AR_RING_MIN_ROWS=192` 作为过渡缓解；关闭 ACS 后务必移除该项恢复默认阈值 `48`。

### 第二步：构建优化版生产镜像（或直接跳至原版镜像方案）

```bash
cp .env.example .env
# 按需修改 .env 中的 IMAGE_NAME 与 MODEL_SRC_DIR

# 本地构建 amd64 生产镜像
make build IMAGE_NAME=ghcr.io/<你的组织或用户名>/deepseek-v41-flash-sm80:latest

# 推送至镜像仓库（也可在 GitHub Actions 手动触发 docker-publish.yml 自动推送到 GHCR）
make push IMAGE_NAME=ghcr.io/<你的组织或用户名>/deepseek-v41-flash-sm80:latest
```

### 第三步：选择任意一种方式部署

<details>
<summary><b>方式 A — Docker Compose（裸机 4× A100 推荐）</b></summary>

```bash
cp .env.example .env
# 修改 MODEL_SRC_DIR=/你的模型权重目录 与 DS1214_PROFILE=512k-hostkv
docker compose -f deploy/docker-compose/docker-compose.yml --env-file .env up -d
docker logs -f deepseek-v41-flash-1214
```

</details>

<details>
<summary><b>方式 B — Kubernetes + 自建优化镜像（集群生产推荐）</b></summary>

```bash
# 按需替换 deploy/kubernetes/deployment.yaml 中的 image 与 PVC 名称
kubectl create namespace vllm --dry-run=client -o yaml | kubectl apply -f -
kubectl apply -k deploy/kubernetes
kubectl -n vllm get pods -w
```

</details>

<details>
<summary><b>方式 C — Kubernetes + 上游原版镜像（免重打镜像）</b></summary>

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
<summary><b>方式 D — 无换镜像权限环境的独立 OCI 运行时</b></summary>

详见 [`deploy/oci-standalone/README.md`](deploy/oci-standalone/README.md)，通过拉取固定 digest 的 OCI 层 + `patchelf` 在用户空间独立运行 Python 3.14 + CUDA 13.2 + vLLM SM80。

</details>

### 第四步：功能验收、API 调用与可复现压测

```bash
# 5 阶段端到端功能校验（/health、/v1/models、问答、流式解码、工具调用）
make verify BASE_URL=http://127.0.0.1:8000

# 零依赖 API 客户端示例（快速模式、开启思考模式、Function Calling 工具调用）
python3 examples/client_openai.py --base-url http://127.0.0.1:8000
bash examples/curl_examples.sh

# 5 轮 8 路/4 路并发吞吐对比压测
make bench-compare BASE_URL=http://127.0.0.1:8000

# 128K / 256K / 512K 长上下文 + 大海捞针验收
python3 benchmarks/bench_longctx.py --base-url http://127.0.0.1:8000 --lengths 128k,256k,512k

# 离线复核本仓库归档的实测对比数据
python3 benchmarks/summarize.py benchmarks/results/B0-5r.jsonl benchmarks/results/FINAL-5r.jsonl benchmarks/results/POST_ACS_FINAL-5r.jsonl
```

### 第五步（可选）：接入 Prometheus 生产监控与告警

应用 [`deploy/monitoring/prometheus-rules.yaml`](deploy/monitoring/prometheus-rules.yaml) 即可自动采集 `/metrics` 并对 KV 抢占（`vllm:num_preemptions_total`）、KV 池水位超过 `85%`、请求排队积压及 P95 逐字延迟异常进行告警。

---

## 详细技术文档导航

| 文档主题 | 简体中文 | English |
| --- | --- | --- |
| 系统架构、显存/内存/shm 预算与模式选型指南 | [docs/zh/architecture.md](docs/zh/architecture.md) | [docs/en/architecture.md](docs/en/architecture.md) |
| 宿主机 PCIe ACS + IOMMU 直通优化 SOP（4.57× P2P 提速） | [docs/zh/pcie-acs-iommu-sop.md](docs/zh/pcie-acs-iommu-sop.md) | [docs/en/pcie-acs-iommu-sop.md](docs/en/pcie-acs-iommu-sop.md) |
| 优化原理深度解析与完整单变量消融实验（E1–E8 + Post-ACS） | [docs/zh/optimization-deep-dive.md](docs/zh/optimization-deep-dive.md) | [docs/en/optimization-deep-dive.md](docs/en/optimization-deep-dive.md) |
| 完整基准测试方法与全部实测数据总表 | [docs/zh/benchmarks.md](docs/zh/benchmarks.md) | [docs/en/benchmarks.md](docs/en/benchmarks.md) |
| 常见故障排查、FAQ 与多硬件适配（8× A100 / SXM4 NVLink） | [docs/zh/troubleshooting.md](docs/zh/troubleshooting.md) | [docs/en/troubleshooting.md](docs/en/troubleshooting.md) |
| 社区贡献规范与硬件实测数据提交指南 | [CONTRIBUTING.md](CONTRIBUTING.md) | [CONTRIBUTING.md](CONTRIBUTING.md) |

---

## 致谢与上游引用

- **[canoziia/vllm-sm80](https://github.com/canoziia/vllm-sm80)** — 上游 SM80 vLLM 镜像构建（提供 `AMPERE_SPARSE_MLA_DSV41`、`nvfp4_ds_mla`、CuTe PCIe AllReduce、可中断 CUDA Graph 及 Host KV Offload 支持）。
- **[domrockt/dsv41-sm80-hostkv](https://github.com/domrockt/dsv41-sm80-hostkv)** — TP4 Host KV prefill 本地收集补丁（`01_prefill_local_gather.py`）与三类文本投机解码基准评测方法的原始来源。
- **[vLLM](https://github.com/vllm-project/vllm)** 与 **[DeepSeek-AI](https://github.com/deepseek-ai)** — 推理引擎框架与 DeepSeek-V4.1-Flash 官方开源权重。

## 开源协议

本仓库代码与文档基于 [MIT License](LICENSE) 开源；DeepSeek 模型权重遵循其上游官方模型许可协议。
