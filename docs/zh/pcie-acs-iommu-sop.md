# 宿主机 PCIe ACS + IOMMU 直通优化操作手册（4.57× P2P 提速）

[**English**](../en/pcie-acs-iommu-sop.md) | [**简体中文**](pcie-acs-iommu-sop.md) | [← 返回中文主页](../../README_CN.md)

---

> **适用环境**：通过 PCIe Gen4 交换机（如 Broadcom PEX880xx，`1000:c010`）挂载 4× 或 8× NVIDIA A100 80GB PCIe 的 Linux 宿主机（Debian/Ubuntu，Linux `6.1+`）。
>
> **安全红线**：**严禁**在宿主机当前 `DMA-FQ` 模式下带业务执行 `setpci` 热关 ACS（会导致立即 DMA fault 或整机硬重启）。本手册全部改动仅修改 **GRUB 内核引导参数**，**100% 可逆**。

---

## 1. 问题根因与实测收益

许多企业级 GPU 服务器在 Linux 出厂默认引导下同时开启：
- 全部 IOMMU 分组运行于 **`DMA-FQ`**（DMA 地址转换模式）
- PCIe 交换机全部下行端口开启 **ACS 重定向**（`ReqRed+ / CmpltRed+ / EgressCtrl+`）

这会导致同一 PCIe Switch 下的 4 张 A100 无法在交换机内部直接进行 P2P 转发，**所有卡间通信被迫折返至单一 Gen4 x16 上行链路到 CPU Root Complex 再下发**，造成严重的通信悬崖：

| 底层硬件与端到端实测指标（4× A100 PCIe + PEX880xx） | 默认状态（`DMA-FQ` + ACS 开启） | 优化后（`identity` + ACS 关闭） | 提升幅度 |
| --- | ---: | ---: | ---: |
| 两卡双向 P2P 带宽（16 MB） | `20.76 GB/s` | **`47.86–47.97 GB/s`** | **2.31×** |
| 四卡并行 Ring P2P（单卡） | `5.22 GB/s` | **`23.84 GB/s`** | **4.57×** |
| 四卡并行 Ring P2P（4 卡聚合） | `20.86 GB/s` | **`95.35 GB/s`** | **4.57×** |
| DeepSeek-V4.1-Flash `c=8` 代码 / 结构化（`decode_sum`） | `978 / 1,035 tok/s` | **`1,382 / 1,491 tok/s`** | **+41% / +44%** |
| DeepSeek-V4.1-Flash `128K` / `256K` 冷启动 Prefill | `5,827 / 6,013 tok/s` | **`11,311 / 12,277 tok/s`** | **1.94× / 2.04×** |

**前提确认**：请先确认宿主机**无**依赖严格 IOMMU/ACS 隔离的 VFIO / QEMU / KVM 虚拟机直通业务。

---

## 2. 阶段 0：维护前只读摸底（零中断，随时可先做）

### 2.1 K8s 运维机检查集群与节点 Pod（裸机可跳过）

```bash
# 1. 确认集群有其他 Ready 节点可承接漂移的系统控制器
kubectl get nodes -o wide

# 2. 列出目标 GPU 节点上的全部 Pod（记录同机其他 GPU 工作负载的 namespace 与 deployment 名称）
kubectl get pods -A --field-selector spec.nodeName=<GPU_NODE_NAME> -o wide

# 3. 检查 ingress / 存储控制器副本分布
kubectl get pods -n ingress-nginx -o wide
```

### 2.2 宿主机只读留底（在 `<GPU_HOST_IP>` 以 `root` 执行）

```bash
# 查看当前内核启动参数与 GRUB 配置
cat /proc/cmdline
grep -E '^GRUB_CMDLINE' /etc/default/grub

# 查看所有 IOMMU 组模式（DMA-FQ 或 identity）
awk '{c[$0]++} END {for (k in c) print k, c[k]}' /sys/kernel/iommu_groups/*/type

# 确认本机 PCIe Switch 的 vendor:device ID（Broadcom PEX880xx 为 1000:c010）
lspci -nn | grep -iE 'PLX|Broadcom|PEX|PCI bridge' | head -n 30

# 查看交换机端口当前 ACS 状态
lspci -vvv -d 1000:c010 | grep -E '^[0-9a-f]{2}:|ACSCtl:' | head -n 40

# 确认无 VFIO / 虚拟机依赖
lsmod | grep -i vfio || echo "NO_VFIO"
ps -ef | grep -iE 'qemu|libvirt' | grep -v grep || echo "NO_VM"
```

> **提示**：若你的服务器使用其他型号 PCIe Switch（非 `1000:c010`），请将下文 `1000:c010` 替换为 `lspci -nn` 查到的实际设备 ID，或在确认安全前提下使用 `pci=disable_acs_redir=pci:downstream`。

---

## 3. 阶段 1：K8s 安全排空节点（仅 K8s 集群执行）

```bash
# 1. 禁止新 Pod 调度至本节点（零中断）
kubectl cordon <GPU_NODE_NAME>

# 2. 主动优雅缩容绑死本节点的 GPU 服务
kubectl -n vllm scale deployment deepseek-v41-flash-1214 --replicas=0
# 若同宿主机另一半 NUMA 还运行着其他 GPU 服务，也一并缩容为 0：
# kubectl -n <other-ns> scale deployment <other-gpu-deploy> --replicas=0

# 等待所有 GPU Pod 完全退出
kubectl get pods -A --field-selector spec.nodeName=<GPU_NODE_NAME> -o wide

# 3. 排空其余可漂移控制器（切勿盲目加 --force，如遇 PDB 拦截请先核实业务）
kubectl drain <GPU_NODE_NAME> \
  --ignore-daemonsets \
  --delete-emptydir-data \
  --grace-period=60 \
  --timeout=5m

# 4. 确认节点上仅剩 DaemonSet
kubectl get pods -A --field-selector spec.nodeName=<GPU_NODE_NAME> -o wide
```

---

## 4. 阶段 2：宿主机 root 修改 GRUB 并重启

```bash
# 1. 确认全部 GPU 已无任何计算进程
nvidia-smi --query-compute-apps=gpu_bus_id,pid,process_name,used_memory --format=csv

# 2. 带时间戳精确备份 GRUB 配置
BAK="/etc/default/grub.bak.$(date +%Y%m%d-%H%M%S)"
cp -a /etc/default/grub "$BAK"
echo "Backup saved to: $BAK"

# 3. 写入内核参数：iommu=pt + 关闭全部 1000:c010 端口 ACS 重定向
#    （如原有 GRUB_CMDLINE_LINUX_DEFAULT 包含其他参数，请手动在引号内追加，勿覆盖原参数）
sed -i 's/^GRUB_CMDLINE_LINUX_DEFAULT="quiet"$/GRUB_CMDLINE_LINUX_DEFAULT="quiet iommu=pt pci=disable_acs_redir=pci:1000:c010"/' /etc/default/grub

# 4. 逐字核对 diff（确认只改了目标行且无拼写错误）
diff -u "$BAK" /etc/default/grub

# 5. 重新生成 GRUB 配置并核实已写入 grub.cfg
update-grub
grep -m 3 'iommu=pt' /boot/grub/grub.cfg

# 6. 重启宿主机
reboot
```

> **可选 BIOS 检查**：如 Supermicro `SYS-420GP-TNR` 等机型，也可在 BIOS 中确认 `Above 4G Decoding = Enabled` 及（可选）`Intel VT-d → ACS Control = Disabled`。不进 BIOS 仅通过上述 GRUB 参数即可生效。

---

## 5. 阶段 3：重启后严格验收（5 项全通过再拉起业务）

> **Linux 6.1 内核行为说明（`drivers/pci/pci.c`）**：
> - `pci_disable_acs_redir()` 打印的内核日志关键字为 **`disabled ACS redirect`**（而非 `Configured ACS`）。
> - 该函数只清除 `PCI_ACS_RR | PCI_ACS_CR | PCI_ACS_EC`，刻意保留 `SrcValid+` 与 `UpFwd+`；因此在 `lspci` 中看到 **`ReqRed- CmpltRed-`** 即表示已**完全生效**。

```bash
# 验收 1：确认内核启动参数生效
cat /proc/cmdline
# 预期包含：iommu=pt pci=disable_acs_redir=pci:1000:c010

# 验收 2：确认全部 IOMMU 分组转为直通模式 identity（无 DMA-FQ）
awk '{c[$0]++} END {for (k in c) print k, c[k]}' /sys/kernel/iommu_groups/*/type
# 预期输出：identity <数量>

# 验收 3：确认 dmesg 打印 IOMMU passthrough 与 disabled ACS redirect
dmesg | grep -iE 'Default domain type|disabled ACS redirect|DMAR: IOMMU' | head -n 40

# 验收 4：确认全部交换机端口显示 ReqRed- CmpltRed-
lspci -vvv -d 1000:c010 | grep -E '^[0-9a-f]{2}:|ACSCtl:' | head -n 40

# 验收 5：确认全部 GPU 识别与 P2P 拓扑正常
nvidia-smi -L
nvidia-smi topo -m
nvidia-smi topo -p2p r
```

---

## 6. 阶段 4：恢复调度与金标准性能验收

```bash
# K8s 节点恢复调度并重新拉起服务（注意：重启后 cordon 不会自动解除！）
kubectl get node <GPU_NODE_NAME>
kubectl uncordon <GPU_NODE_NAME>
kubectl apply -k deploy/kubernetes
kubectl -n vllm scale deployment deepseek-v41-flash-1214 --replicas=1
kubectl -n vllm get pods -w
```

### 性能金标准验收

1. **底层 P2P 带宽微基准**（在启动 vLLM 前，或短暂停服 1 分钟执行）：
   ```bash
   python3 benchmarks/bench_hw_collectives.py
   ```
   - **金标准**：两卡双向 P2P 跃升至 **`~46–48 GB/s`**；4 卡并行 Ring P2P 从 `~5.2 GB/s/卡` 跃升至 **`~23–24 GB/s/卡`（聚合 `~93–95 GB/s`）**。
2. **确认已移除关 ACS 前的临时规避参数**：
   - 确认环境变量 `VLLM_DSV41_AMPERE_AR_RING_MIN_ROWS` **未设置**（恢复默认 `48`），不再使用旧的 `192` 过渡值。
3. **端到端 5 轮吞吐验收**：
   ```bash
   python3 benchmarks/verify_functional.py --base-url http://127.0.0.1:8000
   python3 benchmarks/warmup.py --base-url http://127.0.0.1:8000 --streams 8
   python3 benchmarks/bench_compare.py --base-url http://127.0.0.1:8000 --streams 8,4 --rounds 5 > post-acs-5r.jsonl
   python3 benchmarks/summarize.py benchmarks/results/B0-5r.jsonl post-acs-5r.jsonl
   ```

---

## 7. 应急回退与兜底方案（100% 可逆）

### 回退至原状（宿主机 root）

```bash
ls -lt /etc/default/grub.bak.*
cp -a /etc/default/grub.bak.<时间戳> /etc/default/grub
update-grub
reboot
```

### 极少数兜底情况

若阶段 3 已确认 `identity` + `ReqRed- CmpltRed-`，但实测 4 卡 Ring P2P 仍停留在 `~5 GB/s/卡`（极少数主板/驱动组合下 `iommu_present` 仍触发绕行）：
1. 将 GRUB 中的 `iommu=pt` 改为 `intel_iommu=off`（保留 `pci=disable_acs_redir=pci:1000:c010`），执行 `update-grub && reboot`；或
2. 直接进入服务器 BIOS 关闭 **Intel VT-d** 与 **ACS Control**。
