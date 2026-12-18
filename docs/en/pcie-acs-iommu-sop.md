# Host PCIe ACS + IOMMU Passthrough SOP (4.57× P2P Speedup)

[**English**](pcie-acs-iommu-sop.md) | [**简体中文**](../zh/pcie-acs-iommu-sop.md) | [← Back to README](../../README.md)

---

> **Target Environment**: Multi-GPU PCIe servers (e.g., 4× or 8× NVIDIA A100 80GB PCIe) connected through PCIe Gen4 switches such as Broadcom PEX880xx (`1000:c010`), running Debian/Ubuntu Linux (`6.1+`).
>
> **CRITICAL SAFETY RULE**: **NEVER** run live `setpci` commands to disable ACS while the host IOMMU is in `DMA-FQ` mode and GPU workloads are running — doing so can cause immediate DMA faults or hard host reboots! This SOP modifies **GRUB boot parameters only** and is **100% reversible**.

---

## 1. Root Cause & Verified Speedup

On many enterprise GPU servers, the out-of-the-box Linux configuration boots with:
- All IOMMU groups in **`DMA-FQ`** (DMA translation enabled)
- PCIe Access Control Services (**ACS**) redirect bits (`ReqRed+`, `CmpltRed+`, `EgressCtrl+`) enabled on every PCIe switch port

Under this default configuration, **all GPU-to-GPU P2P traffic is forced up through the single PCIe Gen4 x16 uplink to the CPU Root Complex and back down**, collapsing switch-local P2P bandwidth:

| Measured Hardware Metric (4× A100 PCIe behind PEX880xx) | Before (`DMA-FQ` + ACS On) | After (`identity` + ACS Off) | Speedup |
| --- | ---: | ---: | ---: |
| Pairwise Bidirectional P2P (16 MB) | `20.76 GB/s` | **`47.86–47.97 GB/s`** | **2.31×** |
| 4-GPU Simultaneous Ring P2P (per GPU) | `5.22 GB/s` | **`23.84 GB/s`** | **4.57×** |
| 4-GPU Simultaneous Ring P2P (aggregate) | `20.86 GB/s` | **`95.35 GB/s`** | **4.57×** |
| DeepSeek-V4.1-Flash `c=8` Code / Structured (`decode_sum`) | `978 / 1,035 tok/s` | **`1,382 / 1,491 tok/s`** | **+41% / +44%** |
| DeepSeek-V4.1-Flash `128K` / `256K` Cold Prefill | `5,827 / 6,013 tok/s` | **`11,311 / 12,277 tok/s`** | **1.94× / 2.04×** |

**Prerequisites**: Confirm the host has **no** VFIO / QEMU / KVM GPU-passthrough VMs relying on strict IOMMU DMA isolation between PCIe switch downstream ports.

---

## 2. Stage 0 — Read-Only Pre-Check (Zero Downtime)

### 2.1 Kubernetes Operator Check (Skip if Bare-Metal)

```bash
# 1. Confirm other Ready nodes exist to take over displaced system controllers
kubectl get nodes -o wide

# 2. List all Pods currently running on the target GPU node
kubectl get pods -A --field-selector spec.nodeName=<GPU_NODE_NAME> -o wide

# 3. Check ingress / storage controller replica distribution
kubectl get pods -n ingress-nginx -o wide
```

### 2.2 GPU Host Read-Only Snapshot (Run as `root` on `<GPU_HOST_IP>`)

```bash
# Current kernel cmdline and GRUB config
cat /proc/cmdline
grep -E '^GRUB_CMDLINE' /etc/default/grub

# Check IOMMU group domain types (DMA-FQ vs identity)
awk '{c[$0]++} END {for (k in c) print k, c[k]}' /sys/kernel/iommu_groups/*/type

# Identify your PCIe switch vendor:device ID (Broadcom PEX880xx = 1000:c010)
lspci -nn | grep -iE 'PLX|Broadcom|PEX|PCI bridge' | head -n 30

# Inspect current ACS control bits on the switch ports
lspci -vvv -d 1000:c010 | grep -E '^[0-9a-f]{2}:|ACSCtl:' | head -n 40

# Confirm no VFIO/VM workloads depend on strict IOMMU isolation
lsmod | grep -i vfio || echo "NO_VFIO"
ps -ef | grep -iE 'qemu|libvirt' | grep -v grep || echo "NO_VM"
```

> **Note**: If your PCIe switch has a different `vendor:device` ID (not `1000:c010`), replace `1000:c010` below with the exact PCI ID shown by `lspci -nn`, or use `pci=disable_acs_redir=pci:downstream` where appropriate for your platform.

---

## 3. Stage 1 — Gracefully Drain the Node (Kubernetes Only)

```bash
# 1. Prevent new Pods from scheduling onto the node
kubectl cordon <GPU_NODE_NAME>

# 2. Gracefully scale down GPU Deployments pinned to this node
kubectl -n vllm scale deployment deepseek-v41-flash-1214 --replicas=0
# Scale down any co-located GPU deployments on the other NUMA half if present:
# kubectl -n <other-ns> scale deployment <other-gpu-deploy> --replicas=0

# Wait until GPU Pods terminate cleanly
kubectl get pods -A --field-selector spec.nodeName=<GPU_NODE_NAME> -o wide

# 3. Drain remaining movable controllers (do NOT blindly pass --force; respect PDBs)
kubectl drain <GPU_NODE_NAME> \
  --ignore-daemonsets \
  --delete-emptydir-data \
  --grace-period=60 \
  --timeout=5m

# 4. Confirm only DaemonSets remain on the node
kubectl get pods -A --field-selector spec.nodeName=<GPU_NODE_NAME> -o wide
```

---

## 4. Stage 2 — Update GRUB & Reboot (Run as `root` on GPU Host)

```bash
# 1. Confirm zero compute processes remain on all GPUs
nvidia-smi --query-compute-apps=gpu_bus_id,pid,process_name,used_memory --format=csv

# 2. Create a timestamped backup of /etc/default/grub
BAK="/etc/default/grub.bak.$(date +%Y%m%d-%H%M%S)"
cp -a /etc/default/grub "$BAK"
echo "Backup saved to: $BAK"

# 3. Append iommu=pt and pci=disable_acs_redir=pci:1000:c010
#    (Adjust the sed pattern if your existing GRUB_CMDLINE_LINUX_DEFAULT has extra flags!)
sed -i 's/^GRUB_CMDLINE_LINUX_DEFAULT="quiet"$/GRUB_CMDLINE_LINUX_DEFAULT="quiet iommu=pt pci=disable_acs_redir=pci:1000:c010"/' /etc/default/grub

# 4. Verify the exact single-line diff before regenerating grub.cfg
diff -u "$BAK" /etc/default/grub

# 5. Update GRUB and confirm the new parameters appear in grub.cfg
update-grub
grep -m 3 'iommu=pt' /boot/grub/grub.cfg

# 6. Reboot host
reboot
```

> **Optional BIOS Check**: On platforms like Supermicro `SYS-420GP-TNR`, you can also confirm `Above 4G Decoding = Enabled` and optionally `ACS Control = Disabled` under `Advanced -> Chipset Configuration -> North Bridge -> IIO Configuration -> Intel VT-d`. However, the GRUB parameters alone are sufficient without entering BIOS.

---

## 5. Stage 3 — Post-Reboot Verification (All 5 Checks Must Pass)

> **Linux 6.1 Kernel Note (`drivers/pci/pci.c`)**:
> - The kernel log message emitted by `pci_disable_acs_redir()` is **`disabled ACS redirect`** (not `Configured ACS`).
> - `pci_disable_acs_redir()` clears `PCI_ACS_RR | PCI_ACS_CR | PCI_ACS_EC` (`ReqRed-`, `CmpltRed-`, `EgressCtrl-`) and intentionally preserves `SrcValid+` and `UpFwd+`. Seeing **`ReqRed- CmpltRed-`** on every switch port means ACS redirection is **fully disabled**.

```bash
# Check 1: Kernel command line contains both flags
cat /proc/cmdline
# Expected: ... iommu=pt pci=disable_acs_redir=pci:1000:c010

# Check 2: All IOMMU groups switched to passthrough (`identity`, zero `DMA-FQ`)
awk '{c[$0]++} END {for (k in c) print k, c[k]}' /sys/kernel/iommu_groups/*/type
# Expected: identity <count>

# Check 3: dmesg confirms IOMMU passthrough and disabled ACS redirect
dmesg | grep -iE 'Default domain type|disabled ACS redirect|DMAR: IOMMU' | head -n 40

# Check 4: Every switch port reports ReqRed- and CmpltRed-
lspci -vvv -d 1000:c010 | grep -E '^[0-9a-f]{2}:|ACSCtl:' | head -n 40

# Check 5: All GPUs recognized with healthy P2P topology
nvidia-smi -L
nvidia-smi topo -m
nvidia-smi topo -p2p r
```

---

## 6. Stage 4 — Uncordon Node & Validate Performance

```bash
# Kubernetes: uncordon node and bring workloads back up
kubectl get node <GPU_NODE_NAME>
kubectl uncordon <GPU_NODE_NAME>
kubectl apply -k deploy/kubernetes
kubectl -n vllm scale deployment deepseek-v41-flash-1214 --replicas=1
kubectl -n vllm get pods -w
```

### Gold-Standard Performance Verification

1. **Hardware Microbenchmark** (run before starting vLLM, or briefly stop vLLM):
   ```bash
   python3 benchmarks/bench_hw_collectives.py
   ```
   - **Pass criteria**: Pairwise bidirectional P2P jumps to **`~46–48 GB/s`**, and 4-GPU simultaneous Ring P2P jumps from `~5.2 GB/s/GPU` to **`~23–24 GB/s/GPU` (`~93–95 GB/s` aggregate)**.
2. **Revert Temporary Pre-ACS Workaround**:
   - Ensure `VLLM_DSV41_AMPERE_AR_RING_MIN_ROWS` is **unset** (reverting to default `48`) — after unlocking non-blocking 95.35 GB/s Ring P2P, the old `192` workaround is no longer needed!
3. **End-to-End Throughput Verification**:
   ```bash
   python3 benchmarks/verify_functional.py --base-url http://127.0.0.1:8000
   python3 benchmarks/warmup.py --base-url http://127.0.0.1:8000 --streams 8
   python3 benchmarks/bench_compare.py --base-url http://127.0.0.1:8000 --streams 8,4 --rounds 5 > post-acs-5r.jsonl
   python3 benchmarks/summarize.py benchmarks/results/B0-5r.jsonl post-acs-5r.jsonl
   ```

---

## 7. Rollback & Fallback (100% Reversible)

### Rollback to Factory Defaults

```bash
ls -lt /etc/default/grub.bak.*
cp -a /etc/default/grub.bak.<TIMESTAMP> /etc/default/grub
update-grub
reboot
```

### Rare Fallback (If Ring P2P Still Caps Near `~5 GB/s/GPU` Despite `identity` + `ReqRed-`)

On a small subset of motherboard/driver combinations where `iommu_present` still forces bounce paths:
1. Replace `iommu=pt` with `intel_iommu=off` (keeping `pci=disable_acs_redir=pci:1000:c010`), run `update-grub && reboot`; or
2. Disable **Intel VT-d** and **ACS Control** directly in BIOS.
