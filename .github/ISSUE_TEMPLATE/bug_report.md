---
name: Bug Report / 问题反馈
about: Report a deployment, container, patch, or benchmark bug
title: "[Bug] "
labels: bug
---

## Environment / 运行环境
- **GPU & Topology** (attach sanitized `nvidia-smi topo -m`):
- **PCIe Switch & ACS/IOMMU status** (`cat /proc/cmdline` & `awk '{c[$0]++} END {for(k in c) print k,c[k]}' /sys/kernel/iommu_groups/*/type`):
- **Host RAM & Storage** (`STAGE_TO_RAM=1` or `0`):
- **Deployment Method**: (Docker Compose / K8s Custom Image / K8s Stock Image / OCI Standalone)
- **Image Digest**:
- **Profile (`DS1214_PROFILE`)**:

## What Happened / 复现步骤与现象
Describe the issue clearly. **Please scrub any private IPs, hostnames, API keys, or internal PVC names before posting.**

```text
Paste relevant sanitized logs here
```
