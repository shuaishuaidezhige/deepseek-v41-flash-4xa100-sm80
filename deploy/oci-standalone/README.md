# Standalone OCI Rootfs Extraction Runtime (Rootless / Image-Locked Environments)
# 独立 OCI 根文件系统解包运行时（适用于无权更换镜像或无 Docker Daemon 的受限环境）

> **When to use this / 适用场景**
>
> If you already have root Docker or Kubernetes image permissions, use [`docker/Dockerfile`](../../docker/Dockerfile) or [`deploy/kubernetes/`](../kubernetes/) instead.
>
> Use `oci-standalone/` when you are inside a **locked-down GPU container or bare-metal host** where you cannot swap the base container image, cannot run `dockerd`, and need to extract the pinned `canoziia/vllm-sm80` Python 3.14 + CUDA 13.2 runtime directly into a user-space directory via `patchelf`.
>
> 如果你拥有正常的 Docker 或 Kubernetes 镜像部署权限，请优先使用 [`docker/Dockerfile`](../../docker/Dockerfile) 或 [`deploy/kubernetes/`](../kubernetes/)。本目录仅适用于**无法更换底层容器镜像、无 Docker Daemon 权限的受限 GPU 容器或裸机环境**，通过拉取 OCI 镜像层 + `patchelf` 重定位动态链接器，在用户空间独立拉起完整 vLLM SM80 运行时。

## Quick Start / 快速开始

```bash
# 1. Fetch pinned OCI image blobs (supports Docker Hub or any OCI v2 registry)
export OCI_REGISTRY="https://registry-1.docker.io"
export OCI_REPO="canoziia/vllm-sm80"
export OCI_DIGEST="ef827782c11520b69839cd3896b8c5cc56fcb7ee9cd7f00cca0c322674c69e14"
python3 deploy/oci-standalone/fetch_oci.py

# 2. Extract OCI layers safely with whiteout handling into /opt/ds1214-sm80/rootfs
python3 deploy/oci-standalone/extract_rootfs.py

# 3. Relocate Python 3.14 interpreter & RPATH with patchelf
bash deploy/oci-standalone/setup_runtime.sh

# 4. Run GPU / P2P / NCCL / Triton / vLLM preflight self-test
/opt/ds1214-sm80/bin/python deploy/oci-standalone/preflight_gpu.py

# 5. Stage weights into /mnt/ram (optional) and start vLLM with any profile
DS1214_PROFILE=512k-hostkv bash deploy/oci-standalone/serve_standalone.sh
```
