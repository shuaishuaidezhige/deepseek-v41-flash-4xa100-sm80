# Contributing / 社区贡献指南

Thank you for your interest in contributing to **DeepSeek-V4.1-Flash 4× A100 SM80**!
感谢你对本项目的关注与贡献！欢迎提交新硬件实测数据、镜像升级适配、排错经验与文档改进。

---

## Ways to Contribute / 参与方式

1. **Submit Hardware Benchmarks / 提交其他硬件拓扑实测数据**
   - Running on **4× A100 SXM4 (NVLink)**, **8× A100 (2× TP4)**, **different PCIe switches** (Microchip Switchtec, PLX PEX87xx), or **newer `canoziia/vllm-sm80` digests**?
   - Open an issue using the **Hardware Benchmark Report** template with your `nvidia-smi topo -m`, `bench_hw_collectives.py`, and `benchmarks/summarize.py` output!
2. **Upstream Compatibility & Patches / 镜像与补丁适配**
   - Keep `patches/apply_01_prefill_local_gather.py` and `scripts/profiles.sh` up to date when new vLLM SM80 builds ship.
3. **Deployment & Docs / 部署编排与文档完善**
   - Helm charts, Ray/KServe integration, Grafana dashboards, or bilingual documentation fixes.

---

## Mandatory Pre-PR Checklist / 提交 PR 前必检清单

Before opening a Pull Request, **always run `make lint` locally** from the repository root:

```bash
make lint
```

This verifies:
- **Zero privacy leaks (`scripts/privacy_check.py`)**: No RFC1918 private IPs (`10.x`, `172.16-31.x`, `192.168.x`), no SSH keys, no API tokens, no personal home paths, and no internal cluster hostnames/PVC names.
- **Clean Python & Bash syntax**: `py_compile` and `bash -n` pass on all scripts.
- **Valid YAML**: All Kubernetes, Docker Compose, Prometheus, and GitHub Actions YAML files parse cleanly.
- **Bilingual parity**: If you update `README.md` or `docs/en/*.md`, please update the matching `README_CN.md` or `docs/zh/*.md` (or clearly note it in your PR description).
