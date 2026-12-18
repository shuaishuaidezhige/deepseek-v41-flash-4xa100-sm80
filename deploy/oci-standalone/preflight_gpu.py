#!/usr/bin/env python3
"""Preflight self-test: verifies 4x GPU visibility, BF16 matmul, P2P, NCCL, Triton, and vLLM."""
import sys
import torch
import torch.cuda.nccl as nccl
import triton
import triton.language as tl
import vllm


@triton.jit
def _add_one(x_ptr, y_ptr):
    offs = tl.arange(0, 128)
    tl.store(y_ptr + offs, tl.load(x_ptr + offs) + 1)


def main() -> None:
    print("python:", sys.version.split()[0], sys.executable)
    print("torch :", torch.__version__, "cuda:", torch.version.cuda)
    print("gpus  :", torch.cuda.device_count(), "arches:", torch.cuda.get_arch_list())
    assert torch.cuda.device_count() == 4, f"Expected 4 GPUs, found {torch.cuda.device_count()}"

    for i in range(4):
        x = torch.ones((64, 64), dtype=torch.bfloat16, device=f"cuda:{i}")
        peers = [torch.cuda.can_device_access_peer(i, j) for j in range(4) if j != i]
        print(f"  GPU{i}: {torch.cuda.get_device_name(i)} | matmul={(x @ x)[0, 0].item():.1f} | P2P={peers}")

    tensors = [torch.tensor([float(i + 1)], device=f"cuda:{i}") for i in range(4)]
    nccl.all_reduce(tensors)
    print("nccl  :", [float(t.item()) for t in tensors])
    assert all(abs(t.item() - 10.0) < 1e-3 for t in tensors), "NCCL AllReduce mismatch"

    a = torch.ones(128, device="cuda:0")
    b = torch.empty_like(a)
    _add_one[(1,)](a, b)
    assert b.sum().item() == 256.0, "Triton kernel failed"
    print("triton:", triton.__version__, "OK")
    print("vllm  :", vllm.__version__, "OK")
    print("PREFLIGHT PASS")


if __name__ == "__main__":
    main()
