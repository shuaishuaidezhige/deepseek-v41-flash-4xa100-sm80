#!/usr/bin/env python3
"""Idempotent 5-line fix for DeepSeek-V4.1-Flash TP4 Host KV Offload prefill.

Attribution:
    Adapted from domrockt/dsv41-sm80-hostkv (01_prefill_local_gather.py).

Why this patch is needed:
    In vLLM SM80's `host_kv_offload.py`, `resolve_and_fetch_prefill(distributed=True)`
    performs a cross-rank `all_gather` when `num_unique >= 768`. Because per-rank
    top-k ties can diverge slightly (~4%) across TP ranks, cross-rank `all_gather`
    can misalign KV rows or hang on TP4.

    This patch disables cross-rank `all_gather` by default (re-enableable via
    `VLLM_DSV41_PREFILL_ALLGATHER_UNSAFE=1`), so each TP rank gathers its own
    exact unique rows directly from the shared Host KV pool in `/dev/shm`.
"""
import importlib.util
import os
import py_compile
import shutil
import sys


def find_target() -> str:
    if len(sys.argv) > 1:
        return sys.argv[1]
    spec = importlib.util.find_spec(
        "vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.host_kv_offload"
    )
    assert spec and spec.origin, "Cannot locate host_kv_offload.py in installed vLLM"
    return spec.origin


def main() -> None:
    target_path = find_target()
    with open(target_path, "r", encoding="utf-8") as fh:
        source = fh.read()

    marker = "_DSV41_PREFILL_ALLGATHER_UNSAFE"
    if marker in source:
        print(f"ALREADY PATCHED: {target_path}")
        return

    anchor_a = "PREFILL_ALLGATHER_MIN_ROWS = 768\n"
    anchor_b = (
        "        if (\n"
        "            distributed\n"
        "            and self.tp_size > 1\n"
        "            and self.tp_group is not None\n"
        "            and num_unique >= PREFILL_ALLGATHER_MIN_ROWS\n"
        "        ):\n"
    )
    assert source.count(anchor_a) == 1, f"anchor A count={source.count(anchor_a)} in {target_path}"
    assert source.count(anchor_b) == 1, f"anchor B count={source.count(anchor_b)} in {target_path}"
    assert "\nimport os\n" in source or "\nimport os," in source, "missing os import"

    orig_backup = target_path + ".orig"
    if not os.path.exists(orig_backup):
        shutil.copy2(target_path, orig_backup)

    patched = source.replace(
        anchor_a,
        anchor_a
        + "# TP4 fix (domrockt 01_prefill_local_gather): disable unsafe cross-rank prefill all_gather by default\n"
        + '_DSV41_PREFILL_ALLGATHER_UNSAFE = os.environ.get("VLLM_DSV41_PREFILL_ALLGATHER_UNSAFE", "0") == "1"\n',
        1,
    ).replace(
        anchor_b,
        anchor_b.replace(
            "            distributed\n",
            "            _DSV41_PREFILL_ALLGATHER_UNSAFE  # TP4 prefill local-gather fix\n"
            "            and distributed\n",
            1,
        ),
        1,
    )

    tmp_path = target_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        fh.write(patched)
    py_compile.compile(tmp_path, doraise=True)
    os.replace(tmp_path, target_path)
    py_compile.compile(target_path, doraise=True)
    print(f"PATCHED OK: {target_path} (backup: {orig_backup})")


if __name__ == "__main__":
    main()
