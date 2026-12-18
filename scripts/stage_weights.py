#!/usr/bin/env python3
"""Universal, parallel, atomic model weight stager for DeepSeek-V4.1-Flash-1214.

Supports three verification modes automatically:
  1. Manifest SHA-256 verification (when MODEL_MANIFEST_PATH is provided or auto-detected).
  2. Standard HuggingFace index verification (validates all safetensors listed in
     `model.safetensors.index.json`, size checks, atomic `.part` swap, POSIX_FADV_DONTNEED).
  3. Direct-disk bypass (controlled by `STAGE_TO_RAM=0` in entrypoint.sh).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

ALLOWED_SUFFIXES = (".safetensors", ".json", ".model", ".jinja", ".txt")
CHUNK_SIZE = 8 << 20  # 8 MiB


def load_manifest(src: Path, explicit_manifest: str | None) -> dict[str, dict] | None:
    candidates: list[Path] = []
    if explicit_manifest:
        candidates.append(Path(explicit_manifest))
    candidates.append(src.parent / ".download-deepseek-v41-flash-1214" / "manifest.json")
    candidates.append(src / "manifest.json")

    for path in candidates:
        if path.is_file():
            raw = json.loads(path.read_bytes())
            files = raw.get("Data", {}).get("Files") if isinstance(raw, dict) else None
            if isinstance(files, list):
                print(f"[stage] Using manifest SHA-256 verification: {path}", flush=True)
                return {item["Path"]: item for item in files if item.get("Type") != "tree"}
    return None


def collect_files(src: Path) -> list[Path]:
    files = sorted(
        (
            f
            for f in src.iterdir()
            if f.is_file() and (f.suffix in ALLOWED_SUFFIXES or f.name == "tokenizer.model")
        ),
        key=lambda f: -f.stat().st_size,
    )
    index_path = src / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_bytes()).get("weight_map", {})
        expected_shards = set(weight_map.values())
        actual_shards = {f.name for f in files if f.suffix == ".safetensors"}
        missing = sorted(expected_shards - actual_shards)
        if missing:
            raise FileNotFoundError(
                f"Missing {len(missing)} safetensors shards in {src}: {missing[:5]}"
            )
        print(f"[stage] Verified index: {len(expected_shards)} safetensors shards present.", flush=True)
    else:
        shard_count = sum(1 for f in files if f.suffix == ".safetensors")
        if shard_count == 0:
            raise FileNotFoundError(f"No .safetensors files found in {src}")
        print(f"[stage] Found {shard_count} safetensors shards (no index.json).", flush=True)
    return files


def copy_one(src_file: Path, dst_dir: Path, manifest_item: dict | None) -> None:
    target = dst_dir / src_file.name
    expected_size = manifest_item["Size"] if manifest_item else src_file.stat().st_size
    expected_sha = manifest_item["Sha256"].lower() if manifest_item and manifest_item.get("Sha256") else None

    if target.exists() and target.stat().st_size == expected_size:
        return

    temp = dst_dir / (src_file.name + ".part")
    hasher = hashlib.sha256() if expected_sha else None

    with src_file.open("rb") as src_fp, temp.open("wb") as dst_fp:
        while True:
            chunk = src_fp.read(CHUNK_SIZE)
            if not chunk:
                break
            if hasher is not None:
                hasher.update(chunk)
            dst_fp.write(chunk)

        written = dst_fp.tell()
        if written != expected_size:
            temp.unlink(missing_ok=True)
            raise IOError(f"Size mismatch for {src_file.name}: {written} != {expected_size}")
        if hasher is not None and hasher.hexdigest() != expected_sha:
            temp.unlink(missing_ok=True)
            raise ValueError(f"SHA-256 mismatch for {src_file.name}")

        if hasattr(os, "posix_fadvise"):
            try:
                os.posix_fadvise(src_fp.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass

    temp.replace(target)
    tag = "verified-sha256" if expected_sha else "staged"
    print(f"[stage] {time.strftime('%T')} {src_file.name} ({expected_size / (1<<30):.2f} GiB) {tag}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel atomic weight stager into tmpfs/RAM")
    parser.add_argument("--src", default=os.environ.get("MODEL_SRC_DIR", "/root/.cache/huggingface/DeepSeek-V4.1-Flash-1214"))
    parser.add_argument("--dst", default=os.environ.get("MODEL_RAM_DIR", "/mnt/ram/DeepSeek-V4.1-Flash-1214"))
    parser.add_argument("--manifest", default=os.environ.get("MODEL_MANIFEST_PATH", ""))
    parser.add_argument("--workers", type=int, default=int(os.environ.get("STAGE_WORKERS", "6")))
    args = parser.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    if not src.is_dir():
        print(f"[stage] ERROR: Source model directory does not exist: {src}", file=sys.stderr)
        sys.exit(1)

    dst.mkdir(parents=True, exist_ok=True, mode=0o700)
    manifest = load_manifest(src, args.manifest or None)
    files = collect_files(src)

    needed = sum(f.stat().st_size for f in files if not (dst / f.name).exists())
    free = shutil.disk_usage(dst).free
    if needed > free:
        raise RuntimeError(
            f"Insufficient space in {dst}: need {needed / (1<<30):.1f} GiB, free {free / (1<<30):.1f} GiB"
        )

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        list(pool.map(lambda f: copy_one(f, dst, manifest.get(f.name) if manifest else None), files))

    print(f"[stage] WEIGHTS READY in {dst} ({time.monotonic() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
