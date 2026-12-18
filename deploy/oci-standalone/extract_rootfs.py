#!/usr/bin/env python3
"""Safely extract fetched OCI image layers (with OCI whiteout support) into rootfs."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import posixpath
import shutil
import tarfile
import time

WORK_DIR = Path(os.environ.get("OCI_WORK_DIR", "/opt/ds1214-sm80"))
BLOB_CACHE = Path(os.environ.get("OCI_BLOB_CACHE", "/mnt/ram/ds1214-oci"))
EXPECTED_DIGEST = os.environ.get(
    "OCI_DIGEST",
    "ef827782c11520b69839cd3896b8c5cc56fcb7ee9cd7f00cca0c322674c69e14",
)


def main() -> None:
    manifest_bytes = (WORK_DIR / "manifest.json").read_bytes()
    actual = hashlib.sha256(manifest_bytes).hexdigest()
    if actual != EXPECTED_DIGEST:
        raise ValueError(f"Manifest digest mismatch: {actual} != {EXPECTED_DIGEST}")

    layers = json.loads(manifest_bytes)["layers"]
    root = (WORK_DIR / "rootfs").resolve()
    root.mkdir(parents=True, exist_ok=True, mode=0o700)

    def ensure_inside(path: Path) -> Path:
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"Path traversal blocked: {path}")
        return path

    def discard(path: Path) -> None:
        ensure_inside(path.parent)
        if path.is_symlink() or path.is_file():
            path.unlink()
        elif path.is_dir():
            shutil.rmtree(path)

    for idx, layer in enumerate(layers, start=1):
        digest_hex = layer["digest"].split(":", 1)[1]
        blob_path = BLOB_CACHE / digest_hex
        with blob_path.open("rb") as fp:
            if hashlib.file_digest(fp, "sha256").hexdigest() != digest_hex:
                raise ValueError(f"Corrupt layer blob: {digest_hex}")
        print(time.strftime("%T"), f"layer {idx}/{len(layers)}", digest_hex[:12], flush=True)

        with tarfile.open(blob_path, mode="r|*", bufsize=1024 * 1024) as tar:
            for item in tar:
                norm = posixpath.normpath(item.name)
                if norm == ".":
                    continue
                if norm.startswith(("/", "../")) or norm == "..":
                    raise ValueError(f"Unsafe tar member: {norm}")
                target = root / norm
                ensure_inside(target.parent)

                if target.name.startswith(".wh."):
                    if target.name == ".wh..wh..opq":
                        if target.parent.is_dir():
                            for child in target.parent.iterdir():
                                discard(child)
                    else:
                        victim = target.name[4:]
                        assert victim not in (".", "..", "")
                        discard(target.parent / victim)
                    continue

                if item.isdev():
                    continue
                if item.issym():
                    link = item.linkname
                    if link.startswith("/"):
                        item.linkname = os.path.relpath(root / link.lstrip("/"), target.parent)
                    ensure_inside(target.parent / item.linkname)
                if item.islnk():
                    ensure_inside(root / item.linkname)
                if target.is_symlink() or (
                    target.exists()
                    and (item.issym() or item.islnk() or item.isdir() != target.is_dir())
                ):
                    discard(target)

                item.mode = (item.mode & 0o755) | 0o600 | (0o100 if item.isdir() else 0)
                item.uid = item.gid = None
                item.uname = item.gname = None
                tar.extract(item, path=root, filter="data")

    print("EXTRACTED", flush=True)


if __name__ == "__main__":
    main()
