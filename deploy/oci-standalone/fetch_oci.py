#!/usr/bin/env python3
"""Generic OCI v2 image manifest & blob fetcher with SHA-256 verification.

Supports Docker Hub (`registry-1.docker.io`) as well as private OCI v2 registries
via standard `WWW-Authenticate: Bearer` challenge discovery.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request as urlreq

REGISTRY = os.environ.get("OCI_REGISTRY", "https://registry-1.docker.io").rstrip("/")
REPO = os.environ.get("OCI_REPO", "canoziia/vllm-sm80")
DIGEST = os.environ.get(
    "OCI_DIGEST",
    "ef827782c11520b69839cd3896b8c5cc56fcb7ee9cd7f00cca0c322674c69e14",
)
WORK_DIR = Path(os.environ.get("OCI_WORK_DIR", "/opt/ds1214-sm80"))
BLOB_CACHE = Path(os.environ.get("OCI_BLOB_CACHE", "/mnt/ram/ds1214-oci"))
WORKERS = int(os.environ.get("OCI_FETCH_WORKERS", "4"))

_lock = threading.Lock()
_token = ""
_token_until = 0.0


def log(*args: object) -> None:
    print(time.strftime("%T"), *args, flush=True)


def _fetch_bearer_token(www_auth: str) -> str:
    params = dict(re.findall(r'(\w+)="([^"]+)"', www_auth))
    realm = params.pop("realm")
    query = urllib.parse.urlencode(params)
    token_url = f"{realm}?{query}" if query else realm
    with urlreq.urlopen(token_url, timeout=15) as resp:
        payload = json.load(resp)
    return payload.get("token") or payload.get("access_token") or ""


def open_registry(path: str):
    global _token, _token_until
    url = f"{REGISTRY}/v2/{REPO}/{path}"
    accept = (
        "application/vnd.oci.image.manifest.v1+json,"
        "application/vnd.docker.distribution.manifest.v2+json,"
        "application/octet-stream"
    )
    for _ in range(2):
        headers = {"Accept": accept}
        with _lock:
            tok = _token if time.time() < _token_until else ""
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
        req = urlreq.Request(url, headers=headers)
        try:
            return urlreq.urlopen(req, timeout=75)
        except urllib.error.HTTPError as exc:
            if exc.code == 401 and "WWW-Authenticate" in exc.headers:
                with _lock:
                    _token = _fetch_bearer_token(exc.headers["WWW-Authenticate"])
                    _token_until = time.time() + 120
                continue
            raise
    raise RuntimeError(f"Registry authentication failed for {url}")


def main() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    BLOB_CACHE.mkdir(parents=True, exist_ok=True, mode=0o700)

    log("Fetching manifest", f"{REPO}@sha256:{DIGEST[:12]}...")
    raw = open_registry(f"manifests/sha256:{DIGEST}").read()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != DIGEST:
        raise ValueError(f"Manifest digest mismatch: {actual} != {DIGEST}")

    manifest_path = WORK_DIR / "manifest.json"
    manifest_path.write_bytes(raw)
    manifest = json.loads(raw)

    blobs = list({x["digest"]: x for x in [manifest["config"]] + manifest["layers"]}.values())

    def fetch_blob(item: dict) -> None:
        digest_hex = item["digest"].split(":", 1)[1]
        dst = BLOB_CACHE / digest_hex
        for attempt in range(5):
            try:
                if not dst.exists():
                    tmp = dst.with_suffix(".part")
                    with open_registry(f"blobs/sha256:{digest_hex}") as resp, tmp.open("wb") as out:
                        shutil.copyfileobj(resp, out, 4 * 1024 * 1024)
                    if tmp.stat().st_size != item["size"]:
                        raise ValueError(f"Size mismatch: {tmp.stat().st_size} != {item['size']}")
                    with tmp.open("rb") as fp:
                        if hashlib.file_digest(fp, "sha256").hexdigest() != digest_hex:
                            raise ValueError("SHA-256 mismatch")
                    tmp.replace(dst)
                else:
                    with dst.open("rb") as fp:
                        if hashlib.file_digest(fp, "sha256").hexdigest() != digest_hex:
                            dst.unlink()
                            raise ValueError("Cached blob corrupt")
                log("verified", digest_hex[:12], f"{item['size'] / (1<<20):.1f} MiB")
                return
            except Exception as exc:
                log("retry", digest_hex[:12], type(exc).__name__, str(exc))
                time.sleep(2**attempt)
        raise RuntimeError(f"Failed to fetch blob {digest_hex}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        list(pool.map(fetch_blob, blobs))
    log("verified-all", len(blobs), "blobs")


if __name__ == "__main__":
    main()
