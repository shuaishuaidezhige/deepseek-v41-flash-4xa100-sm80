#!/usr/bin/env python3
"""Warm up CUDA graphs and Triton/CuTe JIT kernels before running measured benchmarks."""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import time
import urllib.request as urlreq


def main() -> None:
    parser = argparse.ArgumentParser(description="Warm up vLLM server")
    parser.add_argument("--base-url", default=os.environ.get("BASE_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--model", default=os.environ.get("SERVED_MODEL_NAME", "deepseek-ai/DeepSeek-V4.1-Flash-1214"))
    parser.add_argument("--api-key", default=os.environ.get("VLLM_API_KEY", ""))
    parser.add_argument("--streams", type=int, default=8)
    args = parser.parse_args()

    tag = int(time.time())
    base = args.base_url.rstrip("/")
    headers = {"Content-Type": "application/json"}
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"

    def go(i: int) -> None:
        payload = {
            "model": args.model,
            "messages": [{"role": "user", "content": f"warmup-{tag}-{i}: count from 1 to 15"}],
            "max_tokens": 32,
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urlreq.Request(f"{base}/v1/chat/completions", json.dumps(payload).encode("utf-8"), headers)
        urlreq.urlopen(req, timeout=120).read()

    with cf.ThreadPoolExecutor(args.streams) as pool:
        list(pool.map(go, range(args.streams)))
    print(f"WARMUP n={args.streams} OK", flush=True)


if __name__ == "__main__":
    main()
