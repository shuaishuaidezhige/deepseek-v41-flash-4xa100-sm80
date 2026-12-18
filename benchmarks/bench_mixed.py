#!/usr/bin/env python3
"""Mixed-workload benchmark: 2x 32K cold prefill + (7 concurrent code decode streams + 1 concurrent 32K prefill)."""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import random
import statistics as st
import time
import urllib.request as urlreq


def send(base_url: str, api_key: str, model: str, prompt: str, max_tokens: int = 512, delay: float = 0.0) -> dict:
    if delay > 0:
        time.sleep(delay)
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urlreq.Request(f"{base_url.rstrip('/')}/v1/chat/completions", json.dumps(payload).encode("utf-8"), headers)
    t0 = time.perf_counter()
    first = None
    st_t = prev = t0
    n = 0
    usage = {}
    dts: list[float] = []
    with urlreq.urlopen(req, timeout=240) as resp:
        for line in resp:
            if not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
                continue
            ev = json.loads(line[5:])
            usage = ev.get("usage") or usage
            cn = usage.get("completion_tokens") or n
            now = time.perf_counter()
            if cn > n:
                if first is None:
                    first = cn
                    st_t = now
                else:
                    dt = (now - prev) * 1000.0
                    if dt > 2.0:
                        dts.append(dt)
                prev = now
                n = cn
    end = time.perf_counter()
    return {
        "ptok": usage.get("prompt_tokens", 0),
        "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
        "out": n,
        "ttft_s": st_t - t0,
        "speed": (n - first) / (end - st_t) if first and end > st_t else 0.0,
        "p50_dt": st.median(dts) if dts else 0.0,
        "p95_dt": sorted(dts)[int(len(dts) * 0.95)] if dts else 0.0,
        "max_dt": max(dts) if dts else 0.0,
        "start": t0,
        "end": end,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Mixed prefill + decode interference benchmark")
    parser.add_argument("--base-url", default=os.environ.get("BASE_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--model", default=os.environ.get("SERVED_MODEL_NAME", "deepseek-ai/DeepSeek-V4.1-Flash-1214"))
    parser.add_argument("--api-key", default=os.environ.get("VLLM_API_KEY", ""))
    args = parser.parse_args()

    salt = int(time.time()) % 100000
    print("=== 1. COLD 32K PREFILL (2 rounds, round 2 = JIT-free) ===", flush=True)
    for rnd in range(2):
        rng = random.Random(salt + rnd)
        p = f"pf32k-{salt}-{rnd} Read data:\n" + " ".join(str(rng.randrange(100, 999)) for _ in range(16384)) + "\nSummarize."
        res = send(args.base_url, args.api_key, args.model, p, max_tokens=64)
        print(
            f"  round {rnd}: ptok={res['ptok']} cached={res['cached']} "
            f"ttft={res['ttft_s']:.3f}s prefill_tps={res['ptok']/res['ttft_s']:.0f} dec_tps={res['speed']:.1f}",
            flush=True,
        )

    print("=== 2. MIXED WORKLOAD (7 code decode streams + 1 concurrent 32K prefill @ t=+0.6s) ===", flush=True)
    rng = random.Random(salt + 99)
    p_long = f"mixpf-{salt} Read data:\n" + " ".join(str(rng.randrange(100, 999)) for _ in range(16384)) + "\nSummarize."
    dec_prompts = [
        f"mixdec-{salt}-{i}: Write a complete self-contained Python module implementing an async worker pool with SQLite persistence, retries, metrics, and tests. Output only code."
        for i in range(7)
    ]
    with cf.ThreadPoolExecutor(8) as pool:
        f_decs = [pool.submit(send, args.base_url, args.api_key, args.model, p, 512, 0.0) for p in dec_prompts]
        f_pf = pool.submit(send, args.base_url, args.api_key, args.model, p_long, 64, 0.6)
        decs = [f.result() for f in f_decs]
        pf = f_pf.result()

    dec_sum = sum(x["speed"] for x in decs)
    dec_wall = sum(x["out"] for x in decs) / (max(x["end"] for x in decs) - min(x["start"] for x in decs))
    print(
        f"  7x decode during 32K prefill: decode_sum={dec_sum:.1f} tok/s | wall={dec_wall:.1f} tok/s | "
        f"step_p50={st.median(x['p50_dt'] for x in decs):.1f} ms | "
        f"step_p95={st.median(x['p95_dt'] for x in decs):.1f} ms | "
        f"max_stall={max(x['max_dt'] for x in decs):.1f} ms",
        flush=True,
    )
    print(
        f"  concurrent 32K prefill: ptok={pf['ptok']} cached={pf['cached']} "
        f"ttft={pf['ttft_s']:.3f}s prefill_tps={pf['ptok']/pf['ttft_s']:.0f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
