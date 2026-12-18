#!/usr/bin/env python3
"""Multi-concurrency speculative-decoding throughput benchmark (JSONL output).

Measures `decode_sum` (sum of per-stream post-TTFT decode rates), `wall` (total
output tokens / batch wall-clock duration), TTFT median/P95, DSpark draft
acceptance rate, mean accepted length, average verify width K, ITL, and preemptions.

Example:
    python3 benchmarks/bench_compare.py --streams 8,4 --rounds 5 > run.jsonl
    python3 benchmarks/bench_compare.py --streams 1,16,32 --rounds 2 --include-zh > highconc.jsonl
    python3 benchmarks/summarize.py run.jsonl
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import statistics as st
import sys
import time
import urllib.request as urlreq

from prompts import CHINESE_PROMPT, KINDS


def make_client(base_url: str, api_key: str):
    base = base_url.rstrip("/")

    def call(path: str, data: dict | None = None, timeout: int = 180):
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        body = None if data is None else json.dumps(data).encode("utf-8")
        return urlreq.urlopen(urlreq.Request(base + path, body, headers), timeout=timeout)

    return call


def read_metrics(call) -> dict[str, float]:
    wanted = {
        "spec_decode_num_accepted_tokens_total",
        "spec_decode_num_draft_tokens_total",
        "spec_decode_num_verified_tokens_total",
        "spec_decode_num_drafts_total",
        "num_requests_running",
        "num_requests_waiting",
        "num_preemptions_total",
        "inter_token_latency_seconds_sum",
        "inter_token_latency_seconds_count",
    }
    out: dict[str, float] = {}
    for line in call("/metrics", timeout=15).read().decode("utf-8").splitlines():
        if line.startswith("vllm:") and "{" in line and "_bucket{" not in line and "_created{" not in line:
            key = line[5:].split("{", 1)[0]
            if key in wanted:
                out[key] = out.get(key, 0.0) + float(line.split()[-1])
    return out


def send_one(call, model: str, prompt: str, max_tokens: int) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t0 = time.perf_counter()
    first = None
    st_t = end = t0
    tokens = 0
    usage = {}
    with call("/v1/chat/completions", payload) as resp:
        for line in resp:
            if not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
                continue
            ev = json.loads(line[5:])
            usage = ev.get("usage") or usage
            tokens = usage.get("completion_tokens") or tokens
            end = time.perf_counter()
            if tokens and first is None:
                first = tokens
                st_t = end
    return {
        "speed": (tokens - first) / (end - st_t) if first and end > st_t else 0.0,
        "tokens": tokens,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
        "ttft": st_t - t0,
        "reasoning": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0,
        "start": t0,
        "end": end,
    }


def run_batch(call, model: str, prompts: list[str], max_tokens: int) -> dict:
    before = read_metrics(call)
    if before.get("num_requests_running", 0) != 0 or before.get("num_requests_waiting", 0) != 0:
        raise RuntimeError(f"Server is busy: {before}")

    with cf.ThreadPoolExecutor(len(prompts)) as pool:
        samples = list(pool.map(lambda p: send_one(call, model, p, max_tokens), prompts))

    after = read_metrics(call)
    delta = lambda k: after.get(k, 0.0) - before.get(k, 0.0)
    drafts = delta("spec_decode_num_drafts_total")
    dtoks = delta("spec_decode_num_draft_tokens_total")
    atoks = delta("spec_decode_num_accepted_tokens_total")
    vtoks = delta("spec_decode_num_verified_tokens_total")
    itl_c = delta("inter_token_latency_seconds_count")
    itl_s = delta("inter_token_latency_seconds_sum")

    return {
        "n": len(prompts),
        "total": sum(x["speed"] for x in samples),
        "wall": sum(x["tokens"] for x in samples)
        / (max(x["end"] for x in samples) - min(x["start"] for x in samples)),
        "ttft_med_ms": round(st.median(x["ttft"] for x in samples) * 1000, 1),
        "accept": atoks / dtoks if dtoks else 0.0,
        "mean_acc_len": (1.0 + atoks / drafts) if drafts else 1.0,
        "avg_ver_k": (vtoks / drafts) if drafts else 0.0,
        "itl_ms": round(itl_s / itl_c * 1000, 2) if itl_c else 0.0,
        "drafts": dtoks,
        "preemptions": delta("num_preemptions_total"),
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-concurrency DeepSeek-V4.1-Flash benchmark")
    parser.add_argument("--base-url", default=os.environ.get("BASE_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--model", default=os.environ.get("SERVED_MODEL_NAME", ""))
    parser.add_argument("--api-key", default=os.environ.get("VLLM_API_KEY", ""))
    parser.add_argument("--streams", default="8,4", help="Comma-separated concurrency levels (e.g. 1,4,8,16,32)")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--include-zh", action="store_true", help="Also benchmark single-stream Chinese generation")
    parser.add_argument("--no-salt", action="store_true", help="Use deterministic prompt suffixes without timestamp salt")
    args = parser.parse_args()

    call = make_client(args.base_url, args.api_key)
    model = args.model or json.load(call("/v1/models", timeout=15))["data"][0]["id"]
    salt = 0 if args.no_salt else (int(time.time()) % 100000)

    for n in [int(x) for x in args.streams.split(",") if x.strip()]:
        for kind, qs in KINDS.items():
            for rnd in range(args.rounds):
                prompts = [
                    f"{q} (variant {i // len(qs) * 10 + rnd + 1 + salt})"
                    for i, q in enumerate((qs * ((n + len(qs) - 1) // len(qs)))[:n])
                ]
                res = run_batch(call, model, prompts, args.max_tokens)
                res["k"] = kind
                res["r"] = rnd
                print(json.dumps(res), flush=True)

    if args.include_zh:
        res = run_batch(call, model, [f"zh-{salt} {CHINESE_PROMPT}"], args.max_tokens)
        res["k"] = "zh_c1"
        res["r"] = 0
        print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
