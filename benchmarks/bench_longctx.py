#!/usr/bin/env python3
"""Long-context benchmark (128K / 256K / 512K / 970K): cold prefill, warm prefix cache, decode speed, and Needle-in-a-Haystack."""
from __future__ import annotations

import argparse
import json
import os
import random
import time
import urllib.request as urlreq

LENGTH_TO_WORDS = {
    "128k": ("128K", 65_000),
    "256k": ("256K", 130_000),
    "512k": ("512K", 260_000),
    "970k": ("970K", 485_000),
}


def ask_long(base_url: str, api_key: str, model: str, prompt: str, max_tokens: int = 80) -> dict:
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
    st_t = end = t0
    n = 0
    usage = {}
    text_chunks: list[str] = []
    with urlreq.urlopen(req, timeout=600) as resp:
        for line in resp:
            if not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
                continue
            ev = json.loads(line[5:])
            usage = ev.get("usage") or usage
            for ch in ev.get("choices", []):
                c = (ch.get("delta") or {}).get("content") or ""
                if c:
                    text_chunks.append(c)
            cn = usage.get("completion_tokens") or n
            now = time.perf_counter()
            if cn > n:
                if first is None:
                    first = cn
                    st_t = now
                end = now
                n = cn

    ptok = usage.get("prompt_tokens", 0)
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    reason = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    ttft = st_t - t0
    dec = (n - first) / (end - st_t) if first and end > st_t else 0.0
    return {
        "ptok": ptok,
        "cached": cached,
        "out": n,
        "reason": reason,
        "ttft": ttft,
        "prefill_tps": ptok / ttft if ttft else 0.0,
        "dec_tps": dec,
        "text": "".join(text_chunks)[:120],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Long-context cold/warm + Needle-in-a-Haystack benchmark")
    parser.add_argument("--base-url", default=os.environ.get("BASE_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--model", default=os.environ.get("SERVED_MODEL_NAME", "deepseek-ai/DeepSeek-V4.1-Flash-1214"))
    parser.add_argument("--api-key", default=os.environ.get("VLLM_API_KEY", ""))
    parser.add_argument("--lengths", default="128k,256k,512k", help="Comma-separated subset of: 128k,256k,512k,970k")
    args = parser.parse_args()

    salt = int(time.time()) % 100000
    for key in [x.strip().lower() for x in args.lengths.split(",") if x.strip()]:
        if key not in LENGTH_TO_WORDS:
            raise ValueError(f"Unsupported length '{key}'. Choose from {list(LENGTH_TO_WORDS)}")
        label, n_words = LENGTH_TO_WORDS[key]
        rng = random.Random(salt + n_words)
        needle = f"SECRET-CODE-{salt}-{label}"
        words = [str(rng.randrange(100, 999)) for _ in range(n_words)]
        mid = n_words // 2
        body = (
            " ".join(words[:mid])
            + f"\n[IMPORTANT RECORD: The verification passcode is {needle}.]\n"
            + " ".join(words[mid:])
        )
        p1 = f"longctx-{salt}-{label}\nRead the data carefully:\n{body}\nWhat is the exact verification passcode mentioned in the IMPORTANT RECORD? Reply concisely and list 3 brief tips for storing passcodes."
        r1 = ask_long(args.base_url, args.api_key, args.model, p1)
        print(
            f"[{label} COLD] ptok={r1['ptok']} cached={r1['cached']} ttft={r1['ttft']:.2f}s "
            f"prefill={r1['prefill_tps']:.0f} tok/s dec={r1['dec_tps']:.1f} tok/s "
            f"out_tok={r1['out']} reason={r1['reason']} needle_pass={needle in r1['text']} out={r1['text']!r}",
            flush=True,
        )
        p2 = f"longctx-{salt}-{label}\nRead the data carefully:\n{body}\nRepeat the verification passcode from the IMPORTANT RECORD one more time and list 3 brief tips for storing passcodes."
        r2 = ask_long(args.base_url, args.api_key, args.model, p2)
        print(
            f"[{label} WARM] ptok={r2['ptok']} cached={r2['cached']} ttft={r2['ttft']:.2f}s "
            f"dec={r2['dec_tps']:.1f} tok/s out_tok={r2['out']} reason={r2['reason']} "
            f"needle_pass={needle in r2['text']} out={r2['text']!r}",
            flush=True,
        )


if __name__ == "__main__":
    main()
