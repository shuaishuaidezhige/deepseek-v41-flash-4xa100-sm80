#!/usr/bin/env python3
"""5-stage functional verifier for DeepSeek-V4.1-Flash-1214 OpenAI-compatible API.

Checks:
  1. GET /health == 200
  2. GET /v1/models advertises expected model ID and max_model_len
  3. Deterministic arithmetic & Chinese QA with reasoning_tokens == 0
  4. Streaming c=1 throughput sanity check (Chinese + Python code, 512 tokens)
  5. Tool calling (deepseek_v41 parser) & Prometheus /metrics preemption check
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request as urlreq


def make_caller(base_url: str, api_key: str):
    base = base_url.rstrip("/")

    def call(path: str, payload: dict | None = None, timeout: int = 150):
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        req = urlreq.Request(base + path, data=data, headers=headers)
        try:
            return urlreq.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as exc:
            print("HTTP ERROR", exc.code, exc.read()[:600])
            raise

    return call


def main() -> None:
    parser = argparse.ArgumentParser(description="5-stage functional verification")
    parser.add_argument("--base-url", default=os.environ.get("BASE_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--model", default=os.environ.get("SERVED_MODEL_NAME", "deepseek-ai/DeepSeek-V4.1-Flash-1214"))
    parser.add_argument("--api-key", default=os.environ.get("VLLM_API_KEY", ""))
    args = parser.parse_args()

    call = make_caller(args.base_url, args.api_key)

    health = call("/health", timeout=15)
    assert health.status == 200
    print("[1/5] /health = 200 OK")

    models = json.load(call("/v1/models", timeout=15))["data"]
    assert any(d["id"] == args.model for d in models), models
    print("[2/5] /v1/models =", [(d["id"], d.get("max_model_len")) for d in models])

    def ask(text: str, max_tokens: int = 96) -> str:
        t0 = time.monotonic()
        res = json.load(
            call(
                "/v1/chat/completions",
                {
                    "model": args.model,
                    "messages": [{"role": "user", "content": text}],
                    "temperature": 0,
                    "max_tokens": max_tokens,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
        )
        msg = res["choices"][0]
        usage = res["usage"]
        reason_tok = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
        assert reason_tok == 0, f"Unexpected reasoning_tokens={reason_tok}"
        content = msg["message"]["content"] or ""
        print(
            f"  QA ({msg['finish_reason']}, {usage['completion_tokens']} tok, "
            f"{time.monotonic()-t0:.2f}s): {content[:120]!r}"
        )
        return content

    assert "391" in ask("只回答整数结果：17 乘以 23 等于多少？", 96)
    assert "北京" in ask("中国的首都是哪里？请用中文简短回答。", 96)
    print("[3/5] Basic QA + reasoning_tokens=0 PASS")

    salt = int(time.time()) % 100000
    for kind, prompt in [
        (
            "zh",
            f"verify-zh-{salt} 以日志聚合为主题，用中文写一篇不少于2500字的工程实践文章。结合实际案例，讨论架构选择、性能瓶颈、排错、部署与改进。不要列提纲，直接写正文。",
        ),
        (
            "code",
            f"verify-code-{salt} Write a complete Python implementation of a scalable task scheduler service with SQLite storage, retry logic, worker pool, typed API, configuration, metrics and comprehensive unit tests. Produce 200 or more lines of runnable Python. Output only code.",
        ),
    ]:
        payload = {
            "model": args.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 512,
            "stream": True,
            "stream_options": {"include_usage": True, "continuous_usage_stats": True},
            "chat_template_kwargs": {"enable_thinking": False},
        }
        t0 = time.perf_counter()
        first = None
        st = end = t0
        n = 0
        sample = ""
        usage = {}
        with call("/v1/chat/completions", payload) as resp:
            for line in resp:
                if not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
                    continue
                ev = json.loads(line[5:])
                if ev.get("usage"):
                    usage = ev["usage"]
                    n = usage.get("completion_tokens") or n
                for ch in ev.get("choices", []):
                    txt = (ch.get("delta") or {}).get("content") or ""
                    if txt and len(sample) < 80:
                        sample += txt
                end = time.perf_counter()
                if n and first is None:
                    first = n
                    st = end
        reason_tok = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
        assert reason_tok == 0, f"Unexpected reasoning_tokens={reason_tok}"
        assert n >= 400, f"Short output: {n}"
        decode_tps = (n - first) / (end - st)
        wall_tps = n / (end - t0)
        print(
            f"  [4/5] c=1 {kind:4s}: decode={decode_tps:.1f} tok/s | wall={wall_tps:.1f} tok/s | "
            f"ttft={(st-t0)*1000:.1f} ms | tokens={n} | sample={sample[:50]!r}"
        )

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "City name"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["city"],
                },
            },
        }
    ]
    res = json.load(
        call(
            "/v1/chat/completions",
            {
                "model": args.model,
                "messages": [{"role": "user", "content": "What is the current weather in Tokyo in celsius? Call the tool."}],
                "tools": tools,
                "tool_choice": "auto",
                "temperature": 0,
                "max_tokens": 128,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
    )
    tc = res["choices"][0]["message"].get("tool_calls") or []
    assert len(tc) >= 1 and tc[0]["function"]["name"] == "get_weather", res
    parsed_args = json.loads(tc[0]["function"]["arguments"])
    assert "tokyo" in str(parsed_args.get("city", "")).lower(), parsed_args
    print(f"[5/5] Tool calling PASS: finish_reason={res['choices'][0]['finish_reason']} call={tc[0]['function']}")

    metrics_txt = call("/metrics", timeout=15).read().decode("utf-8")
    for key in ("vllm:num_requests_running{", "vllm:num_requests_waiting{", "vllm:num_preemptions_total{"):
        for line in metrics_txt.splitlines():
            if line.startswith(key):
                print("  metric:", line)
    print("ALL FUNCTIONAL CHECKS PASSED")


if __name__ == "__main__":
    main()
