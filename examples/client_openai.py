#!/usr/bin/env python3
"""Zero-dependency Python client examples for DeepSeek-V4.1-Flash-1214 (OpenAI-compatible API).

Demonstrates:
  1. Streaming chat completion with thinking disabled (`enable_thinking=False`)
  2. Reasoning / thinking mode enabled (`enable_thinking=True`)
  3. OpenAI-style Function / Tool Calling (`--tool-call-parser deepseek_v41`)

Usage:
    python3 examples/client_openai.py --base-url http://127.0.0.1:8000
    python3 examples/client_openai.py --base-url http://127.0.0.1:8000 --mode reasoning
    python3 examples/client_openai.py --base-url http://127.0.0.1:8000 --mode tools
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.request as urlreq


def post_json(base_url: str, api_key: str, payload: dict):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urlreq.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
    )
    return urlreq.urlopen(req, timeout=180)


def demo_stream(base_url: str, api_key: str, model: str, enable_thinking: bool) -> None:
    label = "REASONING ON" if enable_thinking else "FAST MODE (enable_thinking=False)"
    print(f"=== {label} ===")
    payload = {
        "model": model,
        "messages": [
            {"role": "user", "content": "Explain why PCIe ACS hurts 4-GPU TP4 AllReduce in 3 concise bullet points."}
        ],
        "temperature": 0,
        "max_tokens": 512,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    in_thinking = False
    with post_json(base_url, api_key, payload) as resp:
        for raw in resp:
            if not raw.startswith(b"data:") or raw.strip() == b"data: [DONE]":
                continue
            ev = json.loads(raw[5:])
            for choice in ev.get("choices", []):
                delta = choice.get("delta") or {}
                r_txt = delta.get("reasoning_content") or delta.get("reasoning") or ""
                c_txt = delta.get("content") or ""
                if r_txt:
                    if not in_thinking:
                        print("\n<thinking>\n", end="", flush=True)
                        in_thinking = True
                    print(r_txt, end="", flush=True)
                if c_txt:
                    if in_thinking:
                        print("\n</thinking>\n\n", end="", flush=True)
                        in_thinking = False
                    print(c_txt, end="", flush=True)
            if ev.get("usage"):
                print("\n\nUsage:", json.dumps(ev["usage"], ensure_ascii=False))


def demo_tools(base_url: str, api_key: str, model: str) -> None:
    print("=== TOOL CALLING (deepseek_v41 parser) ===")
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Check GPU temperature on host gpu-node-01 and report in Celsius."}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_gpu_telemetry",
                    "description": "Fetch live GPU telemetry for a node",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "node": {"type": "string", "description": "Hostname or node identifier"},
                            "metric": {"type": "string", "enum": ["temperature", "memory", "utilization"]},
                        },
                        "required": ["node", "metric"],
                    },
                },
            }
        ],
        "tool_choice": "auto",
        "temperature": 0,
        "max_tokens": 256,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    with post_json(base_url, api_key, payload) as resp:
        res = json.load(resp)
    print(json.dumps(res["choices"][0]["message"], indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="DeepSeek-V4.1-Flash client examples")
    parser.add_argument("--base-url", default=os.environ.get("BASE_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--model", default=os.environ.get("SERVED_MODEL_NAME", "deepseek-ai/DeepSeek-V4.1-Flash-1214"))
    parser.add_argument("--api-key", default=os.environ.get("VLLM_API_KEY", ""))
    parser.add_argument("--mode", choices=("fast", "reasoning", "tools", "all"), default="all")
    args = parser.parse_args()

    if args.mode in ("fast", "all"):
        demo_stream(args.base_url, args.api_key, args.model, enable_thinking=False)
    if args.mode in ("reasoning", "all"):
        demo_stream(args.base_url, args.api_key, args.model, enable_thinking=True)
    if args.mode in ("tools", "all"):
        demo_tools(args.base_url, args.api_key, args.model)


if __name__ == "__main__":
    main()
