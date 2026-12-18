#!/usr/bin/env python3
"""Unified summarizer for benchmark JSONL files (supports both multi-round and extended single-round files)."""
from __future__ import annotations

from collections import defaultdict
import json
import statistics
import sys


def load_file(path: str):
    rows = defaultdict(list)
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line.startswith("{"):
                continue
            d = json.loads(line)
            rows[(d["n"], d["k"])].append(d)
    return rows


def main() -> None:
    files = sys.argv[1:]
    if not files:
        print("Usage: summarize.py <result1.jsonl> [result2.jsonl ...]", file=sys.stderr)
        sys.exit(1)

    data = {p: load_file(p) for p in files}
    keys = sorted({k for r in data.values() for k in r.keys()})
    for path in files:
        print(f"=== {path} ===")
        rows = data[path]
        for n, k in keys:
            items = rows.get((n, k), [])
            if not items:
                continue
            totals = [x["total"] for x in items]
            walls = [x["wall"] for x in items]
            accs = [x.get("accept", 0.0) for x in items]
            pres = sum(x.get("preemptions", 0) for x in items)
            ttfts = [s["ttft"] * 1000.0 for x in items for s in x.get("samples", [])]
            reasons = [s.get("reasoning") or 0 for x in items for s in x.get("samples", [])]
            p95_ttft = sorted(ttfts)[int(0.95 * (len(ttfts) - 1))] if ttfts else 0.0
            med_ttft = statistics.median(ttfts) if ttfts else 0.0
            extra = ""
            if "itl_ms" in items[0]:
                itl = statistics.median(x["itl_ms"] for x in items)
                acc_len = statistics.mean(x.get("mean_acc_len", 0.0) for x in items)
                extra = f" | itl={itl:5.2f}ms | acc_len={acc_len:.2f}"
            print(
                f"  n={n:2d} {k:10s} (R={len(items)}): "
                f"decode_sum med={statistics.median(totals):6.1f} [{min(totals):6.1f}..{max(totals):6.1f}] | "
                f"wall med={statistics.median(walls):6.1f} | "
                f"ttft med={med_ttft:5.0f}ms p95={p95_ttft:5.0f}ms | "
                f"acc={statistics.mean(accs)*100:4.1f}% | pre={int(pres)} | reason_max={max(reasons) if reasons else 0}"
                f"{extra}"
            )


if __name__ == "__main__":
    main()
