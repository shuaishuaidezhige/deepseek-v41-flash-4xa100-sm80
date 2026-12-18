# Reproducible Benchmarks & Full Result Tables

[**English**](benchmarks.md) | [**简体中文**](../zh/benchmarks.md) | [← Back to README](../../README.md)

---

## 1. Benchmark Methodology & Metric Definitions

All benchmarks use `temperature=0`, `chat_template_kwargs={"enable_thinking": false}` (verified `reasoning_tokens == 0`), streaming SSE with `continuous_usage_stats=True`, and natural EOS (`max_tokens=512` for concurrency tests, `64–80` for long-context Needle-in-a-Haystack tests).

- **`decode_sum` (tok/s)**: Sum across all concurrent streams of each stream's post-TTFT decode speed `(tokens - first_tokens) / (end - first_token_time)`. Matches community `text_kinds.py` comparability.
- **`wall` (tok/s)**: `sum(all_output_tokens) / (max(end) - min(start))`. Includes TTFT and straggler tail latency — the most honest **business throughput metric**.
- **`acc` / `acc_len` / `ver_k`**: Read directly from vLLM Prometheus `/metrics` (`spec_decode_num_accepted_tokens_total`, `spec_decode_num_draft_tokens_total`, `spec_decode_num_verified_tokens_total`, `spec_decode_num_drafts_total`).
- **Preemptions**: Always verified `0` across every reported run.

---

## 2. How to Reproduce

```bash
# 1. Functional correctness (5-stage: /health, /v1/models, QA, c=1 stream, tool calling)
python3 benchmarks/verify_functional.py --base-url http://127.0.0.1:8000

# 2. Warm up CUDA graphs & Triton/CuTe kernels (excluded from measured runs)
python3 benchmarks/warmup.py --base-url http://127.0.0.1:8000 --streams 8

# 3. 5-round c=8 & c=4 benchmark (JSONL)
python3 benchmarks/bench_compare.py --base-url http://127.0.0.1:8000 --streams 8,4 --rounds 5 > my-5r.jsonl

# 4. Extended concurrency sweep (c=1, 16, 20, 32 + Chinese c=1)
python3 benchmarks/bench_compare.py --base-url http://127.0.0.1:8000 --streams 1,16,20,32 --rounds 2 --include-zh > my-highconc.jsonl

# 5. Long-context cold/warm + Needle-in-a-Haystack (128K / 256K / 512K / 970K)
python3 benchmarks/bench_longctx.py --base-url http://127.0.0.1:8000 --lengths 128k,256k,512k

# 6. Mixed workload interference (7 decode streams + concurrent 32K cold prefill)
python3 benchmarks/bench_mixed.py --base-url http://127.0.0.1:8000

# 7. Hardware P2P & 4-GPU AllReduce microbenchmark (stop vLLM first!)
python3 benchmarks/bench_hw_collectives.py
python3 benchmarks/bench_post_collapse.py

# 8. Summarize & compare any JSONL files offline
python3 benchmarks/summarize.py \
  benchmarks/results/B0-5r.jsonl \
  benchmarks/results/FINAL-5r.jsonl \
  benchmarks/results/POST_ACS_FINAL-5r.jsonl
```

---

## 3. Full Verified Reference Results (Archived in `benchmarks/results/`)

### 3.1 Multi-Round Concurrency Comparison (`c=4` & `c=8`, 5-Round Medians)

| Config (`results/*.jsonl`) | `c` | Task | `decode_sum` Median (tok/s) | `wall` Median (tok/s) | TTFT Median / P95 | DSpark Accept Rate | Preemptions |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `B0-5r` (Pre-ACS Baseline) | 4 | code | `776.9` | `692.8` | `211 / 312 ms` | `71.7%` | 0 |
| `B0-5r` (Pre-ACS Baseline) | 4 | structured | `794.6` | `654.3` | `212 / 217 ms` | `70.5%` | 0 |
| `B0-5r` (Pre-ACS Baseline) | 4 | prose | `475.6` | `446.2` | `210 / 218 ms` | `36.5%` | 0 |
| `B0-5r` (Pre-ACS Baseline) | 8 | code | `937.3` | `848.3` | `268 / 275 ms` | `68.8%` | 0 |
| `B0-5r` (Pre-ACS Baseline) | 8 | structured | `995.7` | `816.5` | `308 / 316 ms` | `70.5%` | 0 |
| `B0-5r` (Pre-ACS Baseline) | 8 | prose | `637.3` | `597.4` | `262 / 268 ms` | `38.7%` | 0 |
| `POST_ACS_FINAL-5r` (`256k-gpu`) | 4 | code | **`978.6`** | **`865.9`** | `210 / 221 ms` | `69.1%` | 0 |
| `POST_ACS_FINAL-5r` (`256k-gpu`) | 4 | structured | **`1,036.5`** | **`826.6`** | `204 / 208 ms` | `71.4%` | 0 |
| `POST_ACS_FINAL-5r` (`256k-gpu`) | 4 | prose | **`559.1`** | **`530.3`** | `207 / 213 ms` | `35.8%` | 0 |
| `POST_ACS_FINAL-5r` (`256k-gpu`) | 8 | code | **`1,382.3`** | **`1,210.7`** | `261 / 271 ms` | `69.7%` | 0 |
| `POST_ACS_FINAL-5r` (`256k-gpu`) | 8 | structured | **`1,491.4`** | **`1,173.4`** | `278 / 345 ms` | `70.8%` | 0 |
| `POST_ACS_FINAL-5r` (`256k-gpu`) | 8 | prose | **`836.4`** | **`770.1`** | `249 / 258 ms` | `37.0%` | 0 |

### 3.2 High-Concurrency Scaling (`c=1` → `c=32`, Post-ACS)

| Profile | `c` | Task | `decode_sum` (tok/s) | `wall` (tok/s) | TTFT Median | Mean Acc Len | Avg Verify `K` | ITL (ms) | Preemptions |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `256k-gpu` | 1 | code | `523.7` | `477.0` | `97.7 ms` | `5.03` | `5.00` | `9.56` | 0 |
| `256k-gpu` | 1 | structured | `529.7` | `481.6` | `98.4 ms` | `5.09` | `5.00` | `9.54` | 0 |
| `256k-gpu` | 1 | prose / zh | `255.5` / `264.5` | `243.9` / `252.3` | `99.2` / `97.1 ms` | `2.17` / `2.25` | `2.92` / `3.07` | `8.47` / `8.51` | 0 |
| `256k-gpu` | 16 | code / struct / prose | `2,092` / `2,149` / `1,214` | `1,808` / `1,746` / `1,131` | `301–342 ms` | `4.60` / `4.51` / `1.59` | `4.92` / `4.92` / `1.03` | `35.2` / `33.8` / `21.0` | 0 |
| `256k-gpu` | 20 | code / struct / prose | `2,265` / `2,327` / `1,352` | `1,988` / `1,891` / `1,269` | `277–352 ms` | `4.66` / `4.54` / `1.59` | `4.92` / `4.92` / `1.01` | `41.0` / `39.4` / `23.5` | 0 |
| `256k-gpu` | 32 | code / struct / prose | `2,623` / `2,770` / `1,710` | `2,317` / `2,283` / `1,586` | `301–612 ms` | `4.58` / `4.57` / `1.58` | `4.95` / `4.97` / `1.01` | `55.8` / `53.0` / `29.5` | 0 |
| `512k-hostkv` | 32 | code / struct / prose | **`2,725.5`** / `2,756.3` / `1,687.9` | **`2,407.7`** / `2,223.0` / `1,564.4` | `363–482 ms` | `4.57` / `4.56` / `1.58` | `4.92` / `4.97` / `1.01` | `53.5` / `53.2` / `30.0` | 0 |
| `1m-gpu` | 32 | code / struct / prose | `2,634.1` / **`2,847.3`** / `1,701.5` | `2,290.0` / **`2,356.2`** / `1,572.3` | `328–712 ms` | `4.56` / `4.52` / `1.58` | `4.93` / `4.92` / `1.01` | `55.3` / `51.1` / `29.7` | 0 |
| `1m-hostkv` | 32 | code / struct / prose | `2,630.6` / `2,780.4` / `1,694.4` | `2,294.5` / `2,275.9` / `1,605.8` | `358–558 ms` | `4.64` / `4.46` / `1.57` | `4.97` / `4.92` / `1.01` | `56.2` / `51.7` / `29.7` | 0 |

### 3.3 Hardware Collectives Microbenchmark (`post-acs-hw-collectives.txt`)

- **GPU HBM2e Copy (256 MiB D2D)**: `1,653.6–1,655.5 GB/s` across all 4 A100s.
- **Host ↔ GPU Pinned H2D / D2H (64 MiB)**: `25.3 GB/s` H2D, `26.3 GB/s` D2H, `14.0 µs` 4 KiB sync latency.
- **Pairwise GPU P2P (16 MB)**: `24.54–24.63 GB/s` uni / **`47.86–47.97 GB/s` bidir sum** across all 6 pairs.
- **4-GPU Simultaneous Ring P2P (16 MB)**: **`23.84 GB/s/GPU` | `95.35 GB/s` aggregate** (`0->1->2->3->0`).
- **4-GPU AllReduce (`H=5120 BF16`, CUDA Graph replay, µs/AR)**:

| Backend | `M=1` | `M=6` | `M=24` | `M=48` | `M=96` | `M=192` | `86× AR/step @ M=48` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cute_twoshot` | `5.2 µs` | `8.0 µs` | `19.6 µs` | **`38.0 µs`** | `73.5 µs` | `144.4 µs` | **`3.27 ms`** |
| `cute_pcie` (default) | `9.8 µs` | `8.0 µs` | `19.5 µs` | **`38.5 µs`** | **`72.7 µs`** | **`143.2 µs`** | **`3.31 ms`** |
| `nccl_p2p_ll128` | `41.3 µs` | `41.1 µs` | `47.1 µs` | `62.3 µs` | `96.9 µs` | `169.2 µs` | `5.36 ms` |
| `nccl_p2p_auto` | `21.3 µs` | `25.0 µs` | `49.4 µs` | `87.6 µs` | `114.1 µs` | `184.3 µs` | `7.53 ms` |
| `nccl_shm_auto` | `36.1 µs` | `51.4 µs` | `134.9 µs` | `194.7 µs` | `349.3 µs` | `645.9 µs` | `16.74 ms` |
