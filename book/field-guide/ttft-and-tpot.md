# TTFT and TPOT

## What and why

Serving latency splits into two user-facing metrics matching the two phases of generation. **TTFT** (*time to first token*) measures how long a user waits from sending a request until the first token arrives; it is dominated by queuing plus compute-bound prefill and grows with prompt length. **TPOT** (*time per output token*) is the average gap between subsequent tokens, `(total time − TTFT) ÷ (n − 1)`, governed by memory-bound decode. Total request time is `TTFT + (n − 1) × TPOT`, so long prompts feel slow to start while long replies feel slow to stream — and fixing each requires a different lever.

## Diagram

{{diagram ../../vol-6/diagrams/ch-6-1-06.jsx | Time to first token vs prompt length, measured on Qwen2.5-1.5B-Instruct (RTX 3060), with compute and weight-read floors}}

## Minimal example

Worked request breakdown from Ch 6.1 (measured RTX 3060 numbers for Qwen2.5-1.5B-Instruct, 4,096-token prompt, `n = 256` output tokens):

```python
ttft_ms = 607.5        # measured 4,096-token prefill
tpot_ms = 20.0         # measured eager decode median (50 tokens/s)
n_tokens = 256
total_s = (ttft_ms + (n_tokens - 1) * tpot_ms) / 1000  # 5.7 s (11 % prefill, 89 % decode)
```

In vLLM 0.34.0 at 1 user (`256` in, `256` out), median TTFT is `38.3 ms` and median TPOT is `10.54 ms` (`94.9` tokens/s).

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `20.72` → `22.80 ms` | Flat TTFT from `1` to `128` prompt tokens (dominated by fixed step floor) | `data/lab-6-1-kvcache/ttft.csv` |
| `147.03` / `607.49` / `3,007.32 ms` | Measured TTFT at `1,024`, `4,096`, and `16,384` prompt tokens (compute-bound regime) | `data/lab-6-1-kvcache/ttft.csv` |
| `38.3 ms` → `735.9 ms` (`p95 1,769.7 ms`) | vLLM TTFT from `1` to `64` concurrent users (`256` in, `256` out) | `data/lab-6-2-batching/concurrency.csv` |
| `10.54 ms` → `20.72 ms` | vLLM median TPOT from `1` to `64` concurrent users (`94.9 → 48.3` tok/s per user) | `data/lab-6-2-batching/concurrency.csv` |
| `269.5 ms` → `19.8 ms` (`13.6×`) | Median TTFT drop on a 2,080-token prompt when a 2,048-token prefix is cached | `data/lab-6-2-batching/prefix-cache.csv` |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Single-user benchmark shows `38.3 ms` TTFT, but a closed-loop load test at 64 users (a stress test, not production traffic) sees `1,769.7 ms` p95 | Measuring at `C = 1` misses prefill queuing (`64 × 256 = 16,384` prompt tokens queued at burst) | Benchmark at target concurrency and report p50 and p95 TTFT and TPOT, not just tokens/s |
| Running users hit `1,174 ms` stalls between tokens whenever a long prompt arrives | Unchunked 8,192-token prefill blocks every active decode stream until finished | Lower `--max-num-batched-tokens` (`2,048` → `345 ms`, `512` → `107 ms` max gap) |
| Static-cache CUDA graph TPOT jumps to `41.94 ms` at 16,384 context (vs `19.95 ms` for the eager loop with a growing cache at the same context) | This library's static cache dispatched a `17×` slower attention kernel (`fmha_cutlassF`, `30.6 ms` vs `1.8 ms` `flash_fwd_splitkv`); a likely reason, untested, is the explicit mask a static cache needs | Profile per-kernel decode latency across long contexts instead of assuming static cache is always faster |

## Related

- [Prefill and decode](prefill-and-decode.html)
- [Batching and continuous batching](batching-and-continuous-batching.html)
- [Chunked prefill](chunked-prefill.html)
- [PagedAttention and prefix caching](pagedattention-and-prefix-caching.html)
- [Ch 6.1 · Prefill, Decode and the KV Cache](../vol-6/ch-6-1.html)
- [Lab 6.1](../vol-6/lab-6-1.html)
