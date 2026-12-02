# Chunked prefill

## What and why

A long prompt takes hundreds of milliseconds to prefill (`1.26 s` for `8,192` tokens on Qwen2.5-1.5B-Instruct), which freezes every running decode user if executed in one uninterrupted step. **Chunked prefill** (Sarathi's idea) gives each engine iteration a fixed token budget (`--max-num-batched-tokens`): the scheduler admits one decode token for every active stream first, then fills the remaining budget with a slice of a waiting prompt. Running streams see only one chunk's delay per step instead of the full prompt, at the cost of a slightly longer TTFT for the long prompt — and under default FCFS queuing, short prompts arriving behind it still wait until its prefill finishes.

## Diagram

{{diagram ../../vol-6/diagrams/ch-6-2-05.jsx | One step's token budget: running decode tokens first, then a chunk of a waiting long prompt}}

## Minimal example

Measured stall experiment from Ch 6.2 (`4` streaming users + one `8,192`-token prompt + `12` short `128`-token requests arriving every `100 ms`):

```text
budget 16,384 (whole prompt): max stream gap 1,174–1,176 ms | long TTFT 1,192–1,197 ms
budget  2,048 (vLLM default): max stream gap   344–  345 ms | long TTFT 1,291–1,294 ms
budget    512 (small chunks): max stream gap         107 ms | long TTFT 1,531–1,532 ms
```

Without the long prompt, the longest gap in a running stream is `33 ms` and short requests have median TTFT `38` to `48 ms`.

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `1,174` → `345` → `107 ms` | Longest gap in running decode streams as token budget drops `16,384 → 2,048 → 512` | `data/lab-6-2-batching/long-prompt-stall.csv` |
| `1,192` → `1,294` → `1,532 ms` | TTFT of the `8,192`-token prompt across budgets `16,384`, `2,048`, and `512` | `data/lab-6-2-batching/long-prompt-stall.csv` |
| `654` / `637` / `907 ms` | Median TTFT of `12` short requests arriving behind the long prompt (vs `38` to `48 ms` baseline) | `data/lab-6-2-batching/long-prompt-stall.csv` |
| `2,048` | Default `--max-num-batched-tokens` in vLLM 0.34.0 on a GPU under `70 GB` | Ch 6.2 |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Running decode streams freeze for `1,174 ms` whenever an `8,192`-token prompt arrives | `--max-num-batched-tokens` set too high (`16,384`), letting the entire prompt run in one step | Lower `--max-num-batched-tokens` (`2,048` or `512`) so decode tokens interleave between prefill chunks |
| Short requests arriving behind a long prompt still suffer `637` to `907 ms` median TTFT even with chunking | Default first-come-first-served (`fcfs`) queue finishes admitting the long prompt before newcomers | Use priority/shortest-first scheduling (*not run here*: the lab did not test vLLM's `priority` policy) or disaggregate prefill and decode onto separate GPUs (Vol 7) |
| Long-prompt TTFT climbs from `1.19 s` to `1.53 s` and short-request median TTFT worsens to `907 ms` | Token budget (`512`) set small: the long prompt needs more steps, so its own TTFT rises to `1.53 s` and the short requests queued behind it wait for it (step overhead was not measured) | Tune `--max-num-batched-tokens` to balance running-stream stall targets against prefill latency |

## Related

- [Prefill and decode](prefill-and-decode.html)
- [Batching and continuous batching](batching-and-continuous-batching.html)
- [TTFT and TPOT](ttft-and-tpot.html)
- [PagedAttention and prefix caching](pagedattention-and-prefix-caching.html)
- [Ch 6.2 · Batching, Scheduling and PagedAttention](../vol-6/ch-6-2.html)
- [Lab 6.2](../vol-6/lab-6-2.html)
