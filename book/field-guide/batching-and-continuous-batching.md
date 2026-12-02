# Batching and continuous batching

## What and why

Because a batch-1 decode step reads every model weight to produce one token, multiplying the same weights by `B` users at once shares that weight read and raises throughput almost linearly until compute catches up (~`79` users for weights alone, ~`111` including KV reads on Qwen2.5-1.5B-Instruct). **Static batching** starts `B` requests together and waits for the longest one to finish, wasting slots whenever reply lengths differ. **Continuous batching** (Orca's iteration-level scheduling) checks the batch after *every* decode step, evicting finished requests and admitting waiting ones immediately so slots stay full.

## Diagram

{{diagram ../../vol-6/diagrams/ch-6-2-03.jsx | Static batching leaves idle slots behind short requests; continuous batching refills them at every step}}

## Minimal example

Roofline decode step model from Ch 6.2 (Qwen2.5-1.5B-Instruct fp16 on RTX 3060, `T = 384` cached tokens per user):

```python
t_mem_ms  = (3_087_428_608 + B * 384 * 28_672) / 336.2e9 * 1e3
t_comp_ms = (B * 2 * 1_543_714_304) / 26.65e12 * 1e3
step_ms   = max(t_mem_ms, t_comp_ms)
# B=1:  max(9.22, 0.12) = 9.22 ms ->   109 tok/s (memory-bound)
# B=64: max(11.28, 7.41) = 11.28 ms -> 5,674 tok/s (memory-bound)
# B=128: max(13.38, 14.83) = 14.83 ms -> 8,633 tok/s (compute-bound)
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `36.8 %` | Useful slot-steps in 4 static batches of 8 (`3,392` useful tokens of `9,216` slot-steps) | `data/lab-6-2-batching/static-vs-continuous.csv` |
| `462.2` vs `262.4` tok/s (`1.76×`) | vLLM continuous (`7.34 s`) vs waves of 8 (`12.92 s`) on the 32 mixed-length requests | `data/lab-6-2-batching/static-vs-continuous.csv` |
| `93.9` → `2,703.1` tok/s (`28.8×`) | vLLM total throughput from `C = 1` to `C = 64` users (per-user TPOT `10.54 → 20.72 ms`) | `data/lab-6-2-batching/concurrency.csv` |
| `1,124.3` tok/s (`12.76 ms` TPOT) | Operating point at `C = 16` users where every user still gets `> 75` tok/s (`78.4` tok/s) | `data/lab-6-2-batching/concurrency.csv` |
| `52.9×` throughput (`1.21×` step) | Hand-written batched loop from `B = 1` (`18.75 ms`) to `B = 64` (`22.69 ms`, `2,821.0` tok/s) | `data/lab-6-2-batching/hand-loop-batch.csv` |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Static batches achieve only `262.4` tok/s on vLLM (`2.9` average live requests out of `8` slots) | Short requests finish early while slots sit idle waiting for the 512-token straggler | Use continuous (iteration-level) batching so finished slots refill on the very next decode step |
| Per-user speed drops from `94.9` to `48.3` tok/s and p95 TTFT hits `1,769.7 ms` at `C = 64` | Pushing concurrency for max throughput increases per-step work and prefill queuing | Pick concurrency (`--max-num-seqs`) from the measured latency-throughput table for your SLA |
| Measured vLLM throughput falls from `87 %` to `48 %` of the decode-only roofline at `C = 64` | Likely: the decode-only model ignores prefill steps interleaved as requests finish and new prompts arrive (consistent with the numbers, not isolated in the lab) | Account for mixed prefill + decode work when capacity planning; monitor queue depth on `/metrics` |

## Related

- [Prefill and decode](prefill-and-decode.html)
- [TTFT and TPOT](ttft-and-tpot.html)
- [PagedAttention and prefix caching](pagedattention-and-prefix-caching.html)
- [Chunked prefill](chunked-prefill.html)
- [Ch 6.2 · Batching, Scheduling and PagedAttention](../vol-6/ch-6-2.html)
- [Lab 6.2](../vol-6/lab-6-2.html)
