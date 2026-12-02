# The knee: latency against request rate

## What and why

Latency is flat while a server keeps up and explodes past one request rate, and that rate, the knee, is how you describe a service. Write the definition down before you look at the data. The lab's definition: the highest offered rate at which p99 TTFT is at most `1,000 ms` and p99 ITL is at most `150 ms`. A **p99** is the value that 99 % of requests stay under. Throughput flattens, and the extra requests wait in a queue. The flat value of a 30-second run is a whole-run average with ramp-up and drain in it, so it understates what the server can do. Past the knee ITL stops rising at about `100 ms` because the batch is full, while TTFT, which is queueing time, has no such limit.

## Diagram

{{diagram ../../vol-7/diagrams/ch-7-1-05.jsx | Measured: TTFT p50, p95 and p99 and ITL p50 and p99 against the offered request rate, with the knee marked and the 30-second throughput plateau shown}}

## Minimal example

From section 6b of `notebooks/src/lab-7-1-serve.py`:

```python
ok = [r for r in sweep_rows
      if r["ttft_ms_p99"] <= 1000.0 and r["itl_ms_p99"] <= 150.0]
knee = max(r["offered"] for r in ok)
# 20 requests/s passes: p99 TTFT 349.9 ms, p99 ITL 133.26 ms
# 22 requests/s fails:  p99 TTFT 3,019.6 ms
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `20` requests/s | the knee by that definition, with p99 TTFT `349.9 ms` and p99 ITL `133.26 ms` | Ch 7.1, `data/lab-7-1-serve/sweep-main.csv` |
| `3,019.6 ms` | p99 TTFT at 22 requests/s, `8.6` times larger for 10 % more load | Ch 7.1, `data/lab-7-1-serve/sweep-main.csv` |
| `19.29` requests/s (`2,470` tokens/s) | whole-run throughput of the 30 s run at 32 requests/s offered; a lower bound on capacity (in 60 s steady-window repeats at 24 requests/s, server counters over 15–60 s gave median `18.49` completed requests/s, range `18.22`–`19.20`, and `19.16` by generated tokens, range `18.92`–`19.17`) | Ch 7.1, `data/lab-7-1-serve/sweep-main.csv`, `reruns/capacity-repeat.csv` |
| `256` running, `62` / `294` waiting | the cap (`--max-num-seqs`) and the queue at 22 and 32 requests/s | Ch 7.1, `data/lab-7-1-serve/sweep-main.csv` |
| `0.322` | peak `kv_usage` at 32 requests/s, a fraction (`32.2 %`) | Ch 7.1, `data/lab-7-1-serve/sweep-main.csv` |
| `8` requests/s | the knee with the KV cache capped at 128 MiB | Ch 7.1, `data/lab-7-1-serve/sweep-small-cache.csv` |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Two `30 s` runs at nearly the same rate differ by `4.7` times: p99 TTFT `4,352.8 ms` at 24 requests/s, `926.5 ms` at 24.1 | Above the knee the queue grows for as long as the test runs, so p99 depends on its length (`387.0`, `926.5`, `5,565.9 ms` at `15`, `30`, `60 s`) and on the random arrival draw (another seed) | Report the rate, test length and queue length; repeat the run |
| ITL p50 flat at `12.6 ms`, TTFT exploding, KV use `100 %`, preemptions growing (`381`) | The cache is too small; requests are evicted and recomputed | Add cache, as in the small-cache run |
| ITL p50 near `100 ms`, `294` waiting, but cache only `32.2 %` full | The running count hit the `256` cap; the step with 256 sequences is the limit | Fewer sequences and a faster step; more cache would not help |

## Related

- [Load testing: open and closed loops](load-testing-open-and-closed-loops.html)
- [Alerts that matter](alerts-that-matter.html)
- [Batching and continuous batching](batching-and-continuous-batching.html)
- [Ch 7.1 · Serving a Real Model](../vol-7/ch-7-1.html)
- [Lab 7.1](../vol-7/lab-7-1.html)
