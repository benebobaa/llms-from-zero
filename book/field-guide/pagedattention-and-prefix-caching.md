# PagedAttention and prefix caching

## What and why

Reserving a single contiguous KV-cache strip sized for each request's worst-case length wastes most of GPU memory (`63.4 %` to `88.6 %` on Lab 6.2's mixed workload) and fragments free space. **PagedAttention** cuts cache VRAM into fixed-size physical blocks (e.g. `16` or `64` tokens) and gives each request a **page table** mapping logical order to any physical blocks, allocating a new block only when the last fills and copying on write when shared blocks diverge. **Prefix caching** keeps completed blocks indexed by a chained token hash so later requests sharing a system prompt or document reuse those blocks directly and skip prefilling them.

## Diagram

{{diagram ../../vol-6/diagrams/ch-6-2-04.jsx | A page table maps logical blocks to physical blocks anywhere in the pool, allowing shared prefix blocks}}

## Minimal example

From `notebooks/src/lab-6-2-batching.py` (`PagedCache.append` with copy-on-write for shared blocks):

```python
slot = s["len"] % self.bs
if slot == 0:
    s["table"].append(self._alloc())
b = s["table"][-1]
if self.ref[b] > 1:                    # copy on write before mutating a shared block
    nb = self._alloc()
    self.k[nb], self.v[nb] = self.k[b].clone(), self.v[b].clone()
    self.ref[b] -= 1
    s["table"][-1], b = nb, nb
self.k[b, slot], self.v[b, slot] = k, v
s["len"] += 1
```

Forking a 53-token request (`4` blocks of 16) copies nothing; appending 1 token to the fork copies only block `3` (`5` blocks total vs `8` unshared).

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `88.6 %` vs `0.0 %` / `6.4 %` | Cache slots wasted on 32 mixed requests: 2,048 strip (`146` fit in 8 GiB) vs 16-token (`1,280`) / 64-token (`1,198`) pages | `data/lab-6-2-batching/paging-waste.csv` |
| `2,976` blocks (`190,464` tokens) | vLLM 0.34.0 KV pool on RTX 3060 at `--gpu-memory-utilization 0.80` (`64`-token blocks, `5.09 GiB` KV) | `data/lab-6-2-batching/server-startup.csv` |
| `269.5 ms` → `19.8 ms` (`13.6×`) | Median TTFT on 2,080-token prompts: cold vs warm shared 2,048-token prefix (`14,336` of `16,640` tokens cached, `86.2 %`) | `data/lab-6-2-batching/prefix-cache.csv` |
| `0.0` | Max abs difference between Lab 6.2 paged attention through page table and contiguous attention | Ch 6.2 |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Server exits at startup: `0.88 GiB` KV needed for `--max-model-len 32768`, only `0.29 GiB` available (max `10880`) | Cache pool cannot fit even one max-length sequence (`32,768 × 28,672 B = 0.875 GiB`; `170` blocks of `64` = `10,880`) | Lower `--max-model-len` or increase GPU memory available for the KV cache |
| Startup refusal (`Free memory ... less than desired GPU memory utilization`) | `--gpu-memory-utilization` exceeds free VRAM (seen with `--disable-extensible-kv-cache` and 3 GiB taken by another process); `0.99` on an empty card started fine but leaves little spare memory | Leave headroom (`0.80`–`0.90`) and check co-located GPU processes before launch |
| Prefix cache hit rate drops to `0 %` despite identical instructions in every prompt | One dynamic token (timestamp or request ID) placed at the start invalidates every chained block hash after it | Put long static instructions/documents first and changing user text at the end; watch `/metrics` hit counters |

## Related

- [The KV cache](the-kv-cache.html)
- [Batching and continuous batching](batching-and-continuous-batching.html)
- [TTFT and TPOT](ttft-and-tpot.html)
- [Chunked prefill](chunked-prefill.html)
- [Ch 6.2 · Batching, Scheduling and PagedAttention](../vol-6/ch-6-2.html)
- [Lab 6.2](../vol-6/lab-6-2.html)
