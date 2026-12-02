# Data parallelism and all-reduce

## What and why

Data parallelism (DDP) places an identical copy of the model on every worker, feeds each worker a different `B / N` slice of the batch, and averages the gradients across workers so every copy takes the exact same step. The averaging uses an all-reduce collective; a ring all-reduce splits each vector into `N` chunks and runs `N − 1` reduce-scatter steps plus `N − 1` all-gather steps so every worker sends (and receives) only `2(N − 1)/N · S` bytes, nearly independent of `N`. PyTorch's `DistributedDataParallel` overlaps these all-reduces with the backward pass. Because every worker still holds the full `16 B/param` model state, plain DDP speeds up training but never lets a larger model fit.

## Diagram

{{diagram ../../vol-5/diagrams/ch-5-3-03.jsx | Ring all-reduce across four workers: three reduce-scatter steps followed by three all-gather steps}}

## Minimal example

From Ch 5.3: four workers hold `[1,2,3,4]`, `[5,6,7,8]`, `[9,10,11,12]`, `[13,14,15,16]`. After `3` reduce-scatter + `3` all-gather steps (sending `6` chunks = `1.5 S` per worker), every worker holds `[28, 32, 36, 40]`. In PyTorch:

```python
dist.all_reduce(grad, op=dist.ReduceOp.SUM)
grad /= world_size   # every rank now holds the exact mean gradient
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `2(N − 1)/N · S` (`1.5 S` at `N = 4`, `1.998 S` at `N = 1024`) | bytes sent per worker in a ring all-reduce (the same amount is received at the same time; the naive gather-to-one scheme costs its busiest link `2(N − 1) S`, one direction after the other) | Ch 5.3 |
| `5.59e-09` (`fp32`), `1.04e-17` (`fp64`) | max gradient diff vs 1 process on `2` CPU processes (replica spread `0`) | Ch 5.3, `data/lab-5-3-parallel/ddp-equivalence.csv` |
| `3.30 GB/s` (`2` procs) / `1.85 GB/s` (`4` procs) | `gloo` CPU all-reduce bus bandwidth at `64 MiB` (`67.1 MB`) on M1 (not GPU); a rerun gave `2.86` / `1.62` | Ch 5.3, `data/lab-5-3-parallel/allreduce-size.csv` |
| `0 %` → `35.5 %` → `41.8 %` | share of step time of the all-reduce block (collective plus copying the gradients in and out; the collective alone is about two thirds to three quarters of it) at `1`, `2`, `4` CPU procs (`10.0`, `24.1`, `46.2 ms`); compute and optimizer time grew too (`10.1` → `26.0 ms`), so about half of the slowdown is process interference | Ch 5.3, Lab 5.3 |
| `600` / `900 GB/s` (NVLink A100/H100, both directions added; `300` / `450` per direction), `50 GB/s` (IB NDR, per direction) | published GPU interconnect bandwidths (not run here); PCIe 4.0 / 5.0 x16 are `32` / `64 GB/s` per direction | Ch 5.3 |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Replicas never agree: the `1.248e-01` weight gap of the starting seeds is still there after 50 steps, despite gradient averaging | Ranks initialised with different seeds (`100 + rank`) without broadcasting; identical gradients cannot change the gap | Use identical seeds or wrap in `DDP`, which broadcasts rank 0's weights |
| No error, yet held-out loss degrades (`1.9926` vs `1.4860`, `32.2 %` vs `52.5 %` acc) | Every rank read the same data indices (`32` distinct examples instead of `128`) | Partition batches per rank with `DistributedSampler` or a rank offset |
| Rank 0 hangs for `5.0 s` then times out; rank 1 reports nothing | `dist.all_reduce` was placed inside `if rank == 0:` | Call every collective unconditionally on all ranks and set a timeout |

## Related

- [ZeRO and FSDP](zero-and-fsdp.html)
- [Tensor and pipeline parallelism](tensor-and-pipeline-parallelism.html)
- [Gradient accumulation](gradient-accumulation.html)
- [Ch 5.3 · Many GPUs](../vol-5/ch-5-3.html)
- [Lab 5.3](../vol-5/lab-5-3.html)
