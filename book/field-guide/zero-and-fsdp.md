# ZeRO and FSDP

## What and why

ZeRO and PyTorch's FSDP keep data parallelism's batch split while eliminating its `N`-way memory duplication by sharding optimizer states, gradients, and finally weights across workers. Plain data parallelism stores all `16` bytes per parameter (`2 + 2 + 12`) on every GPU, so a 7 B model needs `112 GB` per GPU before activations. ZeRO-1 shards the `12`-byte optimizer state, ZeRO-2 also shards gradients, and ZeRO-3 (and FSDP) shards weights too—cutting static memory per GPU by `N×` to `16 / N` bytes per parameter. Stages 1 and 2 keep the same communication volume as DDP; stage 3 / FSDP all-gathers each layer's weights before use and frees them right after, adding roughly `1.5×` total communication.

## Diagram

{{diagram ../../vol-5/diagrams/ch-5-3-04.jsx | Memory per GPU across plain DDP and ZeRO stages 1, 2 and 3 for a 7 B model on 8 GPUs}}

## Minimal example

From Ch 5.3 (`data/lab-5-3-parallel/zero-memory.csv`): static bytes per GPU for `Ψ = 7 B` parameters across `N = 8` GPUs (`2` B weights, `2` B grads, `K = 12` B optimizer):

```python
psi, N, K = 7e9, 8, 12
plain  = (2 + 2 + K) * psi / 1e9            # 112.00 GB/GPU
zero_1 = (2 + 2 + K / N) * psi / 1e9        #  38.50 GB/GPU (5.50 B/param)
zero_2 = (2 + (2 + K) / N) * psi / 1e9      #  26.25 GB/GPU (3.75 B/param)
zero_3 = (2 + 2 + K) * psi / N / 1e9        #  14.00 GB/GPU (2.00 B/param)
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `112 → 38.5 → 26.25 → 14 GB` | per-GPU static memory for `7 B` on `8` GPUs: DDP, ZeRO-1, ZeRO-2, ZeRO-3 | Ch 5.3, `data/lab-5-3-parallel/zero-memory.csv` |
| `120 → 31.4 → 16.6 → 1.9 GB` | published ZeRO paper example: `7.5 B` on `64` GPUs (not run here) | Ch 5.3 (Rajbhandari et al., 2019) |
| `~1.5×` DDP volume | published communication cost of ZeRO-3 / FSDP (stages 1–2 match DDP) | Ch 5.3 |
| `1,186,309` / `593,667` of `2,372,618` | params stored per rank under CPU FSDP (`fully_shard`) at `2` and `4` procs | Ch 5.3, `data/lab-5-3-parallel/fsdp-check.csv` |
| `5.59e-09` (`2` procs) / `7.45e-09` (`4` procs) | max gradient diff of CPU FSDP vs single process | Ch 5.3, `data/lab-5-3-parallel/fsdp-check.csv` |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| `AttributeError: module 'torch.mps' has no attribute 'is_initialized'` on Mac CPU | `fully_shard` probed for a default accelerator when no mesh was specified | Pass an explicit CPU device mesh to `fully_shard` |
| ZeRO-1 ranks hold uneven state (`8.39, 8.39, 2.10, 0.11 MB` across 4 ranks) | `ZeroRedundancyOptimizer` assigns whole parameter tensors; two `1024 × 1024` matrices dominate | Expect tensor-granularity imbalance on small models, or use FSDP flat/DTensor sharding |
| OOM during a layer's forward pass even under ZeRO-3 / FSDP | All-gathering a giant layer plus activations still exceeds one GPU's VRAM | Add activation checkpointing or combine FSDP with tensor parallelism |

## Related

- [Training memory (16 bytes per parameter)](training-memory-16-bytes-per-parameter.html)
- [Data parallelism and all-reduce](data-parallelism-and-all-reduce.html)
- [Tensor and pipeline parallelism](tensor-and-pipeline-parallelism.html)
- [Ch 5.3 · Many GPUs](../vol-5/ch-5-3.html)
- [Lab 5.3](../vol-5/lab-5-3.html)
