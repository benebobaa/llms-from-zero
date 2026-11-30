# Training memory (16 bytes per parameter)

## What and why

AdamW training needs 16 bytes per parameter of persistent GPU memory—eight times the 2 bytes of 16-bit inference—before storing any activations. Every weight keeps parameters, gradients, and two 32-bit AdamW moments (`m`, `v`). Mixed precision leaves the static total at 16 bytes per parameter under both ZeRO (`2 + 2 + 12`: 16-bit weights/grads plus `fp32` master, `m`, `v`) and PyTorch `autocast` (`4 + 4 + 8`). Once `16N` exceeds one GPU's VRAM, sharding across GPUs becomes mandatory.

## Diagram

{{diagram ../../vol-5/diagrams/ch-5-1-02.jsx | Static memory per parameter: 2 B inference vs 16 B AdamW training, with RTX 3060 measurements}}

## Minimal example

From Ch 5.1 (`data/lab-5-1-memory/components.csv`): `SmallGPT` (`N = 29,676,544`) takes `16N = 474.82 MB`. For a `7 B` model (`1 GB = 10⁹` bytes):

```python
N = 7_000_000_000
inference_16bit_gb = 2 * N / 1e9    # 14.00 GB
train_adamw_gb     = 16 * N / 1e9   # 112.00 GB (exceeds an 80 GB GPU)
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `16` vs `2` B/param (`8×`) | AdamW static training state vs 16-bit inference weights | Ch 5.1 |
| `483.21 MB` (`16.283 B/param`) | RTX 3060 static state for `SmallGPT` (formula `474.82 MB`) | Ch 5.1, `data/lab-5-1-memory/components.csv` |
| `112.00` / `1,120.00 GB` | static AdamW training memory for `7 B` / `70 B` models | Ch 5.1 |
| `3,134.1` vs `488.6 MB` (`6.4×`) | activations vs static state (`fp32, B = 16, T = 512`) | Ch 5.1, `data/lab-5-1-memory/configs.csv` |
| `1,084.21 MB` | extra eager-attention activations over SDPA (`B = 4, T = 1,024`) | Ch 5.1, `data/lab-5-1-memory/activation-growth.csv` |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| `OutOfMemoryError: Tried to allocate 1024.00 MiB` (`fp32, B=64`) | `fp32` `[B, T, V]` logits (`1,024 MiB`) + `~10 GiB` activations fill `11.63 GiB` | Enable `bf16`, accumulation, checkpointing, or chunked loss |
| `7 B` model fits inference (`14 GB`) but OOMs training on `80 GB` | Static AdamW state alone is `112 GB` (`16N`) | Shard state across GPUs with ZeRO / FSDP |
| Gigabytes `reserved by PyTorch but unallocated` at OOM | Allocator fragmentation rather than raw capacity | Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |

## Related

- [Mixed precision and loss scaling](mixed-precision-and-loss-scaling.html)
- [Gradient accumulation](gradient-accumulation.html)
- [Activation checkpointing](activation-checkpointing.html)
- [ZeRO and FSDP](zero-and-fsdp.html)
- [Ch 5.1 · The Training Loop at Scale: Memory, Precision, Accumulation](../vol-5/ch-5-1.html)
- [Lab 5.1](../vol-5/lab-5-1.html)
