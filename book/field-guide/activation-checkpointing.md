# Activation checkpointing

## What and why

Activation checkpointing drops internal activations inside each Transformer block during the forward pass, keeps only each block's input tensor, and recomputes the block during backward. When even `B_micro = 1` with long sequences OOMs, gradient accumulation cannot help; per-block checkpointing cuts block activations from roughly `19 · L` copies of `[B, T, d]` to `L + 19`. The price is at most one extra forward pass of arithmetic (`≤ +33 %` FLOPs, `~+19–20 %` wall time in Lab 5.1) for a multi-fold jump in maximum batch size.

## Diagram

{{diagram ../../vol-5/diagrams/ch-5-1-06.jsx | Standard forward stores all L blocks' activations; checkpointing stores only block inputs and recomputes in backward}}

## Minimal example

From Ch 5.1: wrap each Transformer block in `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`:

```python
from torch.utils.checkpoint import checkpoint

for block in self.blocks:
    if self.use_checkpointing and self.training:
        x = checkpoint(block, x, use_reentrant=False)
    else:
        x = block(x)
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `19 · L` → `L + 19` copies | block activation cut (`5.6×` at `L = 8`; nearly `12×` at `L = 32`) | Ch 5.1 |
| `1,980.6 → 850.2 MB` (`+19.1 %` time) | `bf16` vs `bf16 + ckpt` (`107.19 → 127.68 ms`, `B=16, T=512`) | Ch 5.1, `data/lab-5-1-memory/configs.csv` |
| `3,134.1 → 250.6 MB` (`−92.0 %`) | `bf16 + accum (4×4) + ckpt` vs `fp32` (`1.97×` faster) | Ch 5.1, `data/lab-5-1-memory/configs.csv` |
| `B = 54 → 185` (`3.43×`) | max micro-batch on 12 GB RTX 3060 (`T = 512`): `fp32` vs `bf16 + ckpt` | Ch 5.1, `data/lab-5-1-memory/max-batch.csv` |
| `≤ +33 %` FLOPs (`3 → 4` fwd equivs) | theoretical compute cost of full per-block recomputation | Ch 5.1 |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Still OOMs at `B = 186` on 12 GB under `bf16 + ckpt` | Final `[B, T, V]` logits + grads (`7.80 GB`) are not checkpointed | Lower `B_micro` with accumulation or chunk cross-entropy |
| Throughput drops `16 %` (`76,429 → 64,159 tok/s`; step time `+19.1 %`) | Enabled checkpointing when batch already fit in VRAM | Enable only when VRAM is tight or to raise `B_micro` |
| Recomputed forward disagrees with first pass | In-place mutations or unsaved RNG inside checkpointed block | Avoid in-place ops and pass `use_reentrant=False` |

## Related

- [Training memory (16 bytes per parameter)](training-memory-16-bytes-per-parameter.html)
- [Gradient accumulation](gradient-accumulation.html)
- [Backpropagation](backpropagation.html)
- [Ch 5.1 · The Training Loop at Scale: Memory, Precision, Accumulation](../vol-5/ch-5-1.html)
- [Lab 5.1](../vol-5/lab-5-1.html)
