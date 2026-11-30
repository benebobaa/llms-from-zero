# Gradient accumulation

## What and why

Gradient accumulation splits one large effective batch `B_eff = K · B_micro` into `K` micro-batches, summing scaled gradients into `.grad` before one optimizer step. Because PyTorch frees each micro-batch's activations as soon as `.backward()` returns, peak activation memory scales with `B_micro` rather than `B_eff`—cutting activations by roughly `K×` with the same mathematical update. Dividing each micro-batch loss by `K` keeps `.grad` equal to the full-batch mean gradient. It adds only modest overhead from extra launches and skinnier multiplies.

## Diagram

{{diagram ../../vol-5/diagrams/ch-5-1-05.jsx | Gradient accumulation: one batch of 16 vs four micro-batches of 4}}

## Minimal example

From Ch 5.1: divide each micro-batch loss by `K`, run `.backward()` `K` times, then step once:

```python
optimizer.zero_grad(set_to_none=True)
for micro_x, micro_y in micro_batches:        # K micro-batches of size B_micro
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss = F.cross_entropy(model(micro_x).reshape(-1, V), micro_y.reshape(-1)) / K
    loss.backward()                           # adds into p.grad, frees activations
optimizer.step()
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `1,980.6 → 573.3 MB` (`−71.1 %`) | activation drop (`bf16` vs `bf16 + accum 4×4`, `B_eff=16, T=512`) | Ch 5.1, `data/lab-5-1-memory/configs.csv` |
| `2,472.4 → 1,058.8 MB` | total peak VRAM cut (`bf16` vs `bf16 + accum 4×4`) | Ch 5.1, `data/lab-5-1-memory/configs.csv` |
| `107.19 → 123.46 ms` (`+15.2 %`) | step time cost of `4×4` accumulation vs `B = 16` | Ch 5.1, `data/lab-5-1-memory/configs.csv` |
| `9.499 × 10⁻⁸` (`1.260 × 10⁻⁶` rel) | max grad diff: full `B = 16` vs `4×4` accum in `fp32` | Ch 5.1, `data/lab-5-1-memory/accum-equiv.csv` |
| `41.940` vs `5.243` (`8.00×`) | step-0 grad norm when `/ K` (`K = 8`) is omitted | Ch 5.1, Lab 5.1 |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| SGD diverges (`4.9442 → 5.1172`) with `8.00×` grad norm | Omitted `/ K`, so `.grad` holds the sum instead of the mean | Divide each micro-batch loss by `K` |
| Under AdamW, clipping triggers constantly though loss moves | `m / √v` hides missing `/ K`, but `clip_grad_norm_` sees `K×` norms | Divide loss by `K` and check grad norm vs full-batch |
| Throughput falls sharply at large `K` | `B_micro` fell left of the GPU roofline ridge | Keep `B_micro` as large as VRAM allows |

## Related

- [Training memory (16 bytes per parameter)](training-memory-16-bytes-per-parameter.html)
- [Activation checkpointing](activation-checkpointing.html)
- [PyTorch autograd and the training loop](pytorch-autograd-and-the-training-loop.html)
- [Ch 5.1 · The Training Loop at Scale: Memory, Precision, Accumulation](../vol-5/ch-5-1.html)
- [Lab 5.1](../vol-5/lab-5-1.html)
