# Mixed precision and loss scaling

## What and why

Mixed precision runs matrix multiplies and stores activations in 16 bits (`bf16` or `fp16`) for Tensor Core speed and smaller activations, while keeping `fp32` master weights and sensitive reductions (`LayerNorm`, `softmax`, `F.cross_entropy`) in 32 bits. Pure 16-bit weights stall because tiny updates (`10⁻⁴`–`10⁻⁶`) round away below half a ULP. Under `float16` (5-bit exponent), small gradients silently underflow to zero below `5.960 × 10⁻⁸`, so `GradScaler` scales the loss before `.backward()` and unscales before stepping. On Ampere+, `bfloat16` keeps `float32`'s 8-bit exponent and needs no scaler.

## Diagram

{{diagram ../../vol-5/diagrams/ch-5-1-07.jsx | Peak VRAM, step time and max batch size across fp32, bf16, accumulation and checkpointing}}

## Minimal example

From Ch 5.1: use `torch.amp.autocast` (`bf16` on Ampere+ needs no `GradScaler`; pair `fp16` with `GradScaler` on older GPUs like T4):

```python
scaler = torch.amp.GradScaler("cuda")   # needed for fp16; omit for bf16
with torch.amp.autocast("cuda", dtype=torch.float16):
    loss = F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))
scaler.scale(loss).backward()
scaler.unscale_(optimizer)
scaler.step(optimizer)
scaler.update()
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `2.71×` (`290.24 → 107.19 ms`) | `SmallGPT` step on RTX 3060 (`B=16, T=512`): `fp32` vs `bf16` | Ch 5.1, `data/lab-5-1-memory/configs.csv` |
| `3,622.6 → 2,472.4 MB` (`−31.8 %`) | peak VRAM cut from `fp32` to `bf16` autocast | Ch 5.1, `data/lab-5-1-memory/configs.csv` |
| `27.31 %` (`6,887,840` of `25.2 M`) | block grads silently zeroed in unscaled `fp16` at loss `0.02379` | Ch 5.1, Lab 5.1 |
| `0.00 %` (`0` of `25.2 M`) | exact-zero block grads in `bf16` without `GradScaler` | Ch 5.1, Lab 5.1 |
| `1.000000` vs `0.899983` | `w` after 1,000 steps of `−10⁻⁴`: pure 16-bit vs `fp32` master | Ch 5.1, Lab 5.1 |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Training stalls silently; `27.31 %` of grads are exact `0.0` | Unscaled `fp16` gradients underflow below `5.96 × 10⁻⁸` | Use `bf16`, or wrap `fp16` in `GradScaler` |
| Weights freeze at initial values under `model.bfloat16()` | Updates smaller than half a 16-bit ULP round away | Keep `fp32` master weights via `autocast` |
| Gradient clipping fires on every step under `fp16` | Clipped scaled gradients before unscaling | Call `scaler.unscale_(optimizer)` before `clip_grad_norm_` |

## Related

- [Number formats (fp32, bf16, fp16, fp8)](number-formats-fp32-bf16-fp16-fp8.html)
- [Training memory (16 bytes per parameter)](training-memory-16-bytes-per-parameter.html)
- [Gradient accumulation](gradient-accumulation.html)
- [Ch 5.1 · The Training Loop at Scale: Memory, Precision, Accumulation](../vol-5/ch-5-1.html)
- [Lab 5.1](../vol-5/lab-5-1.html)
