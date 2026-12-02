# Number formats (fp32, bf16, fp16, fp8)

## What and why

Floating-point formats split bits into sign, exponent (range) and mantissa (precision), trading accuracy for smaller memory and faster Tensor Core compute. `float32` is the reference; `float16` halves memory with good precision but a narrow range that overflows and underflows easily. `bfloat16` keeps `float32`'s 8-bit exponent at coarser precision, avoiding `float16`'s overflow cliff in training. `fp8` (`E4M3` weights/activations, `E5M2` gradients) halves size again on Hopper and Ada GPUs (not run on the book's Ampere RTX 3060).

## Diagram

{{diagram ../../vol-5/diagrams/ch-5-1-04.jsx | IEEE float32, bfloat16 and float16 bit layouts, range and spacing at 1.0}}

## Minimal example

From Ch 5.1 (Lab 5.1): subtract `1e-4` from `w = 1.0` a thousand times. Pure 16-bit formats stall because `1e-4` is smaller than half the gap below `1.0`:

```python
for dtype in (torch.bfloat16, torch.float16, torch.float32):
    w = torch.tensor(1.0, dtype=dtype)
    for _ in range(1000):
        w = w - torch.tensor(1e-4, dtype=dtype)
# bfloat16 -> 1.000000 | float16 -> 1.000000 | float32 -> 0.899983
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `1 + 8 + 23`, max `3.403 × 10³⁸` | `float32` bits and range (`eps = 1.192 × 10⁻⁷`) | Ch 5.1 |
| `1 + 8 + 7`, max `3.390 × 10³⁸` | `bfloat16` bits and range (`eps = 7.812 × 10⁻³`) | Ch 5.1 |
| `1 + 5 + 10`, max `65,504` | `float16` bits and max; min subnormal `5.960 × 10⁻⁸` | Ch 5.1 |
| `E4M3` / `E5M2` | `fp8` on Hopper (`9.0`) / Ada (`8.9`); not on the 3060, FP8 training not run here | Ch 5.1 |
| `145.10` vs `77.85` TFLOP/s (1.86×) | `4096` matmul in `fp8` E4M3 vs `bf16`, rented Colab L4 (Ada, `8.9`) | Ch 5.1, `data/gpu-probe/l4.txt` |
| `2.71×` (`290.24 → 107.19 ms`) | `SmallGPT` step on RTX 3060: `fp32` vs `bf16` autocast | Ch 5.1, `data/lab-5-1-memory/configs.csv` |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Pure 16-bit weights never move (`1.000000`) | Small steps (`10⁻⁴`–`10⁻⁶`) round away below half a ULP | Keep `fp32` master weights via `autocast` |
| `27.31 %` of grads become `0.0` in `fp16` | Gradients underflow below `5.960 × 10⁻⁸` | Use `bf16`, or wrap `fp16` in `GradScaler` |
| `inf`/`NaN` in `float16` softmax or loss | `e^x` overflows `65,504` past `x = 11.09` | Keep reductions in `fp32` via `autocast` |

## Related

- [Mixed precision and loss scaling](mixed-precision-and-loss-scaling.html)
- [Quantization](quantization.html)
- [FLOP and FLOP/s](flop-and-flop-s.html)
- [Ch 5.1 · The Training Loop at Scale: Memory, Precision, Accumulation](../vol-5/ch-5-1.html)
- [Lab 5.1](../vol-5/lab-5-1.html)
