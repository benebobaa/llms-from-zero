# Operator fusion

## What and why

Elementwise operations, LayerNorm, and softmax sit far left of the GPU roofline ridge: they are memory-bound, so their runtime equals bytes moved divided by VRAM bandwidth. Running a chain like `gelu(x * 2 + 1)` as three eager kernels writes and re-reads the full tensor between every step (`24` bytes per float32 element). **Operator fusion** combines the chain into one kernel so intermediates stay in on-chip registers, moving `x` in once and `y` out once (`8` bytes per element). Because bandwidth stays the same (`332.2 GB/s`), speed-up equals the exact ratio of bytes eliminated (`24 ÷ 8 = 3.00 ×`).

## Diagram

{{diagram ../../vol-4/diagrams/ch-4-1-08.jsx | gelu(x * 2 + 1) as three kernels (24 B/elem) vs one fused kernel (8 B/elem), with measured RTX 3060 times}}

## Minimal example

From `notebooks/src/lab-4-1-roofline.py` (eager 3-kernel chain vs fused `torch.compile`, `67,108,864` float32 elements):

```python
def chain(x):
    return F.gelu(x * 2 + 1)          # 3 kernels: 24 B/elem -> 4.848 ms (332.2 GB/s)

fused_chain = torch.compile(chain)    # 1 kernel:   8 B/elem -> 1.616 ms (332.2 GB/s, 3.00x)
```

On `4,096 × 4,096` float32 softmax, fusing 5 ops (`32` B/elem) into 1 kernel (`8` B/elem) speeds it up `4.06 ×` (`1.644 ms → 0.405 ms`).

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `4.848 ms` → `1.616 ms` (`3.00 ×`) | `gelu(x * 2 + 1)` on `67,108,864` floats, eager (`24 B/elem`) vs `torch.compile` (`8 B/elem`) | `data/lab-4-1-roofline/fusion.csv` |
| `332.2 GB/s` | Achieved memory bandwidth of *both* unfused and fused `chain(x)` | Ch 4.1 |
| `1.644 ms` → `0.405 ms` (`4.06 ×`) | `4,096 × 4,096` float32 softmax: 5 ops (`32 B/elem`) vs `torch.compile` (`8 B/elem`) | `data/lab-4-1-roofline/fusion.csv` |
| `23 µs` → `41 µs` (`0.56 ×`) | Compiled chain slower than eager at tiny size (`65,536` elements) | Ch 4.1 |
| `0.205 ms` saved per call (`~4,900` calls per second of compile time) | Eager `0.308 ms` vs compiled `0.103 ms` at `2^22` elements; break-even = compile time ÷ saving (the compile time itself was not saved) | `data/lab-4-1-roofline/fusion.csv` |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Replacing `tanh`/`erf`/`exp` with cheaper maths gives about zero speed-up (each takes about as long as `x + 1` on `67` million floats) | Kernel is memory-bound (`3.75 FLOP/byte` upper bound vs `28.2` ridge); arithmetic hides behind VRAM reads | Fuse adjacent ops into one kernel to cut bytes moved rather than simplifying maths |
| `torch.compile` makes a tiny kernel slower (`41 µs` vs `23 µs` at `65,536` elements) | Compiled dispatch carries tens of microseconds of fixed overhead exceeding 3 small launches | Fuse large tensors or compile whole model blocks / use CUDA graphs to amortise dispatch |
| Benchmark reports `torch.compile` as hundreds of times slower on a quick script | First call includes the compilation time (about `4,900` calls per second of compile time to break even at `2^22`) | Warm up compiled functions before timing, and only compile hot paths called thousands of times |

## Related

- [Arithmetic intensity and the roofline](arithmetic-intensity-and-the-roofline.html)
- [Triton](triton.html)
- [Online softmax and FlashAttention](online-softmax-and-flashattention.html)
- [Timing GPU code](timing-gpu-code.html)
- [Ch 4.1 · Why GPUs: Compute, Memory and the Roofline](../vol-4/ch-4-1.html)
- [Lab 4.1](../vol-4/lab-4-1.html)
