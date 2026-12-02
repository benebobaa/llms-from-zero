# Arithmetic intensity and the roofline

## What and why

Arithmetic intensity is FLOP performed per byte moved to and from memory, and the roofline uses it to show whether compute or memory limits a kernel. No kernel runs faster than `min(P, I × B)` for peak compute `P`, bandwidth `B`, and intensity `I`. The two roofs meet at the ridge point `I* = P / B`: left of it is memory-bound, right of it is compute-bound. Checking intensity first stops you from tuning arithmetic in a memory-bound kernel.

## Diagram

{{diagram ../../vol-4/diagrams/ch-4-1-07.jsx | Measured roofline of the RTX 3060 from Lab 4.1}}

## Minimal example

From `notebooks/src/lab-4-1-roofline.py`: float32 vector add `z = x + y` does `1` FLOP on `12` bytes (`I = 1/12 ≈ 0.083 FLOP/byte`):

```python
def attainable(intensity, peak_gflops, bw_gbs):
    return min(peak_gflops, intensity * bw_gbs)

attainable(1 / 12, 12737, 336.2)   # 28.0 GFLOP/s -> memory-bound (> 99.7 % idle)
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `35.4 FLOP/byte` | RTX 3060 spec fp32 ridge (`12,737 / 360`) | Ch 4.1 |
| `28.2` / `80.3 FLOP/byte` | RTX 3060 measured fp32 (`9,478 / 336.2`) and fp16 (`26,993 / 336.2`) ridges | Ch 4.1 |
| `0.083 FLOP/byte` | intensity of float32 vector add (`1 / 12`) | Ch 4.1 |
| `n / 6` (fp32), `n / 3` (fp16) | ideal `n × n` matmul intensity; crosses fp32 ridge at `n ≈ 212` | Ch 4.1 |
| `0.3975 ms` vs `0.4589 ms` | `8,192 × 8,192` fp16 weights × batch at `b = 1` vs `b = 64` (ridge `b ≈ 80`) | Ch 4.1, `data/lab-4-1-roofline/skinny.csv` |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Replacing `tanh`/`erf` with cheaper ops gives about `0 %` speedup (each takes about as long as `x + 1`; playground 7b) | Elementwise ops sit far left of the ridge (`≤ 3.75 FLOP/byte`) | Cut bytes moved via kernel fusion or narrower dtypes |
| `n = 256` fp32 matmul (`I = 42.7`) hits only `23.2 %` of peak | Roofline ignores launch floor (`~5 µs`) and SM fill | Use larger matrices or batches to fill all `28` SMs |
| Ideal intensity (`682.7`) hides real memory traffic | Real `n = 4,096` fp32 matmul moved `2.1 GB` vs `0.2 GB` (`I = 65`) | Measure actual bus bytes with Nsight Compute (`ncu`) |

## Related

- [FLOP and FLOP/s](flop-and-flop-s.html)
- [The memory hierarchy (SRAM, GDDR, HBM)](the-memory-hierarchy-sram-gddr-hbm.html)
- [Operator fusion](operator-fusion.html)
- [Prefill and decode](prefill-and-decode.html)
- [Ch 4.1 · Why GPUs: Compute, Memory and the Roofline](../vol-4/ch-4-1.html)
- [Lab 4.1](../vol-4/lab-4-1.html)
