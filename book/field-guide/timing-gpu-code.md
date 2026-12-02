# Timing GPU code

## What and why

GPU operations run asynchronously: Python enqueues a kernel and returns microseconds later while the GPU has barely started. A plain wall-clock stopwatch without synchronisation therefore measures Python's queueing overhead rather than the kernel. Accurate GPU timing warms up first to skip one-off initialisation and compilation, runs enough back-to-back iterations to clear the microsecond launch floor, records GPU-side CUDA events (or synchronises before reading the clock), and takes the median across repeats.

## Diagram

{{diagram ../../vol-4/diagrams/lab-4-1-01.jsx | Measurement pipeline and the three GPU timing failure playgrounds from Lab 4.1}}

## Minimal example

From `notebooks/src/lab-4-1-roofline.py`: warm up, record CUDA events around a back-to-back loop of `reps` calls, synchronise on `end`, and take the median across repeats:

```python
def loop_ms(fn, reps):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / reps
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `5.80 µs` | Python issuing one `add_(1)` without waiting | Ch 4.1, `data/lab-4-1-roofline/launch.csv` |
| `5.73 µs` | one `add_(1)` per op when issued back to back | Ch 4.1, `data/lab-4-1-roofline/launch.csv` |
| `13.20 µs` | one `add_(1)` round trip with `synchronize` after every call | Ch 4.1, `data/lab-4-1-roofline/launch.csv` |
| first call ≫ second call | first `512 × 512` matmul in a fresh process vs the second call, and the first `torch.compile` call (Lab 4.1 playground 7c prints both; not saved) | Ch 4.1 |
| `2,127 TFLOP/s` | bogus Colab T4 matmul speed when timed without `synchronize` (its real fp32 speed was `3,085 GFLOP/s`) | Lab 0.1, `data/lab-0-1/colab-t4-run.txt` |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Impossible speed (`2,127 TFLOP/s` on a T4 in Lab 0.1) or `RuntimeError` from `elapsed_time` | Clock stopped or event read before the GPU finished | Call `end.synchronize()` (or `torch.cuda.synchronize()`) before reading |
| First call looks far slower than the second (library loading, or compilation for `torch.compile`; Lab 4.1 playground 7c prints both, not saved) | Timed CUDA context init, library loading or kernel compilation | Run warm-up iterations and `synchronize()` before starting the timer |
| Small-op benchmark reads `13.20 µs` instead of `5.73 µs` | Synchronising after every single tiny call measures CPU–GPU round trips | Time many back-to-back calls (at least `30 ms` total) between one pair of events |

## Related

- [FLOP and FLOP/s](flop-and-flop-s.html)
- [Arithmetic intensity and the roofline](arithmetic-intensity-and-the-roofline.html)
- [The memory hierarchy (SRAM, GDDR, HBM)](the-memory-hierarchy-sram-gddr-hbm.html)
- [Ch 4.1 · Why GPUs: Compute, Memory and the Roofline](../vol-4/ch-4-1.html)
- [Lab 4.1](../vol-4/lab-4-1.html)
