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
| `154 ms` vs `0.107 ms` | first `512 × 512` matmul in a fresh process vs second call | Ch 4.1 |
| `1.42 s` (`~6,900` calls) | first `torch.compile` call with caches off, and break-even count at `2²²` elements | Ch 4.1 |
| `2,609 TFLOP/s` | bogus RTX 3060 matmul speed when timed without `synchronize` | Lab 0.1 |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Impossible speed (`2,609 TFLOP/s`) or `RuntimeError` from `elapsed_time` | Clock stopped or event read before the GPU finished | Call `end.synchronize()` (or `torch.cuda.synchronize()`) before reading |
| First call looks `> 1,000×` slower (`154 ms` vs `0.107 ms`, or `1.42 s` for `torch.compile`) | Timed CUDA context init, library loading or kernel compilation | Run warm-up iterations and `synchronize()` before starting the timer |
| Small-op benchmark reads `13.20 µs` instead of `5.73 µs` | Synchronising after every single tiny call measures CPU–GPU round trips | Time many back-to-back calls (at least `30 ms` total) between one pair of events |

## Related

- [FLOP and FLOP/s](flop-and-flop-s.html)
- [Arithmetic intensity and the roofline](arithmetic-intensity-and-the-roofline.html)
- [The memory hierarchy (SRAM, GDDR, HBM)](the-memory-hierarchy-sram-gddr-hbm.html)
- [Ch 4.1 · Why GPUs: Compute, Memory and the Roofline](../vol-4/ch-4-1.html)
- [Lab 4.1](../vol-4/lab-4-1.html)
