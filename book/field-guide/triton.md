# Triton

## What and why

Triton is a Python language for writing GPU kernels one **block (tile)** of data at a time instead of one thread at a time. You write vectorised loads (`tl.load`), on-chip array ops (`tl.dot`, `tl.max`, `tl.exp`), and stores (`tl.store`) with explicit masks, while the Triton compiler automatically maps threads, coalesces memory reads, manages shared memory, and allocates registers. That lets you write custom fused kernels — like row-wise softmax in 16 lines or FlashAttention in ~70 lines — that match or beat hand-tuned CUDA libraries without manual `threadIdx` pointer maths or `__syncthreads()` barriers.

## Diagram

{{diagram ../../vol-4/diagrams/ch-4-3-02.jsx | Unfused 5-op softmax (32 B/elem) vs fused Triton softmax (8 B/elem), with measured RTX 3060 times and GB/s}}

## Minimal example

From Ch 4.3 (Lab 4.3's 16-line fused row-wise softmax kernel):

```python
@triton.jit
def softmax_kernel(x_ptr, y_ptr, x_row_stride, y_row_stride, n_cols, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols
    x = tl.load(x_ptr + row_idx * x_row_stride + col_offsets, mask=mask, other=-float("inf"))
    numerator = tl.exp(x - tl.max(x, axis=0))
    tl.store(y_ptr + row_idx * y_row_stride + col_offsets, numerator / tl.sum(numerator, axis=0), mask=mask)
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `0.4045 ms` (`331.8 GB/s`) | Triton softmax on `4,096 × 4,096` float32 vs `1.6449 ms` naive (`4.07 ×`) and `0.4276 ms` `torch.softmax` | `data/lab-4-3-triton/softmax.csv` |
| `332.4 GB/s` (`98.9 %`) | Triton softmax at `n_cols = 8,192` (`0.8076 ms`), nearly saturating the 3060's `336.2 GB/s` ceiling | `data/lab-4-3-triton/softmax.csv` |
| `0.2967 ms` vs `0.3505 ms` | Triton takes `15 %` less time (`1.18 ×` as fast) than `torch.softmax` at non-power-of-two `n_cols = 3,000` | `data/lab-4-3-triton/softmax.csv` |
| float32 rounding | Max abs diff of Triton softmax vs `torch.softmax` on `4,096 × 4,096` float32 (the GPU printout was not saved) | Ch 4.3 |
| `4.4506 ms` vs `4.3772 ms` | 70-line Triton FlashAttention (`23.16 TFLOP/s`) within `2 %` in time of PyTorch CUDA SDPA at `T = 4,096` | `data/lab-4-3-triton/attention-bench.csv` |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Wrong softmax probabilities on non-power-of-two widths (e.g. `n_cols = 3,000`) | Padded lanes filled with `other=0.0` instead of `-float("inf")`, adding `exp(0) = 1` to the denominator | Set `BLOCK_SIZE` to the next power of two and pass `mask = col_offsets < n_cols, other=-float("inf")` |
| Kernel fails or spills registers when a single row exceeds tens of thousands of floats | Single-pass row kernel tries to hold the entire row in on-chip SRAM/registers at once | Switch to a chunked / online algorithm (e.g. online softmax) that loops over fixed-size blocks |
| `torch.equal` fails between Triton fp16 output and naive PyTorch fp16 | Tiled fp32 accumulation changes rounding order relative to eager fp16 intermediates | Compare with `torch.allclose` against a float32 reference (Triton FlashAttention matches SDPA to within float16 rounding) |

## Related

- [Operator fusion](operator-fusion.html)
- [Online softmax and FlashAttention](online-softmax-and-flashattention.html)
- [Shared memory and tiling](shared-memory-and-tiling.html)
- [CUDA kernels: grid, block, thread](cuda-kernels-grid-block-thread.html)
- [Ch 4.3 · Triton and FlashAttention](../vol-4/ch-4-3.html)
- [Lab 4.3](../vol-4/lab-4-3.html)
