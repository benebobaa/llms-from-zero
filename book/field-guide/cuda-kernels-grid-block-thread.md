# CUDA kernels: grid, block, thread

## What and why

A CUDA kernel writes the work of a single thread and launches millions of copies across a **grid** of independent **thread blocks**, replacing a sequential CPU loop with hardware parallelism. Each thread computes its own coordinates from `blockIdx`, `blockDim`, and `threadIdx`; threads in one block share an SM, `__shared__` memory, and `__syncthreads()`, while blocks run in any order. Because the CPU (host) and GPU (device) have separate memories separated by a slow PCIe bus, you copy inputs to VRAM once, launch kernels asynchronously with `<<<blocks, threads>>>`, guard non-multiple sizes with `if (i < n)`, and check every launch for errors.

## Diagram

{{diagram ../../vol-4/diagrams/ch-4-2-02.jsx | Mapping a 2D grid of thread blocks onto an N × N output matrix with blockIdx, blockDim and threadIdx}}

## Minimal example

From Ch 4.2 (`vector_add_kernel` and its host launch):

```cpp
__global__ void vector_add_kernel(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}
// blocks = (n + threads - 1) / threads;
// vector_add_kernel<<<blocks, threads>>>(a_ptr, b_ptr, c_ptr, n);
// C10_CUDA_KERNEL_LAUNCH_CHECK();
```

For `n = 1,000,003` and `threads = 256`, this launches `3,907` blocks (`1,000,192` threads); the extra `189` threads exit at `if (i < n)`.

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `1,024` | Hardware limit on threads per block (`max_threads_per_block`) | Ch 4.2 |
| `336.0 GB/s` | Five-line CUDA `vector_add` (`256` threads/block, `n = 2^26`), tying `torch.add` (`336.0 GB/s`) | `data/lab-4-2-cuda/vector-add.csv` |
| `15.62` / `26.02` vs `322.84 GB/s` | 64 MiB copy: host pageable / pinned → GPU vs GPU → GPU (the same 64 MiB takes `10×` / `6×` less time on device; the clone is credited read plus write) | `data/lab-4-2-cuda/transfers.csv` |
| `5.73 µs` / `13.20 µs` | Launch cost of one tiny GPU op back to back vs round trip with `synchronize` (an earlier run measured `4.4`, `4.1`, `9.6` and `4.1 µs` back to back: read it as "about `5 µs`", mostly Python and driver time) | `data/lab-4-1-roofline/launch.csv` |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| `56` sentinel floats silently overwritten (`n = 200`, `256` threads), or delayed `illegal memory access` | Missing `if (i < n)` bounds check lets tail threads write past the buffer | Guard every memory access with `if (i < n)`; debug with `compute-sanitizer` and `CUDA_LAUNCH_BLOCKING=1` |
| Kernel returns all zeros with no exception when launched with `threads = 2048` | Illegal launch config (`> 1,024` threads/block) fails silently on async launch | Call `C10_CUDA_KERNEL_LAUNCH_CHECK()` (`cudaGetLastError()`) right after `<<<...>>>` |
| GPU step spends most of its time copying data instead of computing | Moving tensors back and forth across PCIe (`15.62 GB/s` pageable) every step | Allocate and keep intermediates in VRAM; use `.pin_memory()` for unavoidable host transfers |

## Related

- [SMs, warps and SIMT](sms-warps-and-simt.html)
- [Coalesced memory access](coalesced-memory-access.html)
- [Shared memory and tiling](shared-memory-and-tiling.html)
- [Timing GPU code](timing-gpu-code.html)
- [Ch 4.2 · Your First CUDA Kernels](../vol-4/ch-4-2.html)
- [Lab 4.2](../vol-4/lab-4-2.html)
