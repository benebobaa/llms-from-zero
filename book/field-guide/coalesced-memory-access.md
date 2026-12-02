# Coalesced memory access

## What and why

GPU memory fetches aligned **32-byte sectors** (four sectors form one 128-byte cache line), so when the 32 consecutive threads of a warp (`threadIdx.x`) read consecutive 4-byte floats, all 32 loads merge into four sectors. That is **coalesced** access. When consecutive threads jump by a stride `N` floats across rows instead, each row a warp touches needs its own sector and the rest of each fetched sector is wasted, multiplying global memory transactions and stalling the kernel. In Lab 4.2's naive matrix multiply, swapping `x` and `y` so `col` varies with `threadIdx.x` made the exact same arithmetic **4.07 × faster**.

## Diagram

{{diagram ../../vol-4/diagrams/ch-4-2-03.jsx | Coalesced vs strided memory access across a warp: consecutive col hits one cache line, consecutive row strides by N floats}}

## Minimal example

From Ch 4.2 (row-major `C[row * N + col]`, swapping two letters turns strided access into coalesced access):

```cpp
// Strided (202.4 GFLOP/s at N=4096): threadIdx.x steps row -> stride N floats
int row = blockIdx.x * blockDim.x + threadIdx.x;
int col = blockIdx.y * blockDim.y + threadIdx.y;

// Coalesced (823.3 GFLOP/s at N=4096): threadIdx.x steps col -> adjacent floats
int col = blockIdx.x * blockDim.x + threadIdx.x;
int row = blockIdx.y * blockDim.y + threadIdx.y;
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `32` bytes (`128` B line) | Aligned global memory sector size (four sectors = one 128-byte cache line) | Ch 4.2 |
| `202.4` → `823.3 GFLOP/s` | Naive matmul at `N = 4,096` float32: strided (`679.2 ms`) vs coalesced (`166.9 ms`, `4.07 ×`) | `data/lab-4-2-cuda/matmul-kernels.csv` |
| `4,563.4 M` → `1,073.7 M` | `ncu` global load sectors at `N = 2,048` (`4.25 ×` fewer sectors, `4.27 ×` faster) | `data/lab-4-2-cuda/ncu.csv` |
| `8,192` bytes | Stride between lane 0 and lane 1 reading `A[row * N + k]` when `row` uses `threadIdx.x` (`N = 2,048`) | Ch 4.2 |
| `17` vs `4` sectors | Load sectors per warp per `k` in a `16 × 16` block: strided vs coalesced (`131,072` warps × `2,048` × `17` or `4` = `4,563.4 M` / `1,073.7 M`, matching `ncu`) | `data/lab-4-2-cuda/reruns/arithmetic-output.txt` |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Naive matmul runs `4.07 ×` slower (`202.4` vs `823.3 GFLOP/s`) on identical FLOPs | `threadIdx.x` mapped to `row` instead of `col`, causing stride-`N` loads of `A` and stores of `C` | Map the fastest-varying memory index (innermost dimension, `col`) to `threadIdx.x` |
| High L1/TEX pipe pressure (`98.2 %`) with tiny DRAM utilisation (`5.0 %`) and slow runtime (`125.91 ms`) | Uncoalesced warps issue `4.25 ×` too many sector requests (`4,563.4 M` at `N = 2,048`) | Check `l1tex__t_sectors_pipe_lsu_mem_global_op_ld` in `ncu` and transpose layout or tile loads along `tx` |
| Coalesced naive matmul still runs `9 ×` slower than cuBLAS (`823.3` vs `7,504.1 GFLOP/s`) | Coalescing fixes sector waste, but every thread still re-reads `2N` floats from global memory (`0.25 FLOP/byte`) | Add shared-memory tiling (and register tiling via cuBLAS/Triton) to reuse loaded data |

## Related

- [SMs, warps and SIMT](sms-warps-and-simt.html)
- [CUDA kernels: grid, block, thread](cuda-kernels-grid-block-thread.html)
- [Shared memory and tiling](shared-memory-and-tiling.html)
- [Ch 4.2 · Your First CUDA Kernels](../vol-4/ch-4-2.html)
- [Lab 4.2](../vol-4/lab-4-2.html)
