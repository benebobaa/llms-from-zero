# Lab 4.2 · Your First CUDA Kernels

**Goal:** write, compile and benchmark your first CUDA C++ kernels from Python (vector add, strided and coalesced naive matrix multiply, and shared-memory tiled matrix multiply at tile sizes 16 and 32), check each against PyTorch, measure GFLOP/s against cuBLAS, inspect them with Nsight Compute, and break them three ways.

**Time:** about 2.5 hours. **Runs on:** an NVIDIA GPU (the book's numbers come from an RTX 3060; a T4 was not tried for this lab). Kernels are compiled with `torch.utils.cpp_extension.load_inline`, which uses `nvcc` (installed on the book's GPU machine; on Colab or Kaggle check `nvcc --version` first) and `ninja` (`pip install ninja` if missing). Without a CUDA GPU every cell still executes cleanly and prints why the GPU cells were skipped.

**Versions tested:** the book's numbers come from the `ai` machine: NVIDIA GeForce RTX 3060 12 GB (compute capability 8.6, driver 580.178.04), Python 3.12.3, PyTorch 2.15.0+cu132 (CUDA runtime 13.2), `nvcc` 13.0 (V13.0.88), `ninja` 1.13.2, Nsight Compute 2025.3.1, Linux, executed headless on 2026-11-30. The CPU-skip path was also executed headless on an Apple M1 laptop, Python 3.12.10, PyTorch 2.15.0. Not run here: a T4 for this lab (Lab 4.1 was run on one), so Lab 4.2 has no T4 numbers; your GFLOP/s will differ, and the ratios between kernels are what to verify.

{{diagram lab-4-2-01.jsx | What you will build}}

{{notebook notebooks/lab-4-2-cuda.ipynb | Lab 4.2 · Your first CUDA kernels}}

## Steps

The notebook walks through each step with code you compile, run and modify. In outline:

1. **Predict first.** Work out the block count and guard threads for `n = 1,000,003`, predict your vector-add bandwidth against PyTorch, predict whether swapping `x` and `y` in naive matmul matters, compute naive (`0.25`) and tiled (`TILE / 4`) intensities, predict `TILE = 16` vs `32` against an SM's 1,536-thread limit, and estimate how far ahead cuBLAS will stay.
2. **Host vs device copies and `vector_add`.** Measure 64 MiB host-to-device (pageable and pinned) vs GPU-to-GPU copy (`transfers.csv`). Compile `vector_add_kernel` with `load_inline`, check `max_abs_err = 0.0` at `n = 1,000,003` and `2^26`, and sweep block sizes `64` to `1,024` against `torch.add` (`vector-add.csv`).
3. **Four matmul kernels vs cuBLAS.** Compile `naive_strided`, `naive_coalesced`, `tiled_16` and `tiled_32`. Verify correctness against `torch.matmul` (`allow_tf32 = False`) at `N = 300` (not divisible by 16 or 32) and `N = 512` (`correctness.csv`), then sweep `N = 256, 512, 1024, 2048, 4096` (`matmul-kernels.csv`) and plot GFLOP/s vs `N`.
4. **Warp divergence and optional `ncu` profiling.** Measure intra-warp divergence (`threadIdx.x & 1` vs `blockIdx.x & 1`, `divergence.csv`). If `ncu` and GPU performance counters are available, profile all five matmul kernels at `N = 2,048` (`ncu.csv`) to read DRAM bytes, global load sectors, L1/shared %, FMA active % and achieved occupancy.
5. **Break three kernels** in the failure playground: missing bounds check, missing `__syncthreads()`, and launching with too many threads per block.

## Checkpoint

On the book's RTX 3060 your run prints these lines (your exact GFLOP/s will differ on another GPU; the *relations* below must hold on any NVIDIA GPU):

```text
CHECKPOINT
vector_add 2^26 (t=256): 336.0 GB/s vs torch 336.0 GB/s (err=0.0e+00)
correctness n=300 naive_strided   : max_abs_err=5.341e-05
correctness n=300 naive_coalesced : max_abs_err=5.341e-05
correctness n=300 tiled_16        : max_abs_err=5.341e-05
correctness n=300 tiled_32        : max_abs_err=5.341e-05
matmul N=2048: strided 198.4 | coalesced 834.5 | tiled16 1108.1 | tiled32 990.8 | cublas 7446.4 GFLOP/s
matmul N=4096: strided 202.4 | coalesced 823.3 | tiled16 1099.6 | tiled32 993.3 | cublas 7504.1 GFLOP/s
divergence slowdown (even/odd lane vs block): 1.71x
```

You are done with the build and measurement part when:

- `vector_add` matches `a + b` with `max_abs_err = 0.0` (including on `n = 1,000,003`) and hits virtually the same GB/s as `torch.add`;
- all four matmul kernels pass the non-multiple `N = 300` check with small float32 rounding error (`< 1e-2`);
- `naive_coalesced` is several times faster than `naive_strided` (4.07 × on the 3060 at `N = 4,096`);
- `tiled_16` beats `naive_coalesced`, and `cublas` stays several times faster than both;
- splitting a branch across even/odd lanes inside a warp slows down identical arithmetic by close to 2 ×.

**Printed by the book's GPU run but not saved to a file.** In playground 7b the five runs printed different wrong `max_abs_err` values between `5.52` and `8.47`; no file under `data/` holds them, so the chapter only says that they differ on every run. Compare your run with that relation, not the digits.

## Explore

The notebook's Explore table has six knobs: `vector_add` block size (including `threads = 32`), adding `TILE = 8` alongside `16` and `32`, non-power-of-two matrix sizes (`N = 1,000` and `2,000`), changing `naive_coalesced` from `dim3(16, 16)` to `dim3(32, 32)`, padding shared memory (`As[TILE][TILE + 1]`) for bank conflicts, and replacing `(threadIdx.x & 1) == 0` with `threadIdx.x < 128` in the divergence kernel. For each, write one sentence: *what changed, and why*.

## Failure playground

| | Break | Symptom you will see | What you learn |
| --- | --- | --- | --- |
| 7a | delete `if (i < n)` from `vector_add_kernel` | for `n = 200` and `256` threads, no error yet 56 sentinel floats past `n` are silently overwritten; with more blocks, `CUDA error: an illegal memory access was encountered` | why every CUDA kernel needs a bounds check, and why silent corruption is more dangerous than an immediate crash |
| 7b | delete the second `__syncthreads()` in `matmul_tiled_kernel<32>` | no error, `out[0, 0]` can even look exact, yet `max_abs_err` jumps to a different wrong value on every run of the same inputs | why *both* barriers are required around a shared-memory tile loop, and what a warp race looks like |
| 7c | launch `vector_add` with `threads = 2048` (above the 1,024 limit) | without a launch check, returns all zeros silently (the notebook's unchecked wrapper allocates its output with `zeros_like`); with `C10_CUDA_KERNEL_LAUNCH_CHECK()`, raises a CUDA error for the invalid launch configuration (the exact wording was not saved) | hardware block-size limits, and why every launcher must call `cudaGetLastError()` right after `<<<...>>>` |

Diagnose each failure in writing before fixing it: symptom, cause, evidence, fix. Review 4.2 has hints.
