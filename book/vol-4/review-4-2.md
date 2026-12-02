# Review 4.2 · Your First CUDA Kernels

Answer in writing, in your own words. Hints are below each question; answers are in the Instructor Companion, not here. Questions marked **(lab)** need your Lab 4.2 notebook.

## Questions

**1. Trace.** You launch `vector_add_kernel` on an array of length `n = 10,000` with `threads = 256` per block. (a) How many blocks does `(n + threads - 1) / threads` launch? (b) What global index `i` does thread `threadIdx.x = 7` in block `blockIdx.x = 39` compute? (c) How many threads in the entire grid fail the `if (i < n)` check, and which block are they in?

> Hint: compute `39 * 256` first, then compare `40 * 256` with `10,000`.

**2. Concept.** Your five-line `vector_add_kernel` matched PyTorch's `torch.add` at 336.0 GB/s, while your tiled matrix multiply reached only 14.7 % of cuBLAS at `N = 4,096`. Using the roofline from Ch 4.1, explain why a five-line kernel can match NVIDIA's library for vector add and fail by almost 7 × for matrix multiply.

> Hint: compare the arithmetic intensity of vector add (`0.083 FLOP/byte`) with the 3060's ridge point (`35.4` spec / `28.2` measured), then check what `ncu` showed was pegged at 97.6 % in `tiled_16`.

**3. Read this diagram.** Look at the coalesced vs strided diagram (`ch-4-2-03`) and the measured matmul chart (`ch-4-2-06`). (a) When a 32-thread warp reads `A[row * N + k]` with `row` assigned to `threadIdx.x` (`N = 2,048`), how many bytes apart are the addresses read by lane 0 and lane 1? (b) When `col` is assigned to `threadIdx.x` instead, what happens to the reads of `A[row * N + k]` and `B[k * N + col]` across the warp? (c) In `ch-4-2-06`, what speed-up did that two-character swap produce at `N = 4,096`?

> Hint: a float32 is 4 bytes. Check which index changes across consecutive `threadIdx.x` lanes in each version, and read `naive_strided` vs `naive_coalesced` at `N = 4,096`.

**4. Trace.** In a `16 × 16` tiled float32 matrix multiply (`N = 1,024`), (a) how many bytes of `__shared__` memory does one block allocate for `As` and `Bs` combined? (b) How many tile phases `num_tiles` does the loop run? (c) Across the whole block, how many bytes are loaded from global memory per tile phase, how many FLOPs are performed on those tiles, and what is the resulting arithmetic intensity? (d) What happens to that intensity if you double `TILE` from `16` to `32`?

> Hint: one `TILE × TILE` float32 tile is `4 * TILE^2` bytes, and each phase loads *two* tiles (`As` and `Bs`) to perform `2 * TILE^3` FLOPs across the block.

**5. Concept.** In Lab 4.2, `tiled_32` cut DRAM reads in half (`2.226 GB` → `1.127 GB`) and global load sectors in half (`132.6 M` → `67.1 M`) relative to `tiled_16`, yet ran *slower* at every size (`993.3` vs `1,099.6` GFLOP/s at `N = 4,096`). Meanwhile, cuBLAS ran at only `31.5 %` occupancy and beat both by ~7 ×. Reconcile those two facts, and say whether occupancy alone is proved to be the cause.

> Hint: divide the RTX 3060's `1,536` max threads per SM by `256` (`16 × 16`) and by `1,024` (`32 × 32`). Then look at how many outputs each thread computes in `ampere_sgemm_128x64_nn` (a `128 × 64` tile with `128` threads) and what that does to shared-memory loads per FMA.

**6. Debug (lab).** In failure playground 7a, running `vadd_no_bounds` on `n = 200` with `256` threads raised no error at all, while launching 100,000 blocks raised `CUDA error: an illegal memory access was encountered`. Explain why the first call did not crash, why the second did, and which of the two is harder to diagnose in a real training run.

> Hint: ask where threads `200..255` wrote inside the 256-float allocation versus where threads past `1,000` wrote when 25.6 million threads launched on a 1,000-float buffer.

**7. Debug (lab).** In failure playground 7b, the first `__syncthreads()` was still in place and only the *second* `__syncthreads()` was removed. Why did `max_abs_err` change on every single run, and why was `out[0, 0]` able to match `ref[0, 0]` while other entries were badly wrong?

> Hint: a `32 × 32` block has 32 warps scheduled independently by the SM. Trace what happens when warp 0 finishes its `k = 0..31` loop and immediately loads tile `t + 1` into `As` and `Bs` while warp 31 is still multiplying tile `t`.

**8. Debug & design (lab).** In failure playground 7c, launching `vector_add` with `threads = 2048` returned all zeros silently when `C10_CUDA_KERNEL_LAUNCH_CHECK()` was omitted, and raised a CUDA error about the launch configuration when it was included. (a) Why did CUDA reject `2048` threads? (b) Why did the unchecked call return zeros without crashing? (c) A teammate wants to hand-write a faster CUDA `torch.matmul` replacement for your LLM's linear layers, plus a fused `RMSNorm + residual add` kernel. Which one should they write themselves (or in Triton, Ch 4.3), and which should they leave to cuBLAS?

> Hint: check `max_threads_per_block` from cell 1 of Lab 4.2, and check how `c` was allocated in `vadd_launch_unchecked`. For (c), compare the roofline of a matrix multiply against a memory-bound elementwise/reduction chain.

## Checkable lab outputs

Compare these with your notebook before you move on (the book's RTX 3060 values; your GPU's exact GFLOP/s will differ, so check the relations):

- 64 MiB transfers: host-to-device `15.62 GB/s` pageable / `26.02 GB/s` pinned, vs `322.84 GB/s` GPU-to-GPU copy (the same 64 MiB takes `10 ×` and `6 ×` less time on the device; the GB/s ratio of 13 to 21 counts read plus write for the copy)
- `vector_add` on `n = 1,000,003` (`3,907` blocks × 256 threads, `189` guard threads): `max_abs_err = 0.0`
- `vector_add` on `2^26` floats (`threads = 256`): `336.0 GB/s`, matching `torch.add` (`336.0 GB/s`)
- correctness at `N = 300` (non-multiple of 16 and 32): all four matmul kernels `max_abs_err = 5.341e-05`
- matmul at `N = 4,096` (float32, `allow_tf32 = False`): `naive_strided 202.4`, `naive_coalesced 823.3` (`4.07 ×`), `tiled_16 1,099.6` (`5.43 ×`), `tiled_32 993.3`, `cublas 7,504.1` GFLOP/s (`37.08 ×`)
- warp divergence (`2^22` floats, 256-step loop): `0.206 ms` block-aligned vs `0.353 ms` even/odd lane (`1.71 ×` slower)
- `ncu` at `N = 2,048` (optional): global load sectors drop `4,563.4 M → 1,073.7 M → 132.6 M → 67.1 M → 24.7 M`; occupancy `99.5 %` (`tiled_16`) vs `66.6 %` (`tiled_32`) vs `31.5 %` (`cublas`); FMA-pipe active `10.7 %` (`tiled_16`) vs `63.8 %` (`cublas`; a relative hint, not a FLOP utilisation)
- playgrounds: 7a overwrites `56 / 56` sentinel slots silently (the 56 slots past `n = 200` in a 256-float buffer) and raises a CUDA illegal-memory-access error in the subprocess; 7b prints five different wrong `max_abs_err` values; 7c returns `[0.0, ...]` unchecked and raises a launch-configuration error checked (the exact error texts and 7b values were not saved)
