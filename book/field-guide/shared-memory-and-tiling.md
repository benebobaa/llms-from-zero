# Shared memory and tiling

## What and why

Naive matrix multiplication reads an entire row of `A` and column of `B` from global memory for every output element (`0.25 FLOP/byte`), saturating memory pipes while the FP32 lanes sit idle. **Tiling** breaks `A` and `B` into `TILE × TILE` squares loaded collaboratively by each thread block into fast on-chip `__shared__` memory (up to `100 KB` per SM on the RTX 3060), reusing each float `TILE` times before moving to the next square. That raises global arithmetic intensity from `0.25` to `TILE / 4` FLOP/byte (`4.0` at `TILE = 16`). Production GEMMs (cuBLAS) add a second tiling level in registers so each thread computes many outputs (`64` per thread in the profiled `128 × 64` kernel) instead of one.

## Diagram

{{diagram ../../vol-4/diagrams/ch-4-2-05.jsx | Tiled matrix multiply: each block loads TILE × TILE squares into __shared__ memory with two __syncthreads() barriers}}

## Minimal example

From Ch 4.2 (`matmul_tiled_kernel<TILE>` inner tile loop):

```cpp
for (int t = 0; t < num_tiles; ++t) {
    int a_col = t * TILE + tx, b_row = t * TILE + ty;
    As[ty][tx] = (row < N && a_col < N) ? A[row * N + a_col] : 0.0f;
    Bs[ty][tx] = (b_row < N && col < N) ? B[b_row * N + col] : 0.0f;
    __syncthreads();
    for (int k = 0; k < TILE; ++k) acc += As[ty][k] * Bs[k][tx];
    __syncthreads();
}
```

At `N = 4,096`, `tiled_16` reaches `1,099.6 GFLOP/s` (`5.43 ×` over strided naive) and cuts global load sectors `8.1 ×` at `N = 2,048` (`1,073.7 M → 132.6 M`).

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `100 KB` / SM (`~6.4 TB/s`) | Max programmer-managed shared memory per SM and theoretical chip bandwidth on RTX 3060 | Ch 4.1 |
| `0.25` → `4.0` → `8.0 FLOP/byte` | Requested global arithmetic intensity: naive vs `TILE = 16` vs `TILE = 32` (`TILE / 4`). Measured load sectors drop only `8.1×` (naive coalesced to `tiled_16`), because the coalesced kernel already shares each `A` value across a half-warp | Ch 4.2 |
| `1,099.6` vs `7,504.1 GFLOP/s` | `tiled_16` (`125.0 ms`) vs cuBLAS (`18.3 ms`) at `N = 4,096` float32 (`allow_tf32 = False`) | `data/lab-4-2-cuda/matmul-kernels.csv` |
| `97.6 %` vs `10.7 %` | `tiled_16` `ncu` L1/shared pipe utilisation vs FMA-pipe active cycles (`N = 2,048`; not a FLOP utilisation, which is `8.6 %` of peak at `N = 4,096`) | `data/lab-4-2-cuda/ncu.csv` |
| `63.8 %` FMA-pipe (`0.194 GB`) | cuBLAS `ampere_sgemm_128x64_nn` (`64` register outputs/thread, vs `2.226 GB` DRAM in `tiled_16`; the `11×` DRAM drop is better explained by the larger output tile per block plus L2 reuse; an estimate from tile geometry, not verified with `ncu`) | `data/lab-4-2-cuda/ncu.csv` |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Non-deterministic wrong output (`max_abs_err` differs on every run of the same inputs; `out[0, 0]` can look right) | Missing second `__syncthreads()`; fast warps overwrite `As`/`Bs` with tile `t + 1` while slow warps read tile `t` | Place `__syncthreads()` both after loading tiles and after the inner `k` multiply-add loop |
| `tiled_16` stalls at `14.7 %` of cuBLAS despite low DRAM traffic (`28.7 %`) | Computing `1` output/thread issues `2` shared-memory loads per FMA, saturating `l1tex` at `97.6 %` | Use cuBLAS/CUTLASS for GEMMs, or register-tile multiple outputs per thread (`64` per thread in cuBLAS's `128 × 64` kernel) |
| Wrong answers on matrices whose `N` is not a multiple of `TILE` (e.g. `N = 300`) | Out-of-bounds tile lanes read garbage instead of zero, polluting the inner dot product | Zero-pad out-of-bounds loads (`(row < N && a_col < N) ? A[...] : 0.0f`) and guard the store to `C` |

## Related

- [CUDA kernels: grid, block, thread](cuda-kernels-grid-block-thread.html)
- [Coalesced memory access](coalesced-memory-access.html)
- [Online softmax and FlashAttention](online-softmax-and-flashattention.html)
- [The memory hierarchy (SRAM, GDDR, HBM)](the-memory-hierarchy-sram-gddr-hbm.html)
- [Ch 4.2 · Your First CUDA Kernels](../vol-4/ch-4-2.html)
- [Lab 4.2](../vol-4/lab-4-2.html)
