# SMs, warps and SIMT

## What and why

A GPU trades a CPU's big caches and branch predictors for thousands of simple lanes grouped into streaming multiprocessors (SMs) that hide memory latency by keeping tens of thousands of threads in flight. Each SM schedules threads in groups of `32` called **warps** under **SIMT** (*single instruction, multiple threads*): all 32 lanes execute the same instruction at once on different data. When a warp stalls on a VRAM read, the SM switches immediately to another ready warp. Keeping enough warps resident (**occupancy**) hides latency, though high occupancy alone does not beat better register reuse.

## Diagram

{{diagram ../../vol-4/diagrams/ch-4-1-03.jsx | From the chip to one SM to one warp of 32 threads, with the RTX 3060's counts}}

## Minimal example

Worked RTX 3060 hardware and occupancy check from Ch 4.1 and Ch 4.2 (`1,536` max resident threads per SM):

```python
props = torch.cuda.get_device_properties(0)
# RTX 3060: 28 SMs x 128 FP32 lanes = 3,584 lanes
# Resident capacity: 28 SMs x 1,536 threads = 43,008 threads (48 warps/SM)
# 256 threads/block -> 1,536 // 256 = 6 blocks/SM -> 100 % occupancy
# 1,024 threads/block -> 1,536 // 1,024 = 1 block/SM -> 66.7 % occupancy
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `28` SMs / `3,584` lanes | RTX 3060 SM count and total FP32 lanes (`128` lanes per SM) | Ch 4.1 |
| `32` threads / `48` warps | Warp size and max resident warps per SM (`1,536` threads/SM, `43,008` chip-wide) | Ch 4.1 |
| `65,536` (`256 KB`) | 32-bit registers per SM on the RTX 3060 | Ch 4.1 |
| `1.71 ×` slower | Intra-warp divergence (`threadIdx.x & 1`, `0.353 ms`) vs block-aligned (`blockIdx.x & 1`, `0.206 ms`) | `data/lab-4-2-cuda/divergence.csv` |
| `31.5 %` vs `99.5 %` | `ncu` achieved occupancy of cuBLAS (`2.96 ms`) vs `tiled_16` (`22.34 ms`) at `N = 2,048` | `data/lab-4-2-cuda/ncu.csv` |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Identical arithmetic runs `1.71 ×` slower (`0.353 ms` vs `0.206 ms`) | Branch splits threads inside a 32-thread warp (`threadIdx.x & 1`); warp serialises both paths | Align branches to warp or block boundaries (`blockIdx.x`) or replace branches with branchless maths |
| `tiled_32` (`993.3 GFLOP/s`) runs slower than `tiled_16` (`1,099.6 GFLOP/s`) despite halving global loads | `1,024` threads/block leaves only `1` block per SM (`66.6 %` occupancy), probably reducing latency hiding (consistent with the data, not isolated) | Pick block sizes that divide `1,536` evenly (`128`, `256`, or `512` threads/block) |
| Small GPU job (`n = 128` matmul) loses to a CPU when each call waits with `synchronize` (`175 GFLOP/s`, `24 µs`, against the CPU's `266 GFLOP/s`, `16 µs`); issued back to back it takes `9.4 µs` (`446 GFLOP/s`) | Too few blocks to fill `28` SMs, plus ~`5 µs` kernel launch overhead and the `synchronize` round trip | Batch small operations into larger kernels, avoid a `synchronize` per call, or keep tiny jobs on CPU |

## Related

- [CUDA kernels: grid, block, thread](cuda-kernels-grid-block-thread.html)
- [Shared memory and tiling](shared-memory-and-tiling.html)
- [Coalesced memory access](coalesced-memory-access.html)
- [Arithmetic intensity and the roofline](arithmetic-intensity-and-the-roofline.html)
- [Ch 4.1 · Why GPUs: Compute, Memory and the Roofline](../vol-4/ch-4-1.html)
- [Lab 4.1](../vol-4/lab-4-1.html)
