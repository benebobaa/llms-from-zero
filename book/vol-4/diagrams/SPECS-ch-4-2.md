# Diagram specs: Ch 4.2 and Lab 4.2

The illustrator draws only what is written here. Every number comes from `book/vol-4/ch-4-2.md`, `lab-4-2.md`, or
`data/lab-4-2-cuda/*.csv` (executed on the RTX 3060, 2026-11-30), plus Ch 4.1's `data/lab-4-1-roofline/specs.csv`.
House style as `book/vol-1/diagrams/ch-1-3-*.jsx` and `SPECS-ch-4-1.md`: one `<svg viewBox="0 0 760 H">`,
`var(--cds-*)` colours only, series told apart by tone, marker, dash and direct labels (never colour alone),
a plain-text `aria-label` / `<title>` stating each diagram's one point. Chart diagrams read a `*.props.json`
generated from the CSV by `data/make-props.py` (never typed by hand).

Fixed numbers (from Lab 4.2 CSVs and Ch 4.1 `specs.csv`): RTX 3060, 28 SMs, warp 32, max 1,024 threads/block,
max 1,536 threads/SM (48 warps), 128 KB L1/shared per SM (up to 100 KB shared), 2.25 MiB L2, 336.2 GB/s sustained VRAM;
transfers (64 MiB): H2D pageable 15.62 GB/s, H2D pinned 26.02 GB/s, D2D copy 322.84 GB/s;
vector add (`2^26` floats): custom CUDA (`t=256`) 336.0 GB/s = `torch.add` 336.0 GB/s (`err = 0.0`);
matmul at `N = 4,096` (float32, `allow_tf32 = False`): `naive_strided` 202.4, `naive_coalesced` 823.3 (4.07 x),
`tiled_16` 1,099.6 (5.43 x), `tiled_32` 993.3 (4.91 x), `cublas` 7,504.1 GFLOP/s (37.08 x);
`ncu` at `N = 2,048`: global load sectors 4,563.4 M / 1,073.7 M / 132.6 M / 67.1 M / 24.7 M; DRAM read 2.199 / 2.186 / 2.226 / 1.127 / 0.194 GB;
occupancy 99.6 / 99.5 / 99.5 / 66.6 / 31.5 %; FMA active 4.5 / 19.3 / 10.7 / 8.0 / 63.8 %;
warp divergence (`2^22` floats): 0.206 ms aligned vs 0.353 ms even/odd lane (1.71 x slower).

## ch-4-2-01 · Ch 4.2 at a glance (concept map)
Point: writing a CUDA kernel is ten lines; making matmul fast is a memory-access climb from 202 to 7,504 GFLOP/s.
Top bar: Host (CPU RAM) --"PCIe: 15.6–26.0 GB/s"--> Device (GPU VRAM, 336 GB/s) with a launch arrow `<<<grid, block>>>`.
Middle: four step cards connected left to right by arrows showing the climb at `N = 4,096` float32:
1 **Vector add** (1D grid + `if (i < n)`): `336.0 GB/s = torch.add` ("memory-bound: 5 lines is enough")
2 **Naive matmul** (strided → coalesced): `202.4 → 823.3 GFLOP/s (4.07 x)` ("swap x and y so warps read adjacent floats")
3 **Tiled matmul** (`__shared__` + 2× `__syncthreads()`): `1,099.6 GFLOP/s (5.43 x)` ("reuse each float 16x; 32x32 drops occupancy to 66.6 %")
4 **cuBLAS** (`ampere_sgemm_128x64_nn`): `7,504.1 GFLOP/s (37.1 x)` ("64 outputs per thread in registers; FMA 63.8 %").
Bottom strip: tags "part 1 ... part 5" and two small callout badges: "warp divergence: 1.71 x slower" · "Ch 4.3: Triton automates this".

## ch-4-2-02 · Grid, block and thread mapping onto a matrix
Point: `blockIdx`, `blockDim` and `threadIdx` map a 2D grid of blocks onto every entry `C[row, col]`, with out-of-bounds threads masked off.
Left panel (grid view): an `N x N` matrix `C` overlaid by a 2D grid of square blocks (draw 3 x 3 blocks covering an `N` slightly smaller than `3 * TILE`, with a shaded overhang strip on the right and bottom labelled "guard threads: `row >= N` or `col >= N` skipped").
Highlight block `(blockIdx.x = 1, blockIdx.y = 1)` and zoom out to the right panel (block view): a `TILE x TILE` grid of threads (schematic `4 x 4` squares labelled `TILE = 16 -> 256 threads/block`).
Highlight one cell `(threadIdx.x = 2, threadIdx.y = 1)` with two formulas pointing to it:
`col = blockIdx.x * blockDim.x + threadIdx.x` (horizontal axis, varies fastest inside a warp)
`row = blockIdx.y * blockDim.y + threadIdx.y` (vertical axis)
`flat index = row * N + col` (row-major).
Footer strip: 1D vector-add formula `i = blockIdx.x * blockDim.x + threadIdx.x` with worked example `n = 1,000,003`, `blockDim.x = 256` → `3,907 blocks`, `189 guard threads`.

## ch-4-2-03 · Coalesced vs strided memory access across a warp
Point: consecutive `threadIdx.x` lanes reading adjacent floats collapse into one cache line; reading down a column jumps by stride `N` and multiplies memory sectors by 4.25x.
Two stacked panels (top = **Strided**, bottom = **Coalesced**), both showing a row of warp threads (`tx = 0, 1, 2, 3 ... 31`) above a horizontal strip of row-major global memory subdivided into 32-byte cache sectors (8 floats each, alternating light/dark borders).
- **Top panel — Strided (`row` on `threadIdx.x`):** arrows from `tx = 0, 1, 2, 3` fan out to widely separated cells `A[0, k]`, `A[1, k]`, `A[2, k]`, `A[3, k]` spaced by `stride = N floats (4N bytes)`, each landing in a *different* 32-byte sector (shaded wasted floats around each hit). Badge: `N = 2,048 (ncu): 4,563.4 M global load sectors · N = 4,096: 202.4 GFLOP/s`.
- **Bottom panel — Coalesced (`col` on `threadIdx.x`):** arrows from `tx = 0, 1, 2, 3 ...` drop straight down into adjacent floats `B[k, 0..31]` packed cleanly into contiguous 32-byte sectors (four sectors = one 128-byte cache line), plus a small side note "`A[row, k]` is the same address for all lanes (broadcast)". Badge: `N = 2,048 (ncu): 1,073.7 M sectors (4.25 x fewer) · N = 4,096: 823.3 GFLOP/s (4.07 x faster)`.

## ch-4-2-04 · Naive matrix multiply memory reads
Point: one thread rereads an entire row of `A` and an entire column of `B` from global memory, giving 0.25 FLOP/byte instead of `N / 6`.
Standard three-matrix layout `A × B = C` (`N × N` squares).
- In `C`, highlight one single cell `(row, col)` (and a faint neighbouring cell `(row, col + 1)` to show two threads reading the same row of `A` again).
- In `A`, highlight the full horizontal strip `row` (length `N`, `4N` bytes) with an arrow to `C[row, col]`.
- In `B`, highlight the full vertical strip `col` (length `N`, `4N` bytes) with an arrow to `C[row, col]`.
Right-hand calculation box:
- Per thread: `2N` FLOPs on `8N` bytes read → **`0.25 FLOP/byte`** (vs RTX 3060 spec ridge `35.4`, ideal `N / 6 = 682.7` at `N = 4,096`).
- Whole matrix at `N = 4,096`: `550 GB` of float load instructions for `0.20 GB` of matrices (`2,700 x` redundant requests).
- What hardware caches actually did (`ncu`, `N = 2,048`): `2.186 GB` DRAM read (21.4 % peak), **L1 cache pipe pegged at 98.7 %**.

## ch-4-2-05 · Tiled matrix multiply with shared memory
Point: each `TILE × TILE` block loads small squares of `A` and `B` once into on-chip `__shared__` memory and reuses every float `TILE` times, bracketed by two `__syncthreads()` barriers.
Left side: `A × B = C` (`N × N` matrices). In `C`, highlight one `TILE × TILE` output block. In `A`, show a horizontal band of tiles `t = 0, 1, 2, ...` with tile `t` highlighted and a rightward arrow "slide across `k`". In `B`, show a vertical band of tiles `t = 0, 1, 2, ...` with tile `t` highlighted and a downward arrow "slide down `k`".
Middle/right: zoom box labelled **On-chip `__shared__` memory (per SM: up to 100 KB)** containing two small squares `As[TILE][TILE]` and `Bs[TILE][TILE]`, connected by a four-step vertical loop flow:
1. **Load tile `t`** from global memory into `As`, `Bs` (coalesced; 1 float of `A` and 1 of `B` per thread).
2. **`__syncthreads()` #1** — wait until all threads finish writing `As`, `Bs`.
3. **Multiply from shared memory** (`for k = 0..TILE-1: acc += As[ty][k] * Bs[k][tx]`; each float reused `TILE` times).
4. **`__syncthreads()` #2** — wait until all threads finish reading before tile `t + 1` overwrites `As`, `Bs` (callout: "delete this → race condition, playground 7b").
Bottom formula strip: `I_tiled = 2 * TILE^3 / (8 * TILE^2) = TILE / 4 FLOP/byte` → `4.0` (`TILE = 16`, 16× fewer global loads) and `8.0` (`TILE = 32`, 32× fewer), plus small note from `ncu`: `tiled_16` still pegs L1/shared at `97.6 %` (2 shared loads per 1 FMA); cuBLAS tiles into registers (64 outputs/thread) to reach `63.8 %` FMA.

## ch-4-2-06 · CHART: achieved GFLOP/s of naive, tiled and cuBLAS matmul
Reads `data/lab-4-2-cuda/matmul-kernels.csv` (cols `machine, kernel, n, ms, gflops, max_abs_err`).
X axis: matrix size `N` (`256, 512, 1024, 2048, 4096`, log2 spacing with explicit ticks `256, 512, 1,024, 2,048, 4,096`).
Y axis: achieved GFLOP/s (linear `0` to `8,000`, or log scale? Use **linear** `0` to `8,000` with a small inset or direct end labels so the massive gap to cuBLAS hits visually, OR log y `100` to `10,000` so the 4.07× coalescing jump and 1.34× tiling jump are clearly separated! Recommend **log y (`100` to `10,000`)** with horizontal gridlines at `200, 500, 1,000, 2,000, 5,000, 10,000`, because on linear 0..8000 the bottom four curves `202 / 823 / 993 / 1100` squash into the bottom 15 % of the plot; on log y every step of the ladder — 4.07× coalescing, 1.34× tiling, -10 % occupancy drop on `tiled_32`, and 6.8× register-tiling jump to cuBLAS — is legible at a glance!).
Five series with distinct line style, marker and direct right-hand labels at `N = 4,096`:
- `cublas` (solid dark, diamonds): ends at **7,504.1 GFLOP/s** (`37.1 x`)
- `tiled_16` (solid, filled circles): ends at **1,099.6 GFLOP/s** (`5.43 x`)
- `tiled_32` (dashed, triangles): ends at **993.3 GFLOP/s** (`4.91 x`; callout "66.6 % occ.")
- `naive_coalesced` (dash-dot, squares): ends at **823.3 GFLOP/s** (`4.07 x`)
- `naive_strided` (dotted, crosses): ends at **202.4 GFLOP/s** (`1.00 x`)
Bracket annotations between right-side endpoints: `4.07 x (coalescing)` between `naive_strided` and `naive_coalesced`; `6.8 x (register tiling + vector loads)` between `tiled_16` and `cublas`.
Footnote: "RTX 3060, float32 (`allow_tf32 = False`), median of 5–7 CUDA-event loops; Lab 4.2".

## lab-4-2-01 · What you will build
Pipeline of four boxes left to right, each with a real badge from Lab 4.2's RTX 3060 run:
1 **Transfers & `vector_add`** (H2D 15.6–26.0 vs D2D 322.8 GB/s; 5-line CUDA kernel = `336.0 GB/s = torch.add`, `err = 0.0`)
2 **Naive matmul** (`strided` vs `coalesced`: swap `x` and `y` → `202.4 → 823.3 GFLOP/s` at `N = 4,096`)
3 **Tiled matmul (`__shared__`)** (`TILE = 16`: `1,099.6`, `TILE = 32`: `993.3` vs cuBLAS `7,504.1 GFLOP/s`; checked at `N = 300`, `err = 5.3e-5`)
4 **Divergence & `ncu` profile** (even/odd lane divergence `1.71 x` slower; `ncu` global load sectors `4,563 M → 24.7 M`, occupancy `99.5 % → 66.6 % → 31.5 %`).
Under the pipeline, a band with the three failure playgrounds:
- **7a** "no bounds check: 56/56 sentinel slots overwritten silently, then `illegal memory access`"
- **7b** "missing 2nd `__syncthreads()`: 5 runs → 5 different wrong answers (`5.52` to `8.47`)"
- **7c** "`threads = 2048`: silent zeros unchecked, `CUDA error: invalid argument` checked".
Footer: "Runs on: Kaggle / Colab T4 or any NVIDIA GPU (`load_inline` + `nvcc` + `ninja`); CPU skips GPU cells cleanly".
