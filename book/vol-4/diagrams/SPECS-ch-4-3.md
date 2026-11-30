# Diagram specs: Ch 4.3 and Lab 4.3

The illustrator draws only what is written here. Every number comes from `book/vol-4/ch-4-3.md`, `lab-4-3.md`, or
`data/lab-4-3-triton/*.csv` (executed on the RTX 3060, 2026-11-30). House style as `book/vol-4/diagrams/ch-4-1-*.jsx`:
one `<svg viewBox="0 0 760 H">`, `var(--cds-*)` colours only, series told apart by tone, marker, dash and direct labels
(never colour alone), a plain-text `aria-label` / `<title>` stating each diagram's one point. Chart diagrams read a
`*.props.json` generated from the CSV by `data/make-props.py` (never typed by hand).

Fixed numbers (from `data/lab-4-3-triton/*.csv` and Ch 4.1's `specs.csv`/`bandwidth.csv`/`matmul.csv`):
RTX 3060 measured memory ceiling `336.2 GB/s`; measured float16 matmul ceiling `26.99 TFLOP/s` (`26,993 GFLOP/s`);
measured float16 ridge `80.3 FLOP/byte`; SM shared memory up to `100 KB` (`102,400 B`), registers `256 KB` per SM, L2 `2.25 MiB`.
Attention benchmark config: `B = 4, H = 12, d = 64` (GPT-2 small head geometry), `float16`, `is_causal = True`.

## ch-4-3-01 · Ch 4.3 at a glance (concept map)
Point: Triton fuses memory-bound ops at the block level, online softmax removes the full-row barrier, and FlashAttention tiles Q, K, V in SRAM to eliminate the T × T VRAM bottleneck.
Left problem box: "Naive attention: `[B, H, T, T]` in VRAM" with two red/accent warning pills: "`O(T²)` VRAM (OOM at `T = 8,192`)" and "memory-bound (`1.61 TFLOP/s` at `T = 4,096`)".
Three connected solution pillars across the middle (tagged `part 1`, `part 2`, `part 3`):
1. **Triton** (`part 1`): block-level Python kernels → fused softmax (`4.07 ×` faster, `331.8 GB/s`).
2. **Online softmax** (`part 2`): running `(m, l, õ)` rescaled by `α = exp(m_old − m_new)` → exact in one pass over chunks.
3. **FlashAttention** (`part 3–4`): tile `Q, K, V` through SRAM; `[B_r, B_c]` never touches VRAM.
Right result box (`part 5`): "Exact attention on RTX 3060 (`T = 4,096`)" with three headline badges: "`14.6 ×` faster (`4.38 ms`)", "`33 ×` less VRAM (`96.9 MiB`)", "`24.67 TFLOP/s` at `T = 16,384` (91 % of fp16 ceiling)".

## ch-4-3-02 · Unfused vs fused softmax memory traffic (with measured Triton results)
Point: five separate PyTorch ops move 32 bytes per float32 element across VRAM; a fused Triton kernel loads each row once into SRAM/registers and moves 8 bytes — a 4 × speed-up.
Reads `data/lab-4-3-triton/softmax.csv` for the right-hand measured panel (rows where `n_cols = 4096` and `n_cols = 8192`, plus `n_cols = 3000`).
Left/top schematic ("Unfused: 5 separate PyTorch ops — 32 B/element"): horizontal chain of 5 small boxes (`max`, `x - m`, `exp`, `sum`, `e / s`) sitting above a wide bar labelled "VRAM (GDDR6, 336.2 GB/s measured)", with vertical read/write arrows between every box and VRAM (`read 4 B`, `read 4 B / write 4 B`, `read 4 B / write 4 B`, `read 4 B`, `read 4 B / write 4 B`), summed badge "32 B/element (4 passes)".
Left/bottom schematic ("Fused: 1 Triton program per row — 8 B/element"): one wide container "On-chip SRAM / registers (`tl.program_id(0)` owns one row, `BLOCK_SIZE` power of 2 + `mask`)" holding `max → sub → exp → sum → div` connected by internal arrows, with only ONE arrow up from VRAM (`tl.load`, `4 B/el`, `other = -inf`) and ONE arrow down (`tl.store`, `4 B/el`), badge "8 B/element (1 pass)".
Right panel (horizontal bar chart from `softmax.csv`, `4,096 × 4,096` float32):
- `naive 5-op`: `1.6449 ms` (`81.6 GB/s` effective; note `326.4 GB/s` actual bus traffic)
- `torch.softmax`: `0.4276 ms` (`313.9 GB/s`)
- `Triton fused`: `0.4045 ms` (`331.8 GB/s`, callout "**4.07 ×** vs naive · 98.7 % of ceiling")
Small footnote strip from `softmax.csv`: "At `4,096 × 8,192`: Triton `0.8076 ms` (`332.4 GB/s`, `4.00 ×`). At non-power-of-two `4,096 × 3,000`: Triton `0.2967 ms` (`331.3 GB/s`) vs `torch.softmax` `0.3505 ms`."

## ch-4-3-03 · Online softmax over two chunks (worked numbers)
Point: rescaling the running sum `l` and unnormalised output `õ` by `α = exp(m_old − m_new)` makes chunked softmax mathematically identical to full-row softmax.
Top input bar: 4 cells side by side showing scores `x = [2.0, 1.0 | 4.0, 0.0]` and below them values `v = [10, 20 | 30, 40]`, divided by a vertical dashed line into **Chunk 1** (`[2.0, 1.0]`) and **Chunk 2** (`[4.0, 0.0]`).
Middle left box ("Step 1 · Chunk 1"):
- `m_1 = max(2.0, 1.0) = 2.0`
- `e^(x − m_1) = [1.000, 0.368]`
- `l_1 = 1.367879`
- `õ_1 = 1.000×10 + 0.368×20 = 17.357589`
Bridge arrow from Step 1 to Step 2 with prominent pill: "**Rescale old state:** `m_2 = max(2.0, 4.0) = 4.0`, `α = e^(2−4) = e^−2 = 0.135335`". Show two mini multiplications: `l_1 × α = 0.185122` and `õ_1 × α = 2.349094`.
Middle right box ("Step 2 · Chunk 2 + merge"):
- `e^(x − m_2) = [1.000, 0.018]` (sum `1.018316`, weighted `v` `30.732626`)
- `l_2 = 0.185122 + 1.018316 = 1.203438`
- `õ_2 = 2.349094 + 30.732626 = 33.081720`
Bottom comparison strip ("Final divide vs standard full-row softmax"):
- Online: `o = õ_2 / l_2 = 33.081720 / 1.203438 = 27.489343`
- Full-row (`m = 4.0`, `l = 1.203438`): `o = 27.489343` → badge "`|diff| = 0.00`"
- Small callout box at bottom right (dashed border, muted): "Without `α` (Playground 8a): `l = 2.386`, `o = 20.154` (chunk 1 over-weighted by `e^2 ≈ 7.39 ×`)".

## ch-4-3-04 · FlashAttention tiling of Q, K, V through SRAM (with tensor shapes and IO at T = 4,096)
Point: each SM holds one `[B_r, d]` query tile in SRAM while streaming `[B_c, d]` key/value tiles past it; the `[B_r, B_c]` score tile never leaves SRAM, cutting VRAM from `O(T²)` to `O(T)`.
Split horizontally into two clear zones separated by a bold boundary line labelled "Memory bus (GDDR6, 336.2 GB/s measured) — minimise crossings":
- **Left zone — Global memory (VRAM, 12 GB):** draw four tall vertical matrices with explicit shape labels (`[T, d]` per head; total across `B=4, H=12` = `96 MiB` at `T=4,096`):
  - `Q` split into horizontal stripes of height `B_r`, one stripe highlighted (`Q_i [B_r, d]`) with a single arrow right labelled "read once".
  - `K` and `V` split into stripes of height `B_c`, one pair highlighted (`K_j, V_j [B_c, d]`) with a looped arrow right labelled "stream `j = 0 …` (causal stops at `c_0 < r_1`: skips upper triangle)".
  - `O` split into horizontal stripes of height `B_r`, matching stripe `O_i [B_r, d]` with a single arrow left labelled "write once".
  - Below them, a crossed-out / ghosted dashed square "`[T, T]` score & prob matrices (`1,536 MiB` each at `T = 4,096`) — NEVER ALLOCATED IN VRAM".
- **Right zone — On-chip SRAM + registers (per SM: up to 100 KB shared + 256 KB regs; the ~6.4 TB/s of Ch 4.1 is all 28 SMs together, so it is not shown per SM):**
  - Top: `Q_i [B_r, d]` box (stays resident).
  - Middle: `K_jᵀ [d, B_c]` meets `Q_i` → small tensor-core box `S_ij = Q_i K_jᵀ / √d` (`[B_r, B_c]`, fp32) → optional causal mask on diagonal tile → online softmax box updating `m_i [B_r]`, `l_i [B_r]`, `P_ij [B_r, B_c]` → second tensor-core box `acc ← α·acc + P_ij V_j` (`[B_r, d]`, fp32) taking `V_j [B_c, d]`.
  - Bottom: after last `j`, `O_i = (acc / l_i).to(fp16)` exits left to VRAM.
- **Footer IO strip** (exact numbers from `data/lab-4-3-triton/io-model.csv`, `B=4, H=12, d=64, T=4,096`, fp16):
  "3-kernel standard IO: `6,240 MiB` (`15.8 FLOP/B`, memory-bound) · FlashAttention (`B_r=128`) non-causal: `1,584 MiB` (`3.9 ×` less) · causal: `840 MiB` (`7.4 ×` less, `117 FLOP/B` > ridge `80.3` → compute-bound)".

## ch-4-3-05 · CHART: measured attention forward time vs T
Reads `data/lab-4-3-triton/attention-bench.csv` (cols `T, variant, status, ms, tflops`).
x axis: sequence length `T` on a log2 scale (`512, 1024, 2048, 4096, 6144, 8192, 16384`; tick labels `512, 1K, 2K, 4K, 6K, 8K, 16K`).
y axis: forward time in ms on a log10 scale (`0.05` to `300 ms`) so both small `T` (`0.095 ms`) and `145.9 ms` read clearly (or linear `0` to `160 ms` with an inset — prefer log10 y so `0.1 ms` vs `0.86 ms` at `T=512` is legible and the parallel slope `T²` is visually obvious!).
Three series with distinct markers and dashes (never colour alone):
- `naive`: solid line, filled circles (`0.86, 3.41, 13.74, 64.05, 145.91 ms`), ending at `T = 6,144` with a bold X / vertical marker at `T = 8,192` labelled "naive OOM at `T = 8,192`".
- `sdpa_flash`: solid line (strong accent tone), filled squares (`0.11, 0.34, 1.17, 4.38, 9.66, 16.96, 66.86 ms`).
- `triton_flash`: dashed line, hollow triangles (`0.10, 0.32, 1.17, 4.45, 9.86, 17.40, 69.91 ms`, directly labelled "our 70-line Triton kernel").
Direct data annotations:
- Vertical double-arrow between `naive` and `sdpa_flash` at `T = 4,096`: "**14.6 × faster** (`64.05 ms` vs `4.38 ms`)"
- Callout at `T = 6,144`: "`15.1 ×` faster"
- Callout at `T = 16,384` on `sdpa_flash`: "`66.86 ms` · `24.67 TFLOP/s` (91.4 % of fp16 ceiling)"
- Callout on `naive` curve: "`1.59–1.89 TFLOP/s` (memory-bound)"
Footnote: "RTX 3060 12 GB, `B = 4, H = 12, d = 64`, float16, causal; median of 7 timed loops, CUDA events; Lab 4.3".

## ch-4-3-06 · CHART: measured peak VRAM vs T
Reads `data/lab-4-3-triton/attention-bench.csv` (cols `T, variant, status, peak_mib, extra_mib`).
x axis: sequence length `T` linear (`0` to `16,384`, ticks at `512, 2K, 4K, 6K, 8K, 12K, 16K`) so the quadratic parabola of naive versus the straight `O(T)` line of FlashAttention is unmistakable!
y axis: peak allocated VRAM in MiB, linear (`0` to `12,500 MiB`, labelled in GiB/MiB, with a horizontal dashed ceiling line at `11,909 MiB` / `11.63 GiB` labelled "RTX 3060 usable VRAM (`11.63 GiB`)").
Three series (same marker/dash convention as `ch-4-3-05`):
- `naive` (filled circles, solid): `68.5` (`512`), `225.2` (`1K`), `828.2` (`2K`), `3,192.2` (`4K`), `7,100.2` (`6K`), followed by a dashed upward continuation to a bold X hitting the ceiling at `T = 8,192` labelled "OOM: tried to allocate second `6.00 GiB` matrix".
- `sdpa_flash` (filled squares, solid): `12.2` → `24.3` → `48.5` → `96.9` → `145.3` → `193.6` → `387.1 MiB` (nearly flat along the bottom!).
- `triton_flash` (hollow triangles, dashed): `12.1` → `24.1` → `48.1` → `96.1` → `144.1` → `192.1` → `384.1 MiB` (overlaps `sdpa_flash`; label "SDPA (`387.1 MiB`) & Triton (`384.1 MiB`) — linear `O(T)`").
Direct annotations:
- At `T = 4,096`: "`3,192 MiB` vs `96.9 MiB` (**33 ×**)"
- At `T = 6,144`: "`7,100 MiB` vs `145.3 MiB` (**48.9 ×**)"
- At `T = 16,384`: "FlashAttention: `387.1 MiB` (`384 MiB` `Q,K,V,O` + `3.0 MiB` stats)"
Footnote: "RTX 3060 12 GB, `B = 4, H = 12, d = 64`, float16, causal; `torch.cuda.max_memory_allocated()`; Lab 4.3".

## lab-4-3-01 · What you will build
Pipeline of five boxes left to right, each with a verified badge from Lab 4.3's RTX 3060 run:
1. **Triton fused softmax** (`16` lines of Python; `0.4045 ms`, `331.8 GB/s` = `4.07 ×` vs 5-op naive on `4,096 × 4,096`).
2. **Online softmax by hand** (2-chunk trace `[2, 1]` + `[4, 0]`: `o = 27.489343`, `|diff| = 0.00`).
3. **Tiled PyTorch attention** (no `T × T` tensor; `max diff 5.36e-07` in fp32).
4. **Triton FlashAttention** (~70-line forward kernel; `4.45 ms`, `23.16 TFLOP/s` at `T = 4,096`, `max diff 4.88e-04` vs SDPA).
5. **Scaling benchmark** (`T = 512 … 16,384`: naive OOM at `8,192`; SDPA `14.6 ×` faster at `4,096`, `387.1 MiB` at `16,384`).
Under the pipeline, a band with the three failure playgrounds:
- `8a` "no `α` rescaling: `o = 20.15` instead of `27.49`, silent bug"
- `8b` "naive OOM at `T = 8,192` (`144 MiB` inputs → `6.00 GiB` error)"
- `8c` "`torch.equal` is `False` in fp16 — yet FlashAttention is closer to fp32"
Footer: "Runs on: Kaggle / Colab GPU or any NVIDIA GPU with Triton; online softmax & precision cells also run on CPU".
