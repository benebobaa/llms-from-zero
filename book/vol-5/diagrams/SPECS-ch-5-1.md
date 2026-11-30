# Diagram and Explorer Specs: Ch 5.1 and Lab 5.1

The illustrator draws only what is written here. Every measured number comes from `book/vol-5/ch-5-1.md`,
`book/vol-5/lab-5-1.md`, or `data/lab-5-1-memory/*.csv` (executed on the RTX 3060 12 GB, 2026-11-30).
House style as `book/vol-4/diagrams/ch-4-1-*.jsx`: one `<svg viewBox="0 0 760 H">`, `var(--cds-*)` palette
tokens only, series told apart by tone, marker, dash, and direct labels (never colour alone), plain-text
`aria-label` / `<title>` stating each diagram's one point. Chart diagrams read `*.props.json` generated from
the CSVs by `data/make-props.py` (never typed by hand).

Fixed model & hardware numbers (from Lab 5.1): RTX 3060 12 GB (`11.63 GiB` / `12.49 GB` reported to CUDA,
compute capability `8.6`, `bf16` supported, FP8 not supported); `SmallGPT` (`d_model = 512`, `n_layer = 8`,
`n_head = 8`, `vocab_size = 8,192`, `seq_len = 512`, tied `lm_head`, `N = 29,676,544` parameters).

---

## `ch-5-1-01.jsx` · Ch 5.1 at a glance (concept map)

Point: training memory splits into static model state (`16 B/param`) and dynamic activations, and four
techniques shrink the bill without changing what the model learns.

- **Top box:** `"Why training OOMs when inference fits"` — small badge `"7B: 14 GB inference vs 112 GB static training"`.
- **Two branches below it (the memory bill):**
  - Left box: **Static model state (part 1)** — `"16 B/param (AdamW): weights + grads + optimizer + master"` · `"fixed per model; multi-GPU sharding in Ch 5.3"`.
  - Right box: **Dynamic activations (part 2)** — `"~19 · L · B · T · d · b_act (+ T² eager + logits)"` · `"dominates at large batch or long sequence"`.
- **Four technique cards joined from the bill (parts 3–5):**
  1. **Mixed precision (`bf16` / `fp16`)** — `"half activation bytes + 2.71× faster (Tensor Cores); fp32 master weights; GradScaler for fp16"`.
  2. **Fused attention (SDPA / Flash)** — `"drops the O(T²) matrix; linear in T"`.
  3. **Gradient accumulation** — `"split B_eff into K micro-batches; loss / K; exact same gradient"`.
  4. **Activation checkpointing** — `"drop block internals, recompute in backward (+19 % time, 3.43× max batch)"`.
- **Bottom summary strip:** `"Combined on RTX 3060 (B_eff = 16, T = 512): 3,622.6 MB → 734.5 MB (4.93× less) and 1.97× faster"`.

---

## `ch-5-1-02.jsx` · The static memory bill per parameter (2 B vs 16 B)

Point: AdamW training stores 16 bytes per parameter in both pure `fp32` and mixed precision—8× the 2 bytes
of 16-bit inference—verified on the RTX 3060.

- **Left panel (stacked horizontal bars, x-axis `0` to `18` bytes/parameter):**
  1. `16-bit inference`: `[Weights 2 B]` — total `2 B/param`.
  2. `fp32 + plain SGD`: `[Weights 4 B | Grads 4 B]` — total `8 B/param`.
  3. `fp32 + SGD momentum`: `[Weights 4 B | Grads 4 B | Momentum 4 B]` — total `12 B/param`.
  4. `fp32 / PyTorch autocast + AdamW`: `[Weights (fp32 master) 4 B | Grads 4 B | AdamW m 4 B | AdamW v 4 B]` — total `16 B/param`.
  5. `ZeRO mixed precision + AdamW`: `[16-bit W 2 B | 16-bit G 2 B | fp32 master 4 B | AdamW m 4 B | AdamW v 4 B]` — total `16 B/param` (bracket over last 3 segments: `"K = 12 B optimizer bundle (sharded in Ch 5.3)"`).
  - Distinct fill + hatch/stripe patterns so weights, gradients, master weights, and AdamW `m`/`v` are distinguishable without colour alone.
- **Right panel (reads `data/lab-5-1-memory/components.csv`):**
  - Paired bars (`formula` hollow/dashed vs `measured RTX 3060` solid) for `SmallGPT` (`N = 29,676,544`):
    - Weights: `118.71 MB` formula vs `119.75 MB` measured (`4.035 B/p`)
    - Gradients: `118.71 MB` formula vs `120.80 MB` measured (`4.071 B/p`)
    - AdamW `m + v`: `237.41 MB` formula vs `242.66 MB` measured (`8.177 B/p`)
    - Total static: `474.82 MB` formula vs `483.21 MB` measured (`16.283 B/p`)
- **Footer scale strip (`1 GB = 10⁹ B`, 16-bit inference vs 16 B/param training):** `GPT-2 124M: 0.25 vs 1.99 GB` · `7B: 14 vs 112 GB` · `70B: 140 vs 1,120 GB`.

---

## `ch-5-1-03.jsx` · CHART: Activation memory growth vs sequence length `T`

Reads `data/lab-5-1-memory/activation-growth.csv` (`attention, precision, batch_size, seq_len, activations_mb, est_activations_mb`).

- **Axes:** linear x-axis `seq_len` (`128, 256, 512, 1024`), linear y-axis `Activation memory (MB)` from `0` to `2,800 MB` (or `0` to `2.8 GB`).
- **Three solid measured series with distinct markers & dash styles:**
  1. `Eager attention (fp32)` — dashed line, squares: `136.79 → 351.20 → 960.56 → 2,588.23 MB`.
  2. `SDPA (fp32)` — solid line, filled circles: `137.84 → 283.84 → 689.51 → 1,504.02 MB`.
  3. `SDPA (bf16)` — solid thinner line, triangles: `129.45 → 197.33 → 450.44 → 959.81 MB`.
- **Optional subtle hollow markers** at `T = 1,024` for the analytical estimate (`2,617.25`, `1,543.50`, `973.08 MB`) labelled `"formula estimate (within 1–3 %)"`.
- **Bracket annotation at `T = 1,024`** between `Eager (fp32)` and `SDPA (fp32)`: `"+1,084 MB = 8 × 4 × 8 × 1024² × 4 B (the O(T²) attention matrix)"`.
- **Footnote:** `"RTX 3060, SmallGPT (29.7 M, L = 8, d = 512, H = 8), B = 4; activations = peak allocated − static; Lab 5.1"`.

---

## `ch-5-1-04.jsx` · `float32`, `bfloat16`, and `float16` bit layouts

Point: `bfloat16` keeps `float32`'s 8-bit exponent (same range, no loss scaling) at 7-bit mantissa precision;
`float16` keeps 10 mantissa bits but only 5 exponent bits (overflows at 65,504, underflows below `6 × 10⁻⁸`).

- **Top section (three aligned bit-field strips, width proportional to 32 / 16 / 16 bits):**
  - `float32 (32 bits)`: `[S: 1] [Exponent: 8 bits] [Mantissa: 23 bits]` — right callouts: `max 3.40×10³⁸ · min normal 1.18×10⁻³⁸ · eps 1.19×10⁻⁷`.
  - `bfloat16 (16 bits)`: `[S: 1] [Exponent: 8 bits] [Mantissa: 7 bits]` + dashed bracket over truncated 16 bits `"same 8-bit exponent as fp32"` — right callouts: `max 3.39×10³⁸ · min normal 1.18×10⁻³⁸ · eps 7.81×10⁻³`.
  - `float16 (16 bits)`: `[S: 1] [Exponent: 5 bits] [Mantissa: 10 bits]` — right callouts: `max 65,504 · min normal 6.10×10⁻⁵ · min subnorm 5.96×10⁻⁸ · eps 9.77×10⁻⁴`.
- **Bottom two compact callout boxes (exact Lab 5.1 results):**
  - Left: **Why `fp32` master weights are required** (`w = 1.0`, 1,000 steps of `−10⁻⁴`): `pure bf16 → 1.000000`, `pure fp16 → 1.000000`, `fp32 master → 0.899983`.
  - Right: **Why `fp16` needs `GradScaler` (Playground 7a, loss `0.02379`)**: `unscaled fp16: 27.31 % exact-zero block grads (6.89 M / 25.2 M)` vs `bf16 (no scaler): 0.00 %`.

---

## `ch-5-1-05.jsx` · Gradient accumulation timeline (`B = 16` vs `4 × 4`)

Point: running four micro-batches of 4 with `loss / 4` peaks at a quarter of the activation memory while
summing into the exact same `.grad` tensor.

- **Two aligned timelines (left to right = time, height of activation blocks = activation memory):**
  - **Top lane (`Single batch B = 16`, `bf16`):** one tall activation block (`1,980.6 MB`, `[16, 512, 512]`) through `fwd → bwd → step`, total `107.19 ms`, peak VRAM `2,472.4 MB`.
  - **Bottom lane (`4 micro-batches of B_micro = 4`, `bf16 + accum`):** four short activation blocks (`573.3 MB` peak, `[4, 512, 512]`): `fwd₁ → bwd₁ (loss/4, += .grad, free act)` → `fwd₂ → bwd₂ (+= .grad, free act)` → `fwd₃ → bwd₃` → `fwd₄ → bwd₄` → single `step()`, total `123.46 ms`, peak VRAM `1,058.8 MB`.
- **Persistent band underneath both lanes:** `"Static model state (~485 MB: W + G + AdamW) stays flat across all micro-batches"`.
- **Equivalence badge (reads `data/lab-5-1-memory/accum-equiv.csv`):** `"B = 16 vs 4 × 4 gradient check: max |Δg| = 9.50×10⁻⁸ (fp32), 7.71×10⁻⁴ (bf16)"`.

---

## `ch-5-1-06.jsx` · Activation checkpointing recompute diagram

Point: discarding block internals during forward and recomputing each block during backward trades ~1 extra
forward pass of compute for a ~5.6× reduction in block activations (`L = 8`).

- **Top row (`Standard training`, `L = 8` blocks shown as `B1 … B8`):**
  - Forward arrows left-to-right; under every block sits a tall filled memory bar `"~19·B·T·d saved"` (all 8 filled simultaneously → `152·B·T·d`).
  - Backward arrows right-to-left consume and free each bar.
  - Summary badge: `"Compute: 1 fwd + 2 bwd = 3× fwd · Block activations: ~19·L = 152 units"`.
- **Bottom row (`Per-block activation checkpointing`):**
  - Forward arrows left-to-right; under each block sits only a thin tick `"input x_l only (1·B·T·d)"`, with internal bars crossed out / empty (`"freed"`).
  - Backward pass highlighted at block `B6`: curved recompute arrow `"recompute B6 forward"` fills a single temporary full bar (`"19·B·T·d"`), runs `B6 backward`, then immediately frees it before moving to `B5`.
  - Summary badge: `"Compute: 1 fwd + 1 recompute + 2 bwd = 4× fwd (+33 % FLOP; measured +19.1 % time in bf16) · Block activations: L + 19 = 27 units"`.

---

## `ch-5-1-07.jsx` · CHART: Measured peak VRAM, step time, and max batch on RTX 3060

Reads `data/lab-5-1-memory/configs.csv` and `data/lab-5-1-memory/max-batch.csv`.

- **Left panel (`B_eff = 16, T = 512`, 8,192 tokens/step, from `configs.csv`):**
  - Horizontal stacked bars for the 6 configs (`fp32`, `fp32 + ckpt`, `bf16`, `bf16 + accum (4×4)`, `bf16 + ckpt`, `bf16 + accum + ckpt`): dark segment = `static_mb` (`~481–492 MB`), lighter segment = `activations_mb` (`3,134.1` down to `250.6 MB`), direct total label (`3,622.6`, `1,601.0`, `2,472.4`, `1,058.8`, `1,331.5`, `734.5 MB`).
  - Paired compact column or aligned dot-bar right beside each bar showing `ms_per_step`: `290.2 ms`, `348.8 ms`, `107.2 ms`, `123.5 ms`, `127.7 ms`, `147.5 ms`.
  - Direct callouts: `"bf16: 2.71× faster & −32 % VRAM"`, `"all three: 4.93× less VRAM & 1.97× faster than fp32"`.
- **Right panel (`Largest single micro-batch on 12 GB`, `T = 512`, from `max-batch.csv`):**
  - Vertical or horizontal bar chart of `max_batch`: `fp32: 54` (`30.6 k tok/s`), `bf16: 82` (`85.0 k tok/s`), `fp32 + ckpt: 140` (`24.8 k tok/s`), `bf16 + ckpt: 185` (`71.9 k tok/s`, `"3.43×"`).
  - Small note underneath: `"With gradient accumulation, effective batch has no VRAM ceiling"`.
- **Footnote:** `"RTX 3060 12 GB (11.63 GiB CUDA), SmallGPT 29.7 M, median of 7 steps (left) / 3 steps (right), CUDA events; Lab 5.1"`.

---

## `lab-5-1-01.jsx` · What you will build

Pipeline of five boxes left to right, each with a badge from Lab 5.1's RTX 3060 run:
1. **Model & estimator** (`SmallGPT 29.7 M`; `16 B/param` formula + master-weights stall `1.000000`)
2. **Static breakdown** (`components.csv`: `483.21 MB = 16.283 B/param`)
3. **Activation growth** (`activation-growth.csv`: `T = 128…1,024`, eager `2,588 MB` vs SDPA `1,504 / 960 MB`)
4. **Six configs & max batch** (`configs.csv`: `3,623 → 735 MB`; `max-batch.csv`: `54 → 185`)
5. **Accumulation check** (`accum-equiv.csv`: `max |Δg| = 9.50×10⁻⁸` in `fp32`)

Under the pipeline, a band with the three failure playgrounds:
- **7a** `"unscaled fp16 at loss 0.024 → 27.31 % zero block grads (bf16: 0.00 %)"`
- **7b** `"accum K = 8 without / 8 → 8× grad norm, SGD diverges"`
- **7c** `"fp32 B = 64, T = 512 → OOM: Tried to allocate 1024.00 MiB (the fp32 logits)"`

Footer: `"Runs on: NVIDIA GPU (RTX 3060 / Kaggle / Colab); non-CUDA quick path runs on any laptop CPU or Apple MPS"`.

---

## `explorer: train-memory.jsx` · Training memory calculator

Modelled on `book/vol-4/explorers/roofline.jsx` (same layout, CSS classes `explorer-root`, `explorer-header`,
`explorer-metric`, `explorer-controls`, `explorer-control`, `explorer-inspector`, `explorer-math`,
`explorer-reset`, server-rendered then hydrated, `var(--cds-*)` colours only, no network).

### Inputs (controls)
- **Preset selector** (populates the inputs below; moving any slider switches label to `custom`):
  | Preset | `N` (M params) | `L` (layers) | `d` (`d_model`) | `B` (micro-batch) | `T` (`seq_len`) | Precision | Optimizer | Checkpointing |
  | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
  | Lab 5.1 `SmallGPT` (29.7 M, `fp32`, `B = 16`) | 29.68 | 8 | 512 | 16 | 512 | `fp32` | `AdamW` | off |
  | Lab 5.1 `SmallGPT` (29.7 M, `bf16 + ckpt`, `B = 16`) | 29.68 | 8 | 512 | 16 | 512 | `bf16 (PyTorch autocast)` | `AdamW` | on |
  | GPT-2 small (124 M, `bf16`, `B = 8, T = 1024`) | 124.44 | 12 | 768 | 8 | 1,024 | `bf16 (PyTorch autocast)` | `AdamW` | off |
  | 7 B LLM (`bf16`, `B = 1, T = 4096`) | 7,000 | 32 | 4,096 | 1 | 4,096 | `bf16 (ZeRO layout)` | `AdamW` | off |
  | 7 B LLM (16-bit inference) | 7,000 | 32 | 4,096 | 1 | 4,096 | `16-bit inference` | `None` | off |
  | 70 B LLM (`bf16 + ckpt`, `B = 1, T = 4096`) | 70,000 | 80 | 8,192 | 1 | 4,096 | `bf16 (ZeRO layout)` | `AdamW` | on |
- **Sliders / selects:**
  1. **Parameter count `N`** (log range `10 M` to `100 B`, formatted `29.7 M`, `124 M`, `7.0 B`, `70 B`).
  2. **Precision** (`select`): `fp32` · `bf16 / fp16 (PyTorch autocast)` · `bf16 / fp16 (ZeRO 16-bit + master)` · `16-bit inference (no training)`.
  3. **Optimizer** (`select`, disabled in inference): `AdamW (8 B/p)` · `SGD + momentum (4 B/p)` · `SGD (0 B/p)`.
  4. **Micro-batch size `B`** (log or discrete steps `1` to `128`).
  5. **Sequence length `T`** (`128` to `8,192`, power-of-2 steps or slider).
  6. **Layers `L`** (`4` to `96`).
  7. **Width `d_model`** (`128` to `8,192`, step `128`).
  8. **Activation checkpointing** (`checkbox`: off / on, disabled in inference).

### Exact formulas (must match `ch-5-1.md` and `lab-5-1-memory.py`; `1 GB = 10⁹ bytes`)
- If `precision === "inference"`:
  - `weights = 2 * N`, `grads = 0`, `optimizer = 0`, `activations = 0` (note: `"excludes KV cache, Vol 6"`).
- Otherwise:
  - `fp32`: `weights = 4 * N`, `grads = 4 * N`, `master = 0`, `b_act = 4`.
  - `autocast` (`bf16 / fp16`): `weights = 4 * N`, `grads = 4 * N`, `master = 0`, `b_act = 2`.
  - `zero_mixed` (`bf16 / fp16`): `weights = 2 * N`, `grads = 2 * N`, `master = 4 * N`, `b_act = 2`.
  - `opt_state`: `8 * N` (`AdamW`), `4 * N` (`SGD + momentum`), `0` (`SGD`).
  - `optimizer_total = master + opt_state`.
  - `activations` (**explicitly labelled as an estimate**, assuming SDPA/FlashAttention and excluding vocabulary logits):
    - Checkpointing off: `19 * L * B * T * d_model * b_act`.
    - Checkpointing on: `(L + 19) * B * T * d_model * b_act`.
- Convert every bucket to GB via `/ 1e9`.

### Visualisation & readout
- **Stacked horizontal (or vertical) bar chart** in SVG showing the four buckets: **Weights**, **Gradients**, **Optimizer (+ master)**, and **Activations (estimate)** — distinguished by `var(--cds-chart-categorical-1..4)` PLUS distinct pattern/label (never colour alone).
- **Two vertical dashed reference lines** across the bar axis: **`12 GB` (RTX 3060)** and **`80 GB` (H100 / A100)**, with auto-scaling x-axis (`max(100 GB, total * 1.15)` or switching cleanly to a `0–16 GB` scale when `total <= 14 GB` with a button/indicator showing where `80 GB` lies, or always showing both `12 GB` and `80 GB` on a clean linear/piecewise scale — linear up to `max(90, total * 1.1)` keeps both `12 GB` and `80 GB` visible at all times, and for small models under `15 GB` a toggle `"zoom 0–16 GB"` lets students see the 12 GB line clearly!).
- **Live readout (`aria-live="polite"`):**
  - Header badge: `Total: X.XX GB · fits 12 GB? Yes/No · fits 80 GB? Yes/No`.
  - Breakdown line: `Weights X.XX GB + Grads X.XX GB + Optimizer X.XX GB (static S.SS GB = BB B/param) + Activations (est.) A.AA GB = Total T.TT GB`.
  - Explicit caveat line: `"Activations are an estimate (~19 · B · T · d per layer with SDPA/FlashAttention, or L + 19 with per-block checkpointing) and omit the [B, T, V] logits tensor and CUDA allocator overhead."`
- **Accessibility & layout:** works at 360 px width; every control has a labelled native `<input>` or `<select>` and `<output>`; no information only in colour; reset button restores the default preset (`Lab 5.1 SmallGPT, fp32, B = 16`).
