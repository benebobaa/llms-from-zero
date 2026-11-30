# Diagram and Explorer Specs · Chapter 3.1 · Attention

The illustrator draws only what is written here. Every number below comes from `book/vol-3/ch-3-1.md`,
from Lab 3.1's executed run (`notebooks/lab-3-1-attention.ipynb`), or from `data/lab-3-1-attention/*`.
Colours are `var(--cds-*)` tokens only, matching `book/vol-1/diagrams/` and `book/vol-2/diagrams/`.
Every diagram carries a plain-text `<title>` / `aria-label` stating its one point, and never relies on
colour alone (use stroke patterns, labels, and numerical values alongside colour).

Fixed worked data used across diagrams:

- 4-token sentence: `["the", "river", "near", "bank"]` (`T = 4, d = d_k = d_v = 2, √d_k = √2 = 1.4142`).
- Inputs `X`: `"the" [0.0, 1.0]`, `"river" [2.0, 0.0]`, `"near" [0.5, 1.0]`, `"bank" [1.0, 1.0]`.
- Projections: `W_q = [[1.0, 0.0], [1.0, 1.0]]`, `W_k = [[1.0, 0.0], [0.0, 0.5]]`, `W_v = [[1.0, 0.0], [0.5, 1.0]]`.
- `Q`: `[1.0, 1.0]`, `[2.0, 0.0]`, `[1.5, 1.0]`, `[2.0, 1.0]`.
- `K`: `[0.0, 0.5]`, `[2.0, 0.0]`, `[0.5, 0.5]`, `[1.0, 0.5]`.
- `V`: `[0.5, 1.0]`, `[2.0, 0.0]`, `[1.0, 1.0]`, `[1.5, 1.0]`.

---

## `ch-3-1-01.jsx` · Ch 3.1 at a glance (concept map)

Point: attention replaces fixed-window weights with a data-dependent soft lookup (`Q, K, V`), scaled by `√d_k`, masked against the future, parallelised as matrix multiplies across multiple heads, at a `T²` memory cost.

Left to right, five connected boxes, each with a concise title, one-line summary, and small section tag:

1. **Fixed windows fail** — `"bank"` after `"river"` vs `"money"`; `"it"` referring to `"animal"` vs `"street"`; fixed slots cannot choose per sentence (tag: `problem`).
2. **Soft lookup: Q, K, V** — score `q · k / √d_k` → softmax (Ch 2.3) → weighted average of `v`; `"bank"` puts `0.6246` on `"river"` (tags: `part 1`, `part 2`). Small callout underneath: `"÷ √d_k keeps Var(q·k) = 1"`.
3. **Causal mask** — add `−∞` above the diagonal before softmax (`e^(−∞) = 0`); stops the model peeking at future tokens (tag: `part 3`).
4. **Matrix form & `T²` wall** — `softmax(Q Kᵀ / √d_k + M) V`; `[T, T]` matrix grows `4×` per doubling of `T` (`134.2 MB` per head at `T = 8,192` in `float16`) (tag: `part 4`).
5. **Multi-head attention** — split `d_model` into `n_head` heads (`d_head = d_model / n_head`), run in parallel, concat, project with `W_o`; same parameter count `4 d² + 4 d` (tag: `part 5`).

Bottom thin band labelled **In production**: `"T² memory → FlashAttention (Vol 4) · repeated K, V in decode → KV cache (Vol 6)"`.

---

## `ch-3-1-02.jsx` · Attention as a soft lookup (database analogy)

Point: unlike a hard dictionary lookup that picks one exact key, attention scores one query against every key and blends all values according to softmax weights.

Two stacked panels (or clean side-by-side panels):

- **Left panel — Hard lookup (Python `dict`):**
  - Query box: `"river"` → arrow `"exact match?"` → 4-row table of key–value pairs (`"the"`, `"river"`, `"near"`, `"bank"`).
  - Indicators: `"✗"`, `"✓ (1.0)"`, `"✗"`, `"✗"`.
  - Output box: `"returns only one value (or KeyError)"`.
- **Right panel — Soft lookup (Attention):**
  - Query box: `q_3 ("bank") = [2.0, 1.0]`, sub-label `"what am I looking for?"`.
  - Four key–value rows:
    - `"the"`: `k_0 = [0.0, 0.5]`, `v_0 = [0.5, 1.0]`
    - `"river"`: `k_1 = [2.0, 0.0]`, `v_1 = [2.0, 0.0]` (highlighted in accent colour)
    - `"near"`: `k_2 = [0.5, 0.5]`, `v_2 = [1.0, 1.0]`
    - `"bank"`: `k_3 = [1.0, 0.5]`, `v_3 = [1.5, 1.0]`
  - Arrows from `q_3` to each `k_j` labelled `"q · k / √2"` → column of 4 scaled scores (`0.3536`, `2.8284`, `1.0607`, `1.7678`) → box `"softmax"` → column of 4 horizontal weight bars summing to `1.0000` (`0.0526`, `0.6246`, `0.1066`, `0.2162`) → multiply each `v_j` and sum → output box `out_3 = [1.7064, 0.3754]`.
- Footer note: `"Three separate projections (W_q, W_k, W_v) let matching features (K) differ from carried features (V)."`

---

## `ch-3-1-03.jsx` · Worked 4-token attention with all numbers

Point: every intermediate number in `"bank"` attending over `["the", "river", "near", "bank"]`, from input vectors to updated output vector.

Left-to-right dataflow diagram for query `i = 3 ("bank")`, with every arithmetic step visible:

1. **Column 1 — Query & Keys (`d_k = 2`):**
   - Top card highlighted in accent colour: `x_3 ("bank") = [1.0, 1.0]` → `W_q` → `q_3 = [2.0, 1.0]`.
   - Four stacked key cards:
     - `0 "the"`: `k_0 = [0.0, 0.5]`
     - `1 "river"`: `k_1 = [2.0, 0.0]` (accent outline)
     - `2 "near"`: `k_2 = [0.5, 0.5]`
     - `3 "bank"`: `k_3 = [1.0, 0.5]`
2. **Column 2 — Raw dot products `q_3 · k_j`:**
   - `2(0.0) + 1(0.5) = 0.50`
   - `2(2.0) + 1(0.0) = 4.00`
   - `2(0.5) + 1(0.5) = 1.50`
   - `2(1.0) + 1(0.5) = 2.50`
3. **Column 3 — Scaled (`÷ √2 = 1.4142`):**
   - `0.3536`, `2.8284`, `1.0607`, `1.7678`
4. **Column 4 — Softmax weights (`e^(s − 2.8284) / 1.6011`, sum `1.0000`):**
   - Mini horizontal bars with exact labels: `0.0526` (`5.3 %`), `0.6246` (`62.5 %`, accent fill), `0.1066` (`10.7 %`), `0.2162` (`21.6 %`).
5. **Column 5 — Values `v_j` & weighted sum:**
   - `0.0526 × [0.5, 1.0]`
   - `+ 0.6246 × [2.0, 0.0]`
   - `+ 0.1066 × [1.0, 1.0]`
   - `+ 0.2162 × [1.5, 1.0]`
   - Arrow into final box: `out_3 = [1.7064, 0.3754]`.
- Bottom strip: `"Started at x_3 = [1.0, 1.0] → moved toward 'river' value [2.0, 0.0]. Verified vs F.scaled_dot_product_attention: max diff 1.19 × 10⁻⁷."`

---

## `ch-3-1-04.jsx` · Causal mask as a triangle (before vs after softmax)

Point: adding `−∞` strictly above the diagonal *before* softmax sets future weights to `0` while keeping every row sum at `1.0000`; zeroing *after* softmax breaks row sums and shrinks early outputs.

Two side-by-side panels using the 4-token sentence `["the", "river", "near", "bank"]` (rows = query, columns = key):

- **Left panel — Correct: add `−∞` before softmax:**
  - Small `4 × 4` mask grid `M`: lower triangle (including diagonal, 10 cells) labelled `0`; upper triangle (6 cells, diagonally hatched + shaded neutral grey) labelled `−∞` with badge `"future blocked"`.
  - Arrow `"scaled scores + M → softmax"` → `4 × 4` causal weight grid with shaded heatmap cells and exact 4-decimal numbers:
    - Row `"the"`: `1.0000`, `0.0000`, `0.0000`, `0.0000` | `sum = 1.0000`
    - Row `"river"`: `0.0558`, `0.9442`, `0.0000`, `0.0000` | `sum = 1.0000`
    - Row `"near"`: `0.1169`, `0.6845`, `0.1986`, `0.0000` | `sum = 1.0000`
    - Row `"bank"`: `0.0526`, `0.6246`, `0.1066`, `0.2162` | `sum = 1.0000`
  - Every `row sum = 1.0000` badge in positive/ok accent.
- **Right panel — Broken (Lab 3.1, 9c): zero after softmax (`weights.tril()`):**
  - `4 × 4` grid with exact broken weights:
    - Row `"the"`: `0.1362`, `0`, `0`, `0` | `sum = 0.1362` (error highlight)
    - Row `"river"`: `0.0416`, `0.7032`, `0`, `0` | `sum = 0.7447` (error highlight)
    - Row `"near"`: `0.0874`, `0.5118`, `0.1485`, `0` | `sum = 0.7477` (error highlight)
    - Row `"bank"`: `0.0526`, `0.6246`, `0.1066`, `0.2162` | `sum = 1.0000`
  - Callout arrow pointing to row 0: `"future tokens stole 86.4 % of the denominator before being zeroed → max output error 0.8638"`.

---

## `ch-3-1-05.jsx` · Matrix form of attention with tensor shapes

Point: all `T` queries run in parallel as matrix multiplications, and the `[T, T]` grid in the middle is where the `T²` cost lives.

Clean left-to-right block diagram showing proportional rectangles with explicit dimensions (`[T, d]` in bold, batched `[B, T, d]` underneath in muted text):

1. Input `X` `[T, d_model]` (`[B, T, d_model]`) splits into three parallel projection arrows:
   - `@ W_q [d_model, d_k]` → `Q [T, d_k]`
   - `@ W_k [d_model, d_k]` → `K [T, d_k]` → `transpose` → `Kᵀ [d_k, T]`
   - `@ W_v [d_model, d_v]` → `V [T, d_v]`
2. `Q [T, d_k]` and `Kᵀ [d_k, T]` meet at `@` (highlight matching inner dimension `d_k` in accent colour) → large square block **`scores [T, T]`** (`[B, T, T]`), outlined in warning/accent stroke with badge `"O(T²) memory & time"`.
3. Arrow `"÷ √d_k + M (causal) → softmax(dim = −1)"` → second square block **`weights [T, T]`** (`[B, T, T]`) drawn with lower-triangle shading.
4. `weights [T, T]` and `V [T, d_v]` meet at `@` (highlight matching inner dimension `T`) → **`output [T, d_v]`** (`[B, T, d_v]`).
- Bottom reference strip (exact `float16` single-head size, `2 B/elem`, `1 MB = 10⁶ B`, `1 GB = 10⁹ B`):
  - `T = 1,024`: `1,048,576 entries → 2.10 MB / head` (`201.3 MB` at `B = 8, 12 heads`)
  - `T = 8,192`: `67,108,864 entries → 134.22 MB / head` (`34.36 GB` at `B = 8, 32 heads`)

---

## `ch-3-1-06.jsx` · Multi-head attention (split, parallel heads, concat, `W_o`)

Point: multi-head attention slices `d_model` into `n_head` narrower heads so several relations run in parallel, then concatenates and mixes them with `W_o` at zero extra parameter cost.

Left-to-right flow illustrated with concrete numbers for **Lab 3.1 (`d_model = 64, n_head = 4, d_head = 16`)** and a secondary caption line for **GPT-2 small (`d_model = 768, n_head = 12, d_head = 64`)**:

1. `X [B, T, 64]` → three full linear layers `W_q, W_k, W_v` (`64 → 64`) → `Q, K, V [B, T, 64]`.
2. **Split (`view + transpose`):** slice width `64` into `4` stacked lanes (`head 0` to `head 3`), each carrying `q_h, k_h, v_h` of shape `[B, T, 16]` (combined tensor shape `[B, 4, T, 16]`). Label each lane with an illustrative role in italic muted text (e.g. `"head 0"`, `"head 1"`, `"head 2"`, `"head 3"` — note `"each head computes its own [T, T] weights"`).
3. Inside each lane: compact `"Scaled Dot-Product Attention"` box producing `weights_h [T, T]` and `head_out_h [B, T, 16]`. Combined weights tensor badge: **`[B, 4, T, T]`** (`"n_head× more attention-matrix memory"`).
4. **Concat (`transpose + view`):** merge the `4` lanes of width `16` side by side back into `[B, T, 64]`.
5. **Output projection `W_o` (`64 → 64`):** mixes information across all four heads → `output [B, T, 64]`.
- Bottom comparison bar:
  - `"Parameters (with biases): 4 d² + 4 d = 16,640 for BOTH n_head = 1 and n_head = 4 (GPT-2 small d = 768: 2,362,368)."`
  - `"Verified vs F.scaled_dot_product_attention: max diff 1.34 × 10⁻⁷."`

---

## `ch-3-1-07.jsx` · Measured naive attention time and memory vs `T`

Point: doubling sequence length `T` quadruples both memory and (once the processor is saturated) runtime — the `T²` wall measured on real hardware.

Reads `data/lab-3-1-attention/attention-scaling.csv` at build time (do not hardcode numbers by hand; columns `machine,device,T,B,n_head,d_head,ms,one_matrix_mb,two_matrices_mb,gpu_alloc_mb`).

Two side-by-side log–log panels sharing the x-axis `T` (log base-2, ticks at `128, 256, 512, 1024, 2048, 4096`):

- **Left panel — Median runtime (ms, log y-axis):**
  - Series 1 (`cpu`, solid line with circle markers): `0.57, 0.54, 4.14, 10.84, 39.37, 307.24 ms`.
  - Series 2 (`mps`, dashed line with square markers): `0.47, 0.82, 1.65, 3.76, 13.67, 54.96 ms`.
  - Annotate the `mps` jump `1,024 → 2,048 → 4,096` with `"3.6×, then 4.0× (slope = 2, O(T²))"` and the `T = 4,096` gap with `"MPS 5.6× faster than CPU"`.
- **Right panel — Memory (MB, log y-axis):**
  - Series 1 (`two_matrices_mb`: exact scores + weights `2 × B × H × T² × 4 B`, solid line with circle markers): `0.52, 2.10, 8.39, 33.55, 134.22, 536.87 MB`.
  - Series 2 (`gpu_alloc_mb`: measured `mps` allocated delta, dashed line with square markers): `0.66, 2.36, 8.91, 34.60, 136.31, 541.07 MB`.
  - Series 3 (`one_matrix_mb`: single `[1, 4, T, T]` matrix, dotted thin line): `0.26` to `268.44 MB`.
  - Annotate `T = 4,096`: `"541.1 MB measured vs 536.9 MB exact (scores + weights)"`.
- Footer note: `"Apple M1 (Darwin arm64), B = 1, n_head = 4, d_head = 64, float32, PyTorch 2.15.0; median of 15 runs (5 for T ≥ 2048) after 5 warm-up runs."`

---

## Explorer: `attention.jsx` · Interactive 8-token attention head

Lives at `book/vol-3/explorers/attention.jsx` with build-time props generated from `data/lab-3-1-attention/attention-weights.json` (into `book/vol-3/explorers/attention.props.json`). Modelled on `book/vol-1/explorers/neuron.jsx` and `book/vol-2/explorers/softmax.jsx` (same layout, `explorer-*` CSS classes, `var(--cds-*)` tokens only, server-rendered + hydrated).

- **Data loaded from `attention-weights.json`:**
  - `tokens`: `["The", "river", "rose", "and", "flooded", "the", "muddy", "bank"]` (`T = 8`).
  - `d_k = 4`, `default_scale = 2.0` (`√4`).
  - `scores_raw`: `8 × 8` matrix of exact dot products `Q @ Kᵀ`.
- **State:**
  - `queryIndex`: integer `0..7`, default `7` (`"bank"`).
  - `causal`: boolean, default `true`.
  - `scale`: float, range `0.2` to `6.0`, step `0.1`, default `2.0` (`√d_k`).
- **Live computation (exact max-subtracted softmax in JS):**
  - For row `i = queryIndex`, let `allowed(j) = (!causal) || (j <= i)`.
  - For allowed keys, `s_j = scores_raw[i][j] / scale`; for masked keys, `s_j = -Infinity` (`w_j = 0`).
  - `m = max(s_j over allowed j)`; `w_j = exp(s_j - m) / sum(exp(s_k - m))` for allowed `j`, else `0`.
  - Compute two live readouts:
    - `max weight` (highlights saturation as `scale → 0.2`)
    - `effective tokens = e^H` where `H = −Σ w_j log w_j` over non-zero weights (callback to Ch 2.3's perplexity readout).
- **Controls:**
  - **Token selector strip:** 8 clickable buttons (`role="button"`, `aria-pressed`) showing the sentence `The | river | rose | and | flooded | the | muddy | bank` with index subscripts `0..7`; clicking any token selects it as the active query `i`.
  - **Causal mask toggle** (checkbox): `"Causal mask (block future tokens j > i)"`, default checked.
  - **Scale slider (`÷ scale`, default `√d_k = 2.0`):** `<input type="range" min="0.2" max="6.0" step="0.1">` with `<output>` showing current value and quick-jump note `"1.0 = unscaled · 2.0 = √d_k"`.
  - **Reset button:** restores `queryIndex = 7 ("bank")`, `causal = true`, `scale = 2.0`.
- **Visualisations:**
  1. **Active query attention bar chart (primary view):** 8 vertical or horizontal bars (one per key token `0..7`), y-axis fixed `0` to `1`, exact 4-decimal value printed on each bar. Masked future keys (`j > i` when `causal = true`) appear as hatched empty outlines labelled `"masked (−∞)"`.
  2. **Compact `8 × 8` full heatmap** alongside or beneath the bars: each cell shaded by live `w_{r,c}` under the current `causal` and `scale` settings, with the active query row `queryIndex` outlined in the accent colour and clickable to switch `queryIndex`.
  3. **Inspector line:** shows `query: "<tok>" (pos i)`, raw dot products `q_i · k_j` and scaled scores `÷ scale` for the top key and selected key, and confirms `row sum = 1.0000`.
- **Exact checkpoint values (to verify implementation):**
  - `queryIndex = 7 ("bank")`, `causal = true`, `scale = 2.0`: `[0.0210, 0.3979, 0.0549, 0.0215, 0.2667, 0.0210, 0.1084, 0.1084]`.
  - `queryIndex = 7 ("bank")`, `causal = true`, `scale = 1.0` (unscaled): `"river"` `0.6152`, `"flooded"` `0.2764`.
  - `queryIndex = 7 ("bank")`, `causal = true`, `scale = 0.5` (saturated): `"river"` `0.8242`, `"flooded"` `0.1664`, five tokens `< 0.005`.
  - `queryIndex = 7 ("bank")`, `causal = true`, `scale = 4.0` (flattened): `"river"` `0.2547`, `"flooded"` `0.2085`, `"muddy"` `0.1330`, `"bank"` `0.1330`.
  - `queryIndex = 5 ("the")`, `scale = 2.0`: with `causal = true`, `"bank"` (pos 7) is `0.0000` (masked); with `causal = false`, `"bank"` jumps to `0.3377`.
- **Accessibility:** works at 360 px width; all controls native labelled HTML inputs; live readouts use `aria-live="polite"`; masked cells distinguished by hatch pattern and text label, never colour alone.

---

## `lab-3-1-01.jsx` · What you will build (Lab 3.1)

Point: Lab 3.1 walks from a 4-token attention calculation by hand through PyTorch multi-head attention and `T²` benchmarking to three real attention breakages.

A left-to-right pipeline of five stage boxes, each with a title, one-line action, and a real result badge from Lab 3.1's executed run:

1. **4-token attention by hand** — `["the", "river", "near", "bank"]` in Python loops, then matrices — badge `"bank → river: 0.6246 · diff vs SDPA 1.19e-07"`.
2. **Variance scaling (`√d_k`)** — sweep `d_k = 2 … 512`, save `scaling-variance.csv` — badge `"std(q·k): 1.36 → 22.71 · scaled: ~1.00"`.
3. **Multi-head module** — `CausalMultiHeadAttention(64, 4)` vs `F.scaled_dot_product_attention` — badge `"16,640 params (= 1 head) · diff 1.34e-07"`.
4. **`T²` time & memory** — `T = 128 … 4,096` (`cpu` + `mps`), save `attention-scaling.csv` + `attention-weights.json` — badge `"T=4096: 54.96 ms, 541.1 MB (mps)"`.
5. **Failure playground** — three stacked diagnostic cards:
   - `9a` `"No causal mask → loss 0.0001, acc 100.0 % on random tokens"`
   - `9b` `"No ÷√d_k (d=512) → max_w 1.000000, ||grad|| 1.30e-14"`
   - `9c` `"Mask after softmax → row sums [0.136, 0.745, 0.748, 1.0]"`

Footer line: `"Runs on: CPU, mps or cuda; Kaggle / Colab: PyTorch preinstalled."`
