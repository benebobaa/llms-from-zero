# Diagram specs · Chapter 3.2 · The Transformer Block

The illustrator draws only what is written here. Every number below comes from `book/vol-3/ch-3-2.md`,
from Lab 3.2's executed run, or from `data/lab-3-2-block/*.csv`. Colours are `var(--cds-*)` tokens only.
House style: match `book/vol-1/diagrams/ch-1-3-*.jsx` and `book/vol-2/diagrams/ch-2-3-*.jsx` (same fonts,
stroke widths, arrowheads, caption position). Never encode information by colour alone (use distinct dash
styles, markers, and direct labels). Every diagram includes a plain-text `aria-label` / `<title>` stating
its one point.

---

## ch-3-2-01 · Ch 3.2 at a glance (concept map)

Point: attention alone cannot be stacked deep; wrapping it in residual connections, LayerNorm, an MLP, and
position information produces the repeatable block behind every GPT.

Left to right, five boxes joined by arrows, each with a one-line label and a "part N" tag:

1. **Pre-norm block** (`x → LN → Attn → + → LN → MLP → +`; preserves `[B, T, d_model]`) — tag "part 1".
2. **Residual highway** (`y = x + f(x)` → `+1` gradient path; stays flat across 2 → 32 blocks) — tag "part 2".
3. **LayerNorm** (per-token across `dim = -1`: zero mean, unit var, learnable `γ, β`; stops explosion) — tag "part 3".
4. **Position info** (attention is order-blind; GPT-2 learned `wpe` vs modern RoPE 2-D rotation) — tag "part 4".
5. **Parameter budget** (one GPT-2 small block = `7,087,872` — 66.63 % MLP, 33.33 % attn; full model `124,439,808`) — tag "part 5".

Below the row, a thin band "In production": `RMSNorm · SwiGLU · RoPE · GQA` — small swaps inside the same
pre-norm residual spine. A small dashed arrow at the left labelled "from Ch 3.1 (multi-head attention) &
Ch 1.3 (MLP)" and an arrow at the right labelled "Ch 3.3: stack N blocks → Tiny GPT". No other numbers.

---

## ch-3-2-02 · One pre-norm Transformer block with the residual stream

Point: the residual stream runs straight from input to output while attention and the MLP read a
LayerNormed copy and add their updates back in; pre-norm keeps the highway unobstructed.

Two side-by-side panels (Panel A wide, ~68 % width; Panel B narrow, ~32 % width).

**Panel A — Pre-norm Transformer block (GPT-2), bottom-to-top flow with concrete shapes (`B=2, T=8, d=64, H=4`):**

- Draw a thick vertical **residual stream** spine on the left running straight bottom-to-top, passing
  through two circled `+` addition nodes with zero other boxes on the spine. Label the spine "residual
  stream (`[2, 8, 64]`, unobstructed `+1` highway)".
- Bottom input label: `x  [2, 8, 64]`.
- **Sublayer 1 branch** (forks right off the spine, loops back into the first `+` node):
  - Box `LayerNorm 1` (`[2, 8, 64]`)
  - Box `Multi-Head Attention` (`Q/K/V [2, 4, 8, 16]` → `scores [2, 4, 8, 8]` → `concat + w_o [2, 8, 64]`),
    small tag "mixes across tokens".
  - Arrow into first `+` node on the spine; label above `+`: `x_1 = x + Attn(LN1(x))  [2, 8, 64]`.
- **Sublayer 2 branch** (forks right off the spine above `x_1`, loops back into the second `+` node):
  - Box `LayerNorm 2` (`[2, 8, 64]`)
  - Box `MLP (d → 4d → d, GELU)` (`fc1 [2, 8, 256]` → `GELU` → `fc2 [2, 8, 64]`), small tag "transforms
    each token independently".
  - Arrow into second `+` node on the spine; top output label: `x_2 = x_1 + MLP(LN2(x_1))  [2, 8, 64]`.
- Bracket on the right spanning the whole block: "repeat `N` times (`N = 12` in GPT-2 small), then final `ln_f`".

**Panel B — Pre-norm vs Post-norm (compact schematic comparison):**

- Top mini-diagram **"Pre-norm (GPT-2)"**: straight vertical spine through `+`, with `LN` sitting on the
  side branch (`x + f(LN(x))`). Highlight the spine in the accent colour: "clean highway".
- Bottom mini-diagram **"Post-norm (2017 Transformer)"**: `LN` sits *on* the spine right after `+`
  (`LN(x + f(x))`). Highlight the `LN` box on the spine with a warning/secondary marker: "every gradient
  passes through `LN`".

---

## ch-3-2-03 · Residual connections as a gradient highway

Point: addition copies gradients straight back (`×1`), so the loss signal reaches layer 1 directly instead
of being multiplied through 64 serial sublayers.

Two stacked horizontal diagrams (left = Layer 1 / `x_0`, right = Loss `L`, backward arrows running right
to left in the accent colour):

**Top — With residual connections (`y = x + f(x)`):**

- Chain of 4 schematic blocks (labelled `Block 1`, `Block 2`, `…`, `Block 32`) along a thick horizontal
  highway line passing through circled `+` junctions.
- Draw a bold backward arrow directly along the top highway from `∂L/∂x_32` straight back to `x_0`,
  labelled **`× 1` at every `+` (direct highway)**.
- Draw smaller curved backward arrows dipping through each `f_l` branch, labelled `+ ∂f_l/∂x_l`.
- Equation callout: `∂L/∂x_0 = ∂L/∂x_L + Σ (branch terms)`.
- Result badge (from Lab 3.2, `L = 32`): "`‖∂L/∂x‖ = 6.70e-02`, `‖∂L/∂W_q0‖ = 3.61e-02` — flat from 2 to 32 blocks".

**Bottom — Without residual connections (`y = f(x)`):**

- Same chain of `Block 1 → Block 2 → … → Block 32` with NO skip highway line.
- Backward arrow snakes *through* every sublayer box, visibly shrinking in stroke width from right to left,
  labelled `× (∂f_32/∂x) × … × (∂f_1/∂x)` (64 serial multiplications).
- Result badges (from Lab 3.2, `L = 32`):
  - "no residuals (+ LN): `‖∂L/∂W_q0‖ = 4.54e-10` (down 8 orders of magnitude)"
  - "no residuals, no LN: `‖∂L/∂x‖ = 0.00`, `‖∂L/∂W_q0‖ = 0.00` (float32 underflow)"

---

## ch-3-2-04 · Measured gradient norms and activation std vs depth

Point: residuals prevent vanishing gradients and LayerNorm prevents exploding activations; only having both
stays flat from 2 to 32 blocks.

Reads `data/lab-3-2-block/grad-vs-depth.csv` at build time (columns
`variant,depth,act_std,grad_input,grad_wq0,grad_block0,grad_blockL`; 20 rows: 4 variants × 5 depths
`2, 4, 8, 16, 32`). Do not retype the numbers.

Three side-by-side panels sharing the x-axis (`depth` on a log base-2 scale with ticks `2, 4, 8, 16, 32`,
axis label "depth (number of blocks)") and one shared legend at top with **both** distinct colours AND
distinct markers/line styles:

- `res_and_ln` ("Pre-norm + residual"): solid line, filled circle.
- `no_res_with_ln` ("No residual + LN"): dashed line, hollow square.
- `res_no_ln` ("Residual, no LN"): dash-dot line, triangle.
- `no_res_no_ln` ("No residual, no LN"): dotted line, diamond.

Panels:

1. **Left — Layer-1 attention query gradient `‖∂L/∂W_q0‖` (log y-axis from `1e-14` to `1e+1`):**
   - For exact `0.0` entries (`no_res_no_ln` at `L = 16` and `32`), plot an open downward-pointing marker on
     a dashed bottom baseline labelled "`0.0` (float32 underflow)" so the reader never misreads `0` as `1e-14`.
   - Direct callouts at `L = 32`: `res_and_ln` "`3.61e-02` (flat)", `res_no_ln` "`2.52` (exploding)",
     `no_res_with_ln` "`4.54e-10` (collapsed)", `no_res_no_ln` "`0.0` (underflow)".
2. **Middle — Input gradient `‖∂L/∂x‖` (log y-axis from `1e-22` to `1e+1`):**
   - Same bottom baseline for `no_res_no_ln` at `L = 32` (`0.0`).
   - Direct callouts at `L = 32`: `res_and_ln` "`6.70e-02`", `res_no_ln` "`4.37`", `no_res_with_ln` "`9.22e-03`".
3. **Right — Final activation std `act_std` (log y-axis from `1e-2` to `2e+1`):**
   - Dashed horizontal reference line at `1.0` labelled "unit scale".
   - Direct callouts at `L = 32`: `res_no_ln` "`10.65` (exploding)", `res_and_ln` "`1.99` (tame)",
     `no_res_with_ln` "`0.21`", `no_res_no_ln` "`0.04`".

Footer note in small text: "`d_model = 64, n_head = 4`, batch 4, seq 16, cross-entropy (`V = 100`), PyTorch default init, `seed = 0`."

---

## ch-3-2-05 · LayerNorm worked step by step on `x = [3, 9, 11, 17]`

Point: LayerNorm centres and rescales each token vector across its own features (`dim = -1`), making the
normalised output invariant to overall scale or shift, then applies learnable `γ` and `β`.

Two panels (top = worked arithmetic pipeline; bottom = side-by-side inset comparing invariance and
`dim = -1` vs `dim = 0`).

**Top — Step-by-step pipeline on 4-element vector (horizontal boxes with 4 small cells each):**

1. **Input `x`:** `[3.0, 9.0, 11.0, 17.0]` → side callout: `μ = (3+9+11+17)/4 = 10.0`.
2. **Centre `x − μ`:** `[−7.0, −1.0, +1.0, +7.0]` → side callout: `σ² = (49+1+1+49)/4 = 25.0`, `√(σ² + 10⁻⁵) = 5.000001`.
3. **Normalise `x̂ = (x − μ)/σ`:** `[−1.4, −0.2, +0.2, +1.4]` → check badge: "mean `0.0`, var `1.0`".
4. **Affine `γ · x̂ + β`** (with `γ = [2.0, 0.5, 1.0, 1.5]`, `β = [0.0, 1.0, −0.5, 0.25]`): `[−2.8, +0.9, −0.3, +2.35]`.

**Bottom-left inset — Scale & shift invariance (from Lab 3.2):**

- Three stacked input strips `[3, 9, 11, 17]`, `10·x = [30, 90, 110, 170]`, and `x + 100 = [103, 109, 111, 117]`
  all with arrows converging into one box `[−1.4, −0.2, +0.2, +1.4]` labelled "same `x̂` (`max diff ≤ 3.58e-07`)".

**Bottom-right inset — Feature dim (`dim = -1`) vs batch dim (`dim = 0`):**

- Draw a small `[B, d]` grid of 3 token rows × 4 feature columns.
- Highlight **one horizontal row** in accent colour: "LayerNorm (`dim = -1`): per token — works at `B = 1`, zero leak".
- Highlight **one vertical column** in error/dashed style: "Wrong dim / BatchNorm (`dim = 0`): across batch — collapses to `0` at `B = 1` (Lab 3.2 9b)".

---

## ch-3-2-06 · Position information: order blindness, learned `wpe`, and 2-D RoPE

Point: without position info, attention cannot distinguish `"dog bites man"` from `"man bites dog"`; GPT-2
adds a learned table `wpe`, while RoPE rotates `(Q, K)` pairs so dot products depend only on relative
distance `m − n`.

Three panels side by side (equal width, clean vertical dividers):

**Panel A — Order blindness (no position info):**

- Top row: token boxes `dog` · `bites` · `man` feeding into `TransformerBlock (unmasked)` → output vectors
  tagged `v_dog`, `v_bites`, `v_man`.
- Bottom row: swapped input `man` · `bites` · `dog` feeding into the same block → output vectors tagged
  `v_man`, `v_bites`, `v_dog`.
- Callout badge (from Lab 3.2): "identical outputs up to swap (`max diff = 1.19e-07`); even with causal mask,
  final `.` diff = `5.96e-08`".

**Panel B — Learned absolute positions (GPT-2):**

- Input token vectors `wte["dog"]`, `wte["bites"]`, `wte["man"]` added element-wise (`+`) to rows `wpe[0]`,
  `wpe[1]`, `wpe[2]` drawn from a small `[1024 × 768]` table.
- Callout badge (from Lab 3.2): "symmetry broken (`diff = 2.0076` unmasked, `0.1442` causal `.`)".
- Footnote: "fixed max length `T_max = 1,024`".

**Panel C — Rotary Position Embeddings (RoPE, 2-D worked example, `θ = 30°`):**

- Two unit circles stacked vertically (or side-by-side mini circles), both with `q = k = [1, 0]` rotated:
  - Circle 1: **`m = 3, n = 1` (`m − n = 2`)** — arrow `q_rot` at `90°` (`[0.000, 1.000]`), arrow `k_rot`
    at `30°` (`[0.866, 0.500]`), arc between them labelled **`60°`**, dot product **`0.5000`**.
  - Circle 2: **`m = 5, n = 3` (`m − n = 2`)** — arrow `q_rot` at `150°` (`[-0.866, 0.500]`), arrow `k_rot`
    at `90°` (`[0.000, 1.000]`), arc between them labelled **`60°`**, dot product **`0.5000`**.
- Footnote: "applied to `Q` and `K` only; 0 extra parameters; depends only on `m − n`".

---

## ch-3-2-07 · Parameter breakdown of GPT-2 small

Point: two-thirds of a Transformer block's weights live in its MLP, and across GPT-2 small the 12 blocks
hold 68.35 % of all 124,439,808 parameters while tied token embeddings hold 31.02 %.

Reads `data/lab-3-2-block/param-breakdown.csv` at build time (columns `scope,component,formula,params,pct`;
7 rows: 3 for `scope = block`, 4 for `scope = model`). Do not retype the numbers.

Two stacked horizontal stacked-bar + table panels:

**Top panel — One GPT-2 small block (`d = 768`, total `7,087,872` = `12d² + 13d`):**

- One full-width horizontal segmented bar split proportionally:
  - **MLP (`8d² + 5d`)**: `4,722,432` (**66.63 %**) — widest segment, hatched/solid fill 1.
  - **Attention (`4d² + 4d`)**: `2,362,368` (**33.33 %**) — fill 2.
  - **Two LayerNorms (`4d`)**: `3,072` (**0.04 %**) — thin sliver at the right with a leader line so it stays
    legible.
- Compact aligned label row beneath the bar showing formula, exact count, and percent for each segment.

**Bottom panel — Whole GPT-2 small model (`L = 12, V = 50,257, T_max = 1,024`, tied `lm_head`, total `124,439,808`):**

- One full-width horizontal segmented bar split proportionally:
  - **12 Transformer blocks**: `85,054,464` (**68.35 %**) — fill 1.
  - **Token embeddings `wte` (tied with `lm_head`)**: `38,597,376` (**31.02 %**) — fill 2.
  - **Position embeddings `wpe`**: `786,432` (**0.63 %**) — thin sliver with leader line.
  - **Final LayerNorm `ln_f`**: `1,536` (**0.001 %**) — hairline with leader line.
- Footer note: "Verified in Lab 3.2 with PyTorch (`meta` device) + closed-form formula; matches published `124,439,808` (diff = 0)."

---

## lab-3-2-01 · What you will build

Point: Lab 3.2 builds one GPT-2 block from `nn.Linear` pieces, runs four measurements on it (LayerNorm,
depth gradients, position/RoPE, GPT-2 parameter count), and diagnoses three breakages.

A left-to-right pipeline of five stage boxes, each with a title, one line of what the reader builds/runs,
and a small result badge taken directly from Lab 3.2's executed output:

1. **LayerNorm by hand** — "implement `dim = -1` norm (`unbiased=False`) on `[3, 9, 11, 17]`" — badge
   "`[-1.4, -0.2, 0.2, 1.4]`, diff `1.19e-07` vs PyTorch".
2. **TransformerBlock** — "pre-norm `Attn + MLP` from `nn.Linear` only (no `nn.Transformer`)" — badge
   "`[2, 8, 64] → [2, 8, 64]`, `49,984` params".
3. **Depth sweep (2 → 32)** — "4 ablations of residual × LayerNorm → `grad-vs-depth.csv`" — badge
   "`res+ln` flat (`3.61e-02`); no res `4.54e-10`; neither `0.0`".
4. **Position & GPT-2 count** — "permutation test, 2-D RoPE (`θ = 30°`), GPT-2 small `meta` count" — badge
   "RoPE `dot = 0.5000`; GPT-2 `124,439,808` params".
5. **Failure playground** — three stacked cards, each with label + one-line symptom:
   - `9a`: "no residuals at depth 32 → `‖dw_q0‖` drops to `4.54e-10` (or `0.0`)"
   - `9b`: "norm over `dim = 0` → `B = 1` collapses to `0.0` (mismatch `2.7280`)"
   - `9c`: "no position info → `dog bites man` == `man bites dog` (`diff ≤ 1.19e-07`)"

Footer line: "Runs on: CPU, `mps` or `cuda`; Kaggle / Colab: PyTorch preinstalled." No other numbers.
