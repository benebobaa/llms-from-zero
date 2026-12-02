# Diagram and Explorer Specs — Chapter 2.3 (Softmax, Cross-Entropy and Sampling)

All numbers below come directly from `book/vol-2/ch-2-3.md` and are verified by `.work/check-ch-2-3.py`. Do not round them differently. Token labels keep their leading space inside quotes (`" time"`, `" day"`, `" sunny"`, `" little"`, `" banana"`). Use `var(--cds-*)` palette tokens only (matching `book/vol-1/diagrams/`): one accent colour for the highlighted / true token throughout, neutral grey for context.

---

## `ch-2-3-01.jsx` · Ch 2.3 at a glance

A left-to-right concept map in two lanes sharing a start:

- **Start:** box `"logits: one score per vocabulary entry (50,257 for GPT-2)"` → arrow `"softmax (exp, normalise)"` → box `"probabilities p (sum to 1)"`.
- **Small note attached to softmax:** `"subtract the max first (exact, prevents overflow)"`.
- **Upper lane, labelled Training:** `"cross-entropy: −log p(true token)"` → `"gradient: p − onehot"` → `"backprop into weights (Ch 1.2)"`. Small note on cross-entropy: `"starts at log V = 10.825; perplexity = e^loss"`.
- **Lower lane, labelled Generation:** `"temperature ÷ T"` → `"top-k / top-p"` → `"draw one token"` → `"append and repeat (Ch 0.1)"`.

---

## `ch-2-3-02.jsx` · Softmax in two steps

Three aligned bar charts side by side, same five tokens on the x-axis in order: `" time"`, `" day"`, `" sunny"`, `" little"`, `" banana"`.

- **Chart 1 (`logits z`):** bars at `4.0`, `2.5`, `2.0`, `1.0`, `−1.0` (`" banana"` extends below a visible zero line). Small annotation between `" time"` and `" day"`: `"gap 1.5"`.
- **Arrow:** `"exp"`.
- **Chart 2 (`e^z`):** bars at `54.598`, `12.182`, `7.389`, `2.718`, `0.368`, with a bracket labelled `"sum = 77.256"`.
- **Arrow:** `"÷ 77.256"`.
- **Chart 3 (`p = e^z ÷ 77.256`):** bars at `0.7067`, `0.1577`, `0.0956`, `0.0352`, `0.0048`, y-axis `0` to `1`, label `"sum = 1"`. Small annotation between `" time"` and `" day"`: `"ratio e^1.5 = 4.48"`.
- **Footer note:** `"Add +10 to every logit → Chart 3 does not change (shift invariance)"`.

---

## `ch-2-3-03.jsx` · Overflow in float16 versus subtracting the maximum

Two stacked sections: a threshold strip on top and a two-row comparison on `[12, 14, 11]` below.

- **Top strip (number line of logit `z` from `−10` to `100`):**
  - Green safe zone for `z ≤ 0` (`e^z ∈ (0, 1]`).
  - Red vertical marker at `z = 11.09` labelled `"float16 overflows past 11.0899 (e^z > 65,504)"`.
  - Red vertical marker at `z = 88.72` labelled `"float32 & bfloat16 overflow past 88.72 (e^z > 3.4 × 10³⁸)"`.
- **Row 1 (red outline, title `"naive softmax([12, 14, 11]) in float16"`):**
  `[12, 14, 11]` → `e^z` → `[inf, inf, 59,872]` → `sum = inf` → `÷ inf` → `[NaN, NaN, 0]`.
- **Row 2 (green outline, title `"subtract the max (m = 14)"`):**
  `[12, 14, 11]` → `z − 14` → `[−2, 0, −3]` → `e^(z − 14)` → `[0.1353, 1.0000, 0.0498]` (annotate `1.0000` with `"sum ≥ 1 guaranteed"`) → `÷ 1.1851` → `[0.1142, 0.8438, 0.0420]`.
- **Caption line inside figure:** `"exact algebra: e^−14 cancels top and bottom (pure float16 rounds p to 0.1142, 0.8433, 0.0420)"`.

---

## `ch-2-3-04.jsx` · From loss to perplexity

Two parallel horizontal number lines aligned vertically:

- **Top line (`average loss, natural log`):** `0` to `11`, with marked points at `0.347`, `2.0`, `3.0`, `10.825`.
  - Label `10.825`: `"untrained model, uniform over GPT-2's 50,257 tokens (log 50,257)"`.
  - Label `0.347`: `"our example if ' time' was true"`.
  - Arrow pointing left along the top line: `"training moves this way"`.
- **Bottom line (`perplexity = e^loss · effective choices`):** directly under each point: `1.41`, `7.4`, `20.1`, `50,257`.
- **Footer note:** `"compare perplexities only between models sharing a tokenizer"`.

---

## `ch-2-3-05.jsx` · The gradient as pushes (`p − onehot`)

The five-token example with true next token `" day"` highlighted in the accent colour:

- **Top row (`probabilities p`):** bars `0.7067`, `0.1577`, `0.0956`, `0.0352`, `0.0048`.
- **Middle row (`onehot(" day")`):** bars `0`, `1`, `0`, `0`, `0`.
- **Bottom row (`gradient p − onehot`):** signed bars around a zero line: `+0.7067`, `−0.8423`, `+0.0956`, `+0.0352`, `+0.0048`.
- **Update arrows (opposite sign to gradient, showing gradient descent `z ← z − lr × grad`):**
  - Large upward arrow on `" day"` labelled `"pulled up by 1 − p = 0.8423"`.
  - Large downward arrow on `" time"` labelled `"pushed down by p = 0.7067"`.
  - Small downward arrows on `" sunny"`, `" little"`, `" banana"`.
- **Footnotes inside figure:**
  - `"the five gradient values sum to 0"`.
  - `"at step zero (V = 50,257): −0.99998 on the right token, +0.00002 on each wrong token"`.

---

## `ch-2-3-06.jsx` · Sampling filters on the five-token example

Matches the chapter caption (`logits → ÷T → softmax, then top-k (k = 2) or top-p (p = 0.9), renormalised to draw`) with zero contradiction:

- **Shared left trunk (each stage shows 5 small bars):**
  1. `logits z`: `4.0`, `2.5`, `2.0`, `1.0`, `−1.0`.
  2. `÷ T (T = 1 here)`: unchanged.
  3. `softmax p`: `0.7067`, `0.1577`, `0.0956`, `0.0352`, `0.0048`.
- **Two alternative filter branches forking from `softmax p` (removed tokens drawn as empty dashed outlines):**
  - **Branch A (`top-k, k = 2`):** keeps `" time"` (`0.8176`) and `" day"` (`0.1824`); `" sunny"`, `" little"`, `" banana"` empty. Note: `"kept 0.8644 → renormalised"`.
  - **Branch B (`top-p, p = 0.9`):** running-total strip `0.7067 → 0.8644 → 0.9601` with a dashed threshold marker where it crosses `0.9` at `" sunny"`; surviving bars `" time"` (`0.7361`), `" day"` (`0.1643`), `" sunny"` (`0.0996`); `" little"`, `" banana"` empty. Note: `"kept 0.9601 → renormalised"`.
- **Both branches terminate** at a small die icon labelled `"draw one token (CDF)"`.
- **Side panel (`effect of temperature T`):** two compact bar charts of the same logits after `÷ T → softmax`:
  - `T = 0.5 ("sharper")`: `0.9340`, `0.0465`, `0.0171`, `0.0023`, `0.00004`.
  - `T = 2.0 ("flatter")`: `0.4661`, `0.2202`, `0.1715`, `0.1040`, `0.0383`.

---

## `ch-2-3-07.jsx` · Tensor shapes from token IDs to one loss number

A vertical (or clean left-to-right) stack of tensor blocks sized roughly in proportion to their last dimension, for a GPT-2 small training batch (`batch = 8`, `seq = 1,024`, `d_model = 768`, `V = 50,257`):

1. `token IDs`: `[8, 1024]` (integers).
2. `embeddings`: `[8, 1024, 768]` (Ch 2.2).
3. Grey box `transformer blocks (Vol 3)` preserving `[8, 1024, 768]`.
4. `output linear layer`: weight `[768, 50,257] = 38.6 M weights` (`31.0%` of 124.4M, tied with embeddings; `77 M FLOP / token`).
5. `logits`: `[8, 1024, 50,257]` — visibly largest block, highlighted in accent colour, labelled `"411.7 M values · 1.65 GB in float32 (+ 1.65 GB gradient)"`.
6. `reshape`: `logits.reshape(-1, 50257) → [8,192, 50,257]` paired with side input `targets.reshape(-1) → [8,192]` (input tokens shifted left by 1).
7. `F.cross_entropy` → `"one scalar: mean loss over 8,192 predictions"`.
- **Side callout:** `"inference scores only the last position: [1, 50,257] ≈ 201 KB in float32 (output matrix still in VRAM)"`.

---

## `ch-2-3-08.jsx` · Float32 logits memory versus a 12 GB RTX 3060

A horizontal bar chart comparing the `[batch, seq, V]` `float32` logits tensor footprint (4 bytes per element, `1 GB = 10⁹ bytes`) against a 12 GB GPU:

- **Bars (exact values):**
  - `8 × 1,024 · V = 50,257 (GPT-2)` → `1.65 GB`
  - `8 × 1,024 · V = 200,000` → `6.55 GB`
  - `8 × 2,048 · V = 128,256 (Llama 3)` → `8.41 GB`
  - `16 × 2,048 · V = 200,000` → `26.21 GB`
- **Reference line:** dashed vertical line at `12 GB` labelled `"RTX 3060 total VRAM (12 GB)"`, showing that a single large-vocabulary logits tensor can consume most or more than double the entire GPU before weights, activations, or gradients are counted.
- **Footnote:** `"logits tensor only; backprop needs another tensor of the same size for the gradient"`.

---

## `softmax.jsx` · Interactive explorer

Lives at `book/vol-2/explorers/softmax.jsx`.

- **Controls:**
  - Five sliders for the five tokens (`" time"`, `" day"`, `" sunny"`, `" little"`, `" banana"`), range `−5.0` to `+10.0`, step `0.1`, defaults `4.0, 2.5, 2.0, 1.0, −1.0`.
  - Temperature slider `T` from `0.05` to `3.0`, step `0.05`, default `1.0`, plus a `"greedy (T = 0)"` toggle placing `1.0000` on the argmax token.
  - `"top-k"` toggle with `k` from `1` to `5` (default off; `k = 2` when enabled).
  - `"top-p"` toggle with `p` from `0.05` to `1.00`, step `0.05` (default off; `p = 0.90` when enabled).
  - Action buttons: `"add +10 to all logits"` (expands slider upper bound dynamically if needed) and `"reset"`.
- **Display:**
  - Five probability bars, y-axis fixed `0` to `1`, each printed to 4 decimals. Tokens removed by `top-k` or `top-p` appear as empty outlines at their pre-filter height, with renormalised survivors filled.
  - Live formula readout for the selected token using max-subtraction (`m = max(z)`): shows shifted logit `z_i − m` (always `≤ 0`), `e^((z_i − m) / T) ÷ sum = p_i`.
  - Readout `"effective choices = e^H"` where `H = −Σ p_i log p_i` over the active distribution, with one-line label `"the perplexity of this distribution"`.
- **Sampling panel:**
  - `"Sample 100"` button drawing 100 tokens with the active settings via a seeded PRNG (seed input field, default `42`), displaying empirical frequencies as thin bars beside the probability bars plus the last 20 draws as text.
- **Exact checkpoint values (default logits `[4.0, 2.5, 2.0, 1.0, −1.0]`):**
  - `T = 1.0`, no filters: `0.7067, 0.1577, 0.0956, 0.0352, 0.0048`; `e^H = 2.47`.
  - `T = 0.5`, no filters: `0.9340, 0.0465, 0.0171, 0.0023, 0.0000` (exact `0.00004`); `e^H = 1.34`.
  - `T = 2.0`, no filters: `0.4661, 0.2202, 0.1715, 0.1040, 0.0383`; `e^H = 3.86`.
  - `T = 3.0`, no filters: `0.3736, 0.2266, 0.1918, 0.1374, 0.0706` (`" banana"` ~7.1% → ~7 in 100 draws); `e^H = 4.40`.
  - `T = 3.0`, `top-p = 0.90`: first 4 tokens sum to `0.9294 ≥ 0.90`, cutting `" banana"` out; survivors renormalise to `0.4020, 0.2438, 0.2064, 0.1479`.
  - `T = 1.0`, `top-k = 2`: `0.8176, 0.1824`.
  - `T = 1.0`, `top-p = 0.90`: `0.7361, 0.1643, 0.0996`.
