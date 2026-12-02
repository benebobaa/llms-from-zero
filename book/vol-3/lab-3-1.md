# Lab 3.1 · Attention

**Goal:** compute scaled dot-product attention by hand on a 4-token sentence (printing every intermediate matrix), verify single-head and multi-head causal self-attention against `F.scaled_dot_product_attention`, measure how naive attention runtime and memory scale from `T = 128` to `4,096`, visualise one head on an 8-token sentence (saving its weights as JSON for the Ch 3.1 explorer), and break attention three ways.

**Time:** about 2.5 hours. **Runs on:** any laptop (CPU, plus the Apple GPU `mps` or an NVIDIA GPU `cuda` when present); also Kaggle or Colab, where PyTorch is preinstalled. On a laptop, run it with `uv run --with torch --with matplotlib jupyter lab` (or install `torch` and `matplotlib` into your own environment).

**Versions tested:** Python 3.12.10, PyTorch 2.15.0, matplotlib 3.11.2 on Apple M1 (`cpu` and `mps`), executed headless on 2026-11-30.

{{diagram lab-3-1-01.jsx | What you will build}}

{{notebook notebooks/lab-3-1-attention.ipynb | Lab 3.1 · Attention}}

## Steps

The notebook walks through each step with code you run and change. In outline:

1. **Predict first.** Before running anything, write down how many entries are masked out in a `4 × 4` causal matrix, how `std(q · k)` grows from `d_k = 2` to `512`, by what factor naive attention time and memory grow when `T` doubles, and whether leaving out the causal mask on random tokens keeps loss near `log 16` or collapses it toward `0`.
2. **By hand (4-token example).** Build `X`, `W_q`, `W_k`, `W_v` for `["the", "river", "near", "bank"]`, compute `Q`, `K`, `V`, raw scores `Q Kᵀ`, scaled scores `÷ √2`, causal softmax weights, and output `weights @ V` first with plain Python loops, then with matrices, and verify both against `F.scaled_dot_product_attention`.
3. **Scaling by `√d_k`.** Measure `std(q · k)` vs `std(q · k / √d_k)` and mean max softmax weight across `d_k = 2, 8, 32, 64, 256, 512` (`seed = 0`), saving `scaling-variance.csv`.
4. **Multi-head causal self-attention.** Package `CausalMultiHeadAttention` as an `nn.Module`, inspect every tensor shape (`[B, T, d_model] → [B, n_head, T, d_head] → [B, n_head, T, T] → [B, T, d_model]`), verify parameter count against `n_head = 1`, and check max abs difference against `F.scaled_dot_product_attention`.
5. **Measure the `T²` wall.** Time naive attention and track memory for `T = 128, 256, 512, 1024, 2048, 4096` (`B = 1, n_head = 4, d_head = 64, float32`) on every available device, saving `attention-scaling.csv`, and print the exact `float16` bytes for `T = 1,024` and `8,192`.
6. **Visualise and export.** Plot the `8 × 8` causal heatmap for `["The", "river", "rose", "and", "flooded", "the", "muddy", "bank"]` (`d_k = 4, scale = 2.0`) and write `attention-weights.json` for Ch 3.1's interactive explorer.
7. **Checkpoint, Explore, Failure playground** (below), then a last cell that prints the versions that ran.

## Checkpoint

The notebook prints these lines (the last digit may differ across PyTorch versions; timings depend on your machine).

The 4-token worked example (`["the", "river", "near", "bank"]`):

```text
Causal weights = softmax(scaled + mask)  shape=(4, 4)
              the   river    near    bank
  the     1.0000  0.0000  0.0000  0.0000
  river   0.0558  0.9442  0.0000  0.0000
  near    0.1169  0.6845  0.1986  0.0000
  bank    0.0526  0.6246  0.1066  0.2162
Row sums: [1.0, 1.0, 1.0, 1.0]

Output = weights @ V  shape=(4, 2)
  bank    1.7064  0.3754

Max abs diff (loop vs matrix): 1.19e-07
Max abs diff (matrix vs F.scaled_dot_product_attention): 1.19e-07
```

Dot-product standard deviation and max softmax weight (`seed = 0`):

```text
  d_k |  √d_k  | std(q·k) | std(q·k/√d_k) | max_w(raw) | max_w(scaled)
    2 |   1.41 |    1.355 |         0.958 |     0.2864 |        0.2117
    8 |   2.83 |    2.820 |         0.997 |     0.5798 |        0.2523
   32 |   5.66 |    5.710 |         1.009 |     0.7765 |        0.2527
   64 |   8.00 |    8.048 |         1.006 |     0.8532 |        0.2503
  256 |  16.00 |   15.841 |         0.990 |     0.9313 |        0.2402
  512 |  22.63 |   22.707 |         1.004 |     0.9485 |        0.2607
```

Multi-head attention (`B = 2, T = 16, d_model = 64, n_head = 4`):

```text
Parameters:    16,640  (= 4 * 64^2 + 4 * 64 = 16,640)
Max abs diff vs F.scaled_dot_product_attention: 1.34e-07
Single-head (n_head=1) parameters: 16,640
```

Naive attention runtime and memory (`B = 1, n_head = 4, d_head = 64, float32`, Apple M1):

```text
  device |    T |  med_ms | 1_mat_MB | 2_mat_MB | gpu_alloc_MB
  cpu    |  128 |    0.57 |     0.26 |     0.52 |          n/a
  cpu    |  512 |    4.14 |     4.19 |     8.39 |          n/a
  cpu    | 1024 |   10.84 |    16.78 |    33.55 |          n/a
  cpu    | 2048 |   39.37 |    67.11 |   134.22 |          n/a
  cpu    | 4096 |  307.24 |   268.44 |   536.87 |          n/a
  mps    |  128 |    0.47 |     0.26 |     0.52 |         0.66
  mps    |  512 |    1.65 |     4.19 |     8.39 |         8.91
  mps    | 1024 |    3.76 |    16.78 |    33.55 |        34.60
  mps    | 2048 |   13.67 |    67.11 |   134.22 |       136.31
  mps    | 4096 |   54.96 |   268.44 |   536.87 |       541.07
```

You are done with the build part when:

- your loop, matrix formula, and `F.scaled_dot_product_attention` all agree within `1e-6` on both the 4-token example and the 4-head module;
- `std(q · k)` tracks `√d_k` up to `d_k = 512` while `std(q · k / √d_k)` stays close to `1.0`;
- your measured `T = 1,024 → 2,048 → 4,096` attention-matrix memory quadruples (`4×`) on each doubling of `T`, and on a GPU device (`mps` or `cuda`) the runtime roughly quadruples too (the book's `mps` run: `3.6×` then `4.0×`); CPU runtimes are noisy and need not follow `4×` (the book's CPU rows: `3.6×` then `7.8×`);
- `attention-weights.json` is written and `"bank"` places `0.3979` on `"river"` and `0.2667` on `"flooded"`.

## Explore

The notebook's Explore table has four knobs: larger `d_k` (`1,024` and `2,048`), the number of heads (`h = 1, 2, 4, 8, 16` at fixed `d_model = 64`), longer context (`T = 8,192`, watching memory carefully), and removing the causal mask on the 4-token example. For each, write one sentence: *what changed, and why*. Two of the answers lead straight into later volumes: why `n_head` changes attention-matrix memory without changing weight count (Vol 4, FlashAttention) and why pushing `T` to `8,192` hits GPU memory long before it hits compute limits (Vol 4 and Vol 6).

## Failure playground

| | Break | Symptom you will see | What you are learning |
| --- | --- | --- | --- |
| 9a | causal mask omitted on uniform random tokens (`V = 16`, chance `log 16 = 2.7726`) | loss collapses from `2.7977` to `0.0001` and accuracy hits `100.0 %` by step 50 on fresh random batches (vs `2.7838` / `5.4 %` with the mask at step 50) | an unmasked model reads `x[t+1]` directly from the input; a too-good loss is a data-leakage alarm |
| 9b | `÷ √d_k` omitted at `d_k = 512, T = 16` | last-row max weight hits `1.000000` (vs `0.478006` scaled) and `||∂L/∂q_last||` falls from `2.157 × 10⁻¹` to `1.299 × 10⁻¹⁴` (**one seed, 42**; change the seed and it changes a lot) | unscaled dot products push softmax into saturation, and the gradient into `Q` and `K` becomes erratic and often tiny. Rerun with 20 seeds before you trust any one number |
| 9c | causal mask applied *after* softmax (`weights.tril()`) instead of `−∞` before softmax | row sums drop to `[0.1362, 0.7447, 0.7477, 1.0]` and `"the"`'s output shrinks from `[0.5000, 1.0000]` to `[0.0681, 0.1362]` (max error `0.8638`) | future scores still distort the softmax denominator unless masked to `−∞` *before* exponentiating |

Diagnose each one in writing before you fix it: the symptom, the cause, the evidence that convinced you, the fix. Review 3.1 has hints.
