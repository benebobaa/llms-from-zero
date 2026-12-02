# Lab 3.2 · The Transformer Block

**Goal:** build a pre-norm GPT-2 Transformer block in PyTorch from `nn.Linear` pieces (no `nn.Transformer`), verify LayerNorm by hand on a 4-number vector, measure layer-1 gradient norms from 2 to 32 blocks with and without residual connections and LayerNorm, test order blindness and 2-D RoPE, verify GPT-2 small's exact `124,439,808` parameter count, and diagnose three deliberate failures.

**Time:** about 2.5 hours. **Runs on:** any laptop (CPU, plus Apple `mps` or NVIDIA `cuda` when present); also Kaggle or Colab, where PyTorch is preinstalled. On a laptop, run it with `uv run --with torch --with matplotlib jupyter lab`.

**Versions tested:** Python 3.12.10, PyTorch 2.15.0, matplotlib 3.11.2, macOS arm64 (Apple M1; `cpu` and `mps`), executed headless on 2026-11-30.

{{diagram lab-3-2-01.jsx | What you will build}}

{{notebook notebooks/lab-3-2-block.ipynb | Lab 3.2 · The Transformer Block}}

## Steps

The notebook walks through each step with code you run and change. In outline:

1. **Predict first.** Before running anything, compute LayerNorm on `[3, 9, 11, 17]` by hand, predict how layer-1 gradients behave from 2 to 32 blocks across the four residual/LayerNorm ablations, predict how an unmasked block treats `"dog bites man"` vs `"man bites dog"` without position embeddings, and estimate whether attention or the MLP holds more parameters in one GPT-2 small block.
2. **LayerNorm by hand.** Implement `layer_norm_by_hand` using population variance (`unbiased=False`), verify it against `nn.LayerNorm(4)` on `[3, 9, 11, 17]`, confirm scale (`10·x`) and shift (`x + 100`) invariance, and apply custom `gamma` and `beta`.
3. **Build the block.** Assemble `MultiHeadAttention`, `FeedForward` (`d → 4d → d`, GELU), and pre-norm `TransformerBlock` strictly from `nn.Linear` and `nn.LayerNorm`. Trace every intermediate tensor shape on `[2, 8, 64]` with 4 heads and verify the block's `49,984` parameter count against `12d² + 13d`.
4. **Gradient highway vs depth.** Measure `act_std`, `‖∂L/∂x‖`, `‖∂L/∂W_q0‖`, `‖∂L/∂block_0‖`, and `‖∂L/∂block_L‖` at depths `L = 2, 4, 8, 16, 32` for all four ablations (`res_and_ln`, `no_res_with_ln`, `res_no_ln`, `no_res_no_ln`), save `grad-vs-depth.csv`, and plot them on a log scale.
5. **Position information.** Run the permutation test (`"dog bites man"` vs `"man bites dog"` unmasked, and `"dog bites man ."` vs `"man bites dog ."` causal) with and without learned position embeddings. Then implement 2-D rotation and full `d_head = 16` RoPE to verify relative-position dot-product invariance.
6. **GPT-2 small parameter count.** Instantiate `GPT2Architecture` (`V = 50,257`, `T_max = 1,024`, `d = 768`, `H = 12`, `L = 12`, weight-tied output head) on PyTorch's `meta` device, check every component against its closed-form formula and against `124,439,808`, and save `param-breakdown.csv`.
7. **Checkpoint, Explore, Failure playground** (below), then a last cell printing the versions that ran.

## Checkpoint

The notebook prints these lines (the last digit may differ across PyTorch versions and hardware).

LayerNorm by hand on `[3, 9, 11, 17]`:

```text
mean     = 10.0000,  var = 25.0000,  sqrt(var + 1e-5) = 5.000001
by hand  = [-1.4, -0.2, 0.2, 1.4]
max abs diff (hand vs nn.LayerNorm): 1.19e-07
with gamma=[2.0, 0.5, 1.0, 1.5], beta=[0.0, 1.0, -0.5, 0.25]:
  output = [-2.8, 0.9, -0.3, 2.35]
```

Shape trace and block parameter count (`B=2, T=8, d_model=64, n_head=4`):

```text
  input x            : (2, 8, 64)
    attn: Q/K/V (2, 4, 8, 16) -> scores (2, 4, 8, 8) -> concat (2, 8, 64) -> proj (2, 8, 64)
  after attn + res   : (2, 8, 64)
    mlp : fc1 (2, 8, 256) -> GELU (2, 8, 256) -> fc2 (2, 8, 64)
  after mlp + res    : (2, 8, 64)
Parameters in this d_model=64 block: 49,984
```

Gradient norm vs depth (`L = 2, 8, 32` excerpt from `grad-vs-depth.csv`):

```text
res_and_ln        2  1.096e+00  7.045e-02  4.593e-02  4.844e-01  4.880e-01
res_and_ln        8  1.307e+00  7.283e-02  3.523e-02  5.428e-01  4.374e-01
res_and_ln       32  1.993e+00  6.701e-02  3.606e-02  5.473e-01  2.983e-01
no_res_with_ln   32  2.105e-01  9.217e-03  4.538e-10  4.629e-01  2.588e+00
res_no_ln        32  1.065e+01  4.368e+00  2.524e+00  4.324e+01  2.573e+01
no_res_no_ln     32  4.454e-02  0.000e+00  0.000e+00  0.000e+00  8.739e-02
```

Permutation test and 2-D RoPE:

```text
Unmasked block: without pos = 1.19e-07, with pos = 2.0076
Causal block (final '.'): without pos = 5.96e-08, with pos = 0.1442
Worked 2-D RoPE (theta = 30 deg, m-n = 2): dot = 0.5000 at (3,1), (5,3), (10,8)
Arbitrary q=[2, 1], k=[1, 3]: dot = 6.830127 at all three pairs (spread = 4.77e-07)
Full d_head=16 RoPE (m-n = 2): dot(3,1) = -1.895648, dot(17,15) = -1.895647
```

GPT-2 small parameter count (verified with our PyTorch model + closed-form formula; `transformers` not installed in the lab environment):

```text
One block total (12d^2 + 13d) : 7,087,872  (attn 2,362,368 = 33.33%, mlp 4,722,432 = 66.63%, LN 3,072 = 0.04%)
Total (our PyTorch model)     : 124,439,808  (diff vs published = 0)
```

You are done with the build part when:

- your hand-written LayerNorm matches `nn.LayerNorm` to `< 1e-6` and passes both the `10·x` and `x + 100` invariance checks;
- `res_and_ln` keeps `‖∂L/∂x‖` and `‖∂L/∂W_q0‖` nearly constant from `L = 2` to `L = 32`, while `no_res_with_ln` collapses `‖∂L/∂W_q0‖` by ~8 orders of magnitude and `res_no_ln` blows up `act_std` and `‖∂L/∂block_0‖`. Note that both no-LayerNorm variants also drop the final `ln_f`; most of the `res_no_ln` gradient growth (`76×`) comes from that, not from the stream growing (a rerun with `ln_f` kept gave about `3.2×`);
- both permutation tests show `< 1e-6` without position embeddings and large differences with them;
- your GPT-2 small model reports exactly `124,439,808` parameters.

## Explore

The notebook's Explore table has five knobs: pre-norm vs post-norm at depths 2, 8 and 32; MLP expansion ratio (`2×`, `4×`, `8×`); RoPE base (`10,000` vs `500,000`); untying `lm_head.weight` from `wte.weight`; and GPT-2's `1 / √(2L)` residual projection scaling. For each, write one sentence: *what changed, and why*. Two of the answers connect directly to Ch 3.3 and Vol 6: why GPT-2 scales residual projections at init to tame `act_std`, and why raising the RoPE base extends context length.

## Failure playground

| | Break | Symptom you will see | What you are learning |
| --- | --- | --- | --- |
| 9a | residual connections removed in a 32-block stack | `‖∂L/∂W_q0‖` plunges from `3.606e-02` to `4.538e-10` (with LN) or exact `0.000e+00` (without LN), while layer 32 stays normal | why the `+ x` addition creates a `+1` gradient highway back to layer 1 |
| 9b | LayerNorm computed across `dim = 0` (batch) instead of `dim = -1` (features) | looks normal on `B = 16` (`mean 0, std 1`), collapses to `0.0` at `B = 1` (mismatch `2.7280`), and leaks across sentences (`6.5524`); `BatchNorm1d` raises `ValueError` at `B = 1` | why sequence models normalise per token across features, giving zero train/eval mismatch |
| 9c | position embeddings omitted before the block | `"dog bites man"` and `"man bites dog"` output identical vectors up to permutation (`diff ≤ 1.19e-07`); even with a causal mask and one block, `"."` outputs the identical vector (`1.19e-07`) | why one attention block treats tokens as a set, and why position information has to be added on purpose (a deep causal stack gets only weak, implicit order) |

Diagnose each one in writing before you fix it: the symptom, the cause, the evidence that convinced you, the fix. Review 3.2 has hints.
