# Review 3.1 · Attention

Answer in writing, in your own words. Hints are below each question; answers are in the Instructor Companion, not here. Questions marked **(lab)** need your Lab 3.1 notebook.

## Questions

**1. Concept.** Why can neither a fixed-window MLP (Ch 2.2) nor a plain average of all earlier embeddings resolve *"The river rose and flooded the muddy bank"* vs *"She deposited her money at the bank"*? Explain in two or three sentences what self-attention adds that both lack.

> Hint: compare "fixed weights per position slot" and "equal weights on every token" against "weights computed from the tokens themselves".

**2. Trace.** In the chapter's 4-token example (`["the", "river", "near", "bank"]`), trace row `1` (`"river"`, query `q_1 = [2.0, 0.0]`) by hand with the causal mask on. Using `k_0 = [0.0, 0.5]`, `k_1 = [2.0, 0.0]`, `v_0 = [0.5, 1.0]`, `v_1 = [2.0, 0.0]`, and `√2 = 1.4142`, compute the two allowed raw scores, the two scaled scores, the two softmax weights, and the output vector `out_1`.

> Hint: positions `2` and `3` are masked to `−∞` (weight `0`). Compute `q_1 · k_0` and `q_1 · k_1`, divide each by `1.4142`, subtract the maximum before `e^x`, normalise, and blend `v_0` and `v_1`.

**3. Read this diagram.** Look at the multi-head attention diagram (`ch-3-1-06`). A batch of `B = 4` sequences of length `T = 512` enters a layer with `d_model = 768` and `n_head = 12`. Write the exact shape of `X`, `Q` after splitting heads, `weights`, `head_out`, and the final output after `W_o`. Then explain why splitting `768` into `12` heads of `64` uses the exact same number of parameters as `1` head of `768`, yet uses `12×` as much memory for `weights`.

> Hint: check which tensors depend on `d_model` alone (the four `nn.Linear` projections) and which tensor carries `n_head` next to `T × T`.

**4. Concept.** Why must `Q`, `K`, and `V` be produced by three separate learned matrices `W_q`, `W_k`, and `W_v` instead of taking dot products `x_i · x_j` directly on the input embeddings `X`? Give one concrete linguistic example of a relation that is not symmetric.

> Hint: think about whether a verb attending to its subject noun should force the subject noun to attend equally strongly to the verb, and whether the features that *match* two tokens are the same features you want to *pass forward*.

**5. Debug (lab).** In failure playground 9a, a colleague trains a next-token model on uniform random tokens (`V = 16`) and proudly reports `loss = 0.0001` and `100.0 %` accuracy by step 50 — even on fresh validation batches. Explain why that result is mathematically impossible for an honest causal model, how the model cheated, and why a standard validation split fails to catch this bug.

> Hint: compute `log 16` (Ch 2.3's chance baseline for uniform random draws) and check which index of `x_in` equals `y_tgt[t]`. Then ask what happens when you switch from teacher-forced forward passes to generating one token at a time.

**6. Debug (lab).** In failure playground 9b (`d_k = 512, T = 16`), omitting `÷ √d_k` drives the last-row max weight to `1.000000` and drops `||∂L / ∂q_last||` from `2.157 × 10⁻¹` to `1.299 × 10⁻¹⁴` for seed 42. Explain the chain of cause and effect in three steps: dimension `d_k` → variance of `q · k` → softmax saturation → gradient size. Then say why that one seed is not enough: what would you see if you repeated the test with many seeds?

> Hint: use `Var(q · k) = d_k` and connect large scores to Ch 2.3's low-temperature limit (`T → 0`) and Ch 1.1's flat tails. Then ask what happens to the gradient when a row is *not* fully one-hot. The gradient is tiny only when a row happens to saturate, so over many seeds it is erratic, not always small.

**7. Debug (lab).** In failure playground 9c, applying `weights.tril()` *after* softmax makes row 0 (`"the"`) sum to `0.1362` instead of `1.0000`. Suppose a colleague tries to patch 9c by dividing each row by its new sum after `tril()` (`weights = weights / weights.sum(dim=-1, keepdim=True)`). Does that patch fix the forward values, and if so, why do real libraries still add `−∞` *before* softmax instead?

> Hint: write out `w_ij / Σ_{m ≤ i} w_im` algebraically — notice the full unmasked denominator `Σ_{m=1}^T e^{s_im}` cancels! Then check two practical issues: floating-point underflow when one huge future score dominates `max(s)`, and `0 / 0` if every unmasked weight in row 0 underflows to `0.0`.

**8. Design.** You are budgeting GPU memory for a single naive attention layer in `float16` (2 bytes per element) on a 12 GB RTX 3060, with `B = 4` and `n_head = 16`. Compute the exact size in MB or GB of *one* `[B, n_head, T, T]` attention matrix at `T = 1,024`, `T = 4,096`, and `T = 8,192` (remembering that naive attention holds both scores and weights, `2×`). At which of those context lengths does a single layer's scores + weights no longer fit on a 12 GB card — and what two production techniques from the "In production" section address long-context memory in training and inference?

> Hint: `bytes = B × n_head × T² × 2`, and `1 GB = 10⁹ bytes`. Double it for scores + weights, then compare against 12 GB. Name the Vol 4 kernel technique and the Vol 6 decode cache.

## Checkable lab outputs

Compare these with your notebook before you move on:

- 4-token example (`["the", "river", "near", "bank"]`): `"bank"` weights `[0.0526, 0.6246, 0.1066, 0.2162]`, output `[1.7064, 0.3754]`, max abs diff vs `F.scaled_dot_product_attention` `1.19e-07`
- variance scaling (`seed = 0`): `std(q · k)` grows from `1.355` (`d_k = 2`) to `8.048` (`d_k = 64`) to `22.707` (`d_k = 512`), while `std(q · k / √d_k)` stays near `1.0` (`0.958` to `1.009`)
- `CausalMultiHeadAttention(d_model=64, n_head=4)`: `16,640` parameters (identical to `n_head = 1`), max abs diff vs `F.scaled_dot_product_attention` `1.34e-07`
- `T²` scaling (`B = 1, n_head = 4, d_head = 64, float32`): one matrix grows `0.26 → 1.05 → 4.19 → 16.78 → 67.11 → 268.44 MB` from `T = 128` to `4,096`; book Apple M1 `mps` run: `0.47 → 0.82 → 1.65 → 3.76 → 13.67 → 54.96 ms` and `0.66 → 2.36 → 8.91 → 34.60 → 136.31 → 541.07 MB`
- 8-token head (`attention-weights.json`): `"bank"` puts `0.3979` on `"river"` and `0.2667` on `"flooded"`; `"the"` (pos 5) puts `0.0000` on `"bank"` causally vs `0.3377` unmasked
- 9a (no causal mask, `V = 16`): loss collapses to `0.0001` (`100.0 %` acc) by step 50 vs `2.7838` (`5.4 %`) with causal mask
- 9b (no `√d_k` scaling, `d_k = 512`): last-row max weight `1.000000` vs `0.478006`, `||∂L / ∂q_last||` drops from `2.157e-01` to `1.299e-14` (one seed, 42; a 500-seed rerun at `d_k = 512` gave an unscaled median of `2.0e-02` and a range of `1.1e-20` to `7.1`, scaled median `5.6e-02`)
- 9c (mask after softmax): row sums `[0.1362, 0.7447, 0.7477, 1.0]`, max abs output error `0.8638`
