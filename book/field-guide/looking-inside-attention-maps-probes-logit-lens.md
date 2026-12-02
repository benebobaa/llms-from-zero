# Looking inside: attention maps, probes, logit lens

## What and why

Loss alone tells you how well a model predicts, not how. Four instruments inspect a trained Transformer: attention maps show where each head reads, repeated-token tests check whether induction heads copy `[A][B] … [A] → [B]`, linear probes test which layer makes a property linearly readable, and the logit lens applies `ln_f` and the output matrix to intermediate residual states. Every reading is only a correlation until tested against controls (shuffled labels, fresh-token repeats, many windows) and interventions (zero- or mean-ablation of a head).

## Diagram

{{diagram ../../vol-3/diagrams/ch-3-4-01.jsx | Four instruments for looking inside TinyGPT, anchored by ablation}}

## Minimal example

From `notebooks/src/lab-3-4-inside.py` (logit lens applied to residual state `res_k` after block `k`):

```python
@torch.no_grad()
def lens_logits(res_k):
    return model.lm_head(model.ln_f(res_k))
```

On `"Once upon a time, there was a little girl named Lily."`, the lens at position `11` (`" named"`) predicts `" named"` at the embedding and blocks 1–2, then switches to `" Lily"` after block 3 and block 4.

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `0.397` / `0.971` | `L1H2` previous-token score; `L0H2` entropy ratio (flattest head, over `256` windows) | `data/lab-3-4-inside/heads.csv` |
| `+0.940` vs `+0.066` | Val loss rise when zeroing flat `L0H2` vs highest-name-score `L1H0` (baseline `2.0392`) | Ch 3.4 |
| `12.598 → 12.156` | Loss on repeated uniform random tokens, 1st vs 2nd copy (fresh control `12.570 → 12.270`) | Ch 3.4 |
| `0.753 → 0.969` | "Inside a quote" linear probe accuracy, embedding to block 4 (shuffled `0.497 … 0.500`, token-only `0.726` on a small training set, `0.754` on all training stories) | Ch 3.4 |
| `6.793 → 2.039` | Logit lens loss from block 1 to block 4 (`90.2 %` embedding top-1 equals input token) | Ch 3.4 |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Linear probe hits `1.000` train accuracy (`100` examples) or MLP probe hits `0.993` train on random labels | High-dimensional features (`d = 128`) or a nonlinear probe memorise arbitrary labels | Always report held-out test accuracy next to a shuffled-label control (`~0.50`) and token-only baseline |
| `L1H0` puts `0.90` weight on `" Lily"` in one story, then fails on a second story | Generalising from one cherry-picked attention map (`L1H0` is below uniform in `70` of `256` windows) | Score heads over hundreds of held-out windows (`256` in Lab 3.4) and inspect the distribution |
| Removing the name-scoring head `L1H0` moves loss by only `+0.066` (the sharpest head `L1H2` by `+0.147`, the fourth largest of 16), while flat `L0H2` adds `+0.940` | Attention maps show where a head reads, not what it writes or whether later layers rely on it | Verify importance with zero- and mean-ablation (for `L0H2` a per-position mean gives only `+0.065`: the single mean ignores position); rank correlation with sharpness was `+0.32` over 16 heads and `+0.60` without `L0H2`, so one outlier can decide it |

## Related

- [Attention: query, key, value](attention-query-key-value.html)
- [Multi-head attention](multi-head-attention.html)
- [Training a tiny GPT](training-a-tiny-gpt.html)
- [Ch 3.4 · What Did the Model Learn?](../vol-3/ch-3-4.html)
- [Lab 3.4](../vol-3/lab-3-4.html)
