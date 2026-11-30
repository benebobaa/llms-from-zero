# The causal mask

## What and why

A causal language model trains on all `T` positions of a window in one parallel pass, so the causal mask blocks every token from attending to future positions. Adding an upper-triangular matrix `M` filled with `−∞` for `j > i` before softmax turns every future weight into `e^(−∞) = 0` while leaving each row's allowed weights summing to `1.0000`. Without the mask, position `t` simply copies token `t + 1` straight from the input during teacher-forced training and collapses to garbage during autoregressive generation.

## Diagram

{{diagram ../../vol-3/diagrams/ch-3-1-04.jsx | Causal mask: −∞ before softmax keeps row sums at 1.0000; zeroing after shrinks early rows}}

## Minimal example

From `notebooks/src/lab-3-1-attention.py` (`T` tokens, `scores` shaped `[..., T, T]`):

```python
mask = torch.triu(torch.full((T, T), float("-inf"), device=x.device), diagonal=1)
weights = torch.softmax(scores + mask, dim=-1)   # upper triangle is exact 0.0
```

On `["the", "river", "near", "bank"]`, row `0` (`"the"`) gets weights `[1.0000, 0.0000, 0.0000, 0.0000]`. Masking *after* softmax (`weights.tril()`) drops row `0`'s sum to `0.1362` because future tokens stole `86.4 %` of the softmax denominator.

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `2.7726` (`6.25 %` acc) | Chance loss `log 16` on uniform random tokens (`V = 16`) | Ch 3.1 |
| `0.0001` (`100.0 %` acc) | Unmasked loss at step 50 on uniform random tokens (vs `2.7838` / `5.4 %` masked) | Ch 3.1 |
| `[0.1362, 0.7447, 0.7477, 1.0000]` | Broken row sums when applying `weights.tril()` after softmax | Ch 3.1 |
| `0.8638` | Max abs output error from masking after softmax on the 4-token example | Ch 3.1 |
| `0.0e+00` vs `1.4e+00` | TinyGPT logit diff before vs from token 100 when token 100 changes | Ch 3.3 |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Training and validation loss plunge to `0.0001` (`100.0 %` acc) even on random data, then generation fails | Causal mask omitted or transposed; position `t` reads `x[t + 1]` directly | Add upper-triangular `−∞` mask (`diagonal=1`) or pass `is_causal=True` to SDPA; check loss vs `log V` |
| Early-token outputs shrink (`"the"` drops from `[0.5000, 1.0000]` to `[0.0681, 0.1362]`) | Zeroing weights *after* softmax lets future scores inflate the denominator | Apply `−∞` mask *before* `softmax`, never `weights.tril()` after |
| Logits at position `< t` shift when token `t` is edited | Mask offset wrong (`diagonal=0` or missing broadcast across batch/head dims) | Run the invariance check from Lab 3.3: changing token `100` must give `0.0e+00` diff before `100` |

## Related

- [Attention: query, key, value](attention-query-key-value.html)
- [The KV cache](the-kv-cache.html)
- [Training a tiny GPT](training-a-tiny-gpt.html)
- [Ch 3.1 · Attention](../vol-3/ch-3-1.html)
- [Lab 3.1](../vol-3/lab-3-1.html)
