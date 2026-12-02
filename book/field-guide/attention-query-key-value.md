# Attention: query, key, value

## What and why

Self-attention lets every token compute data-dependent weights over earlier tokens instead of using fixed positional weights or a plain average. Each token vector `x` is projected by three separate learned matrices into a query (`q`, what it looks for), a key (`k`, what it advertises), and a value (`v`, what it passes along if matched). Scoring `q_i · k_j / √d_k`, applying softmax, and summing `w_{ij} v_j` moves an ambiguous word like `"bank"` toward `"river"` or `"money"` depending on context. Dividing by `√d_k` keeps dot-product variance at `1` so softmax does not saturate as head dimension grows.

## Diagram

{{diagram ../../vol-3/diagrams/ch-3-1-02.jsx | Attention as a soft dictionary lookup: query scored against keys, softmaxed, blended over values}}

## Minimal example

From `notebooks/src/lab-3-1-attention.py` (`X` of shape `[T, d]`, projections `Q, K, V`):

```python
causal_mask = torch.triu(torch.full((T, T), float("-inf")), diagonal=1)
scores = (Q @ K.T) / math.sqrt(d_k) + causal_mask   # [T, T]
weights = torch.softmax(scores, dim=-1)             # [T, T], rows sum to 1
out = weights @ V                                   # [T, d_v]
```

In Lab 3.1's 4-token sentence `["the", "river", "near", "bank"]` (`d_k = 2`), `"bank"` puts `0.6246` of its weight on `"river"` and shifts from `[1.0, 1.0]` to `[1.7064, 0.3754]`.

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `22.707` vs `1.004` | Measured `std(q · k)` raw vs `÷ √d_k` at `d_k = 512` | `data/lab-3-1-attention/scaling-variance.csv` |
| `0.9485` vs `0.2607` | Mean max softmax weight raw vs scaled at `d_k = 512` | `data/lab-3-1-attention/scaling-variance.csv` |
| `1.299 × 10⁻¹⁴` vs `2.157 × 10⁻¹` | `‖∂L / ∂q_last‖` unscaled vs scaled (`d_k = 512, T = 16`; **one draw, seed 42, an extreme one**: over 500 seeds the unscaled median is `2.0 × 10⁻²`, and `18 %` of seeds give under `10⁻⁶`) | Ch 3.1 |
| `541.07 MB` | Measured Apple M1 MPS memory for naive attention at `T = 4,096` (`B = 1, H = 4, fp32`) | `data/lab-3-1-attention/attention-scaling.csv` |
| `1.19 × 10⁻⁷` | Max abs diff between matrix formula and `F.scaled_dot_product_attention` | Ch 3.1 |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Attention gradients can vanish; `‖∂L/∂q_last‖` dropped to `1.299 × 10⁻¹⁴` in the seed-42 draw (`d_k = 512`), though other seeds are often much larger | Omitted `÷ √d_k`; dot products grow with `√d_k` and saturate softmax | Divide `Q Kᵀ` by `math.sqrt(d_k)` before softmax |
| Out-of-memory error as context reaches `T = 8,192` (`34.36 GB` for one fp16 matrix at `B = 8, H = 32`) | Naive attention materialises full `[B, H, T, T]` scores and weights (`O(T²)`) | Use `F.scaled_dot_product_attention` (FlashAttention) so `T × T` stays in SRAM |
| Asymmetric grammar fails; tokens mainly attend to themselves | Scoring `x_i · x_j` directly without separate `W_q, W_k, W_v` forces symmetric scores | Project inputs through three distinct linear layers `W_q`, `W_k`, `W_v` |

## Related

- [The causal mask](the-causal-mask.html)
- [Multi-head attention](multi-head-attention.html)
- [Online softmax and FlashAttention](online-softmax-and-flashattention.html)
- [Softmax and temperature](softmax-and-temperature.html)
- [Ch 3.1 · Attention](../vol-3/ch-3-1.html)
- [Lab 3.1](../vol-3/lab-3-1.html)
