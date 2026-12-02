# Multi-head attention

## What and why

Multi-head attention splits `d_model` into `n_head` narrower subspaces of width `d_head = d_model / n_head` and runs attention in parallel across all of them so one token can track several relationships at once without blurring them into a single average. After projecting `X` once with `W_q, W_k, W_v`, a reshape and transpose gives each head its own axis `[B, n_head, T, d_head]`, their outputs are concatenated back to `[B, T, d_model]`, and `W_o` mixes information across heads. Splitting into heads adds zero parameters because the four `d_model × d_model` projections stay the same size, though attention-matrix memory scales linearly with `n_head`.

## Diagram

{{diagram ../../vol-3/diagrams/ch-3-1-06.jsx | Multi-head attention: split [B, T, d_model] into n_head slices of d_head, attend in parallel, project via W_o}}

## Minimal example

From `notebooks/src/lab-3-1-attention.py` (`CausalMultiHeadAttention`):

```python
q = self.w_q(x).view(B, T, self.n_head, self.d_head).transpose(1, 2)  # [B, H, T, d_head]
k = self.w_k(x).view(B, T, self.n_head, self.d_head).transpose(1, 2)
v = self.w_v(x).view(B, T, self.n_head, self.d_head).transpose(1, 2)
head_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)    # [B, H, T, d_head]
out = self.w_o(head_out.transpose(1, 2).contiguous().view(B, T, C))   # [B, T, d_model]
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `4 · d_model² + 4 · d_model` | Parameter count of `W_q, W_k, W_v, W_o` with biases (independent of `n_head`) | Ch 3.1 |
| `16,640` | Exact parameters at `d_model = 64` for both `n_head = 1` and `n_head = 4` | Ch 3.1 |
| `2,362,368` | One multi-head attention layer in GPT-2 small (`d_model = 768, n_head = 12, d_head = 64`) | Ch 3.2 |
| `34.36 GB` | One fp16 `[B, n_head, T, T]` matrix at `B = 8, n_head = 32, T = 8,192` | Ch 3.1 |
| `1.34 × 10⁻⁷` | Max abs diff of Lab 3.1 4-head module vs `F.scaled_dot_product_attention` | Ch 3.1 |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| `RuntimeError: view size is not compatible` or scrambled features across tokens | Calling `.view(B, T, C)` without `.transpose(1, 2).contiguous()` or reshaping directly to `[B, H, T, d_head]` | Always reshape `[B, T, H, d_head]` then `.transpose(1, 2)`, and reverse with `.transpose(1, 2).contiguous().view(B, T, C)` |
| Out-of-memory when doubling `n_head` at fixed `d_model` | Weight count stays unchanged, but naive `[B, n_head, T, T]` score/weight memory grows linearly with `n_head` | Use FlashAttention (`F.scaled_dot_product_attention`) for training/prefill and GQA for decode KV caches |
| Heads never combine findings across subspaces | Omitting the output projection `W_o` leaves concatenation as disjoint slices | Keep `W_o` (`nn.Linear(d_model, d_model)`) after concatenating head outputs |

## Related

- [Attention: query, key, value](attention-query-key-value.html)
- [The Transformer block and its parameters](the-transformer-block-and-its-parameters.html)
- [The KV cache](the-kv-cache.html)
- [Ch 3.1 · Attention](../vol-3/ch-3-1.html)
- [Lab 3.1](../vol-3/lab-3-1.html)
