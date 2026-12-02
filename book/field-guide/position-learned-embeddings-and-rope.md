# Position: learned embeddings and RoPE

## What and why

Self-attention, LayerNorm, and the MLP treat the tokens they see as an unordered set, so a single block cannot distinguish `"dog bites man"` from `"man bites dog"` until position information is injected. (A deep causal stack without it can read a weak, implicit order signal off the mask: a typical output difference of `0.10` with 2 blocks, `0.17` with 3 and `0.23` with 4, never below `0.059` in the chapter's rerun; far from the sharp signal of `wpe` or RoPE.) GPT-2 adds a learned position vector `wpe[t]` to each token embedding before block 1, which is simple but locks the model to a fixed maximum length `T_max`. Modern open models (Llama, Qwen, Mistral, Gemma) instead use Rotary Position Embeddings (RoPE), rotating pairs of coordinates in `Q` and `K` by `m · θ_i` and `n · θ_i` so their dot product depends only on relative distance `m − n`, with zero learned parameters.

## Diagram

{{diagram ../../vol-3/diagrams/ch-3-2-06.jsx | Order blindness on 'dog bites man' vs 'man bites dog', learned wpe (GPT-2), and 2-D RoPE rotation}}

## Minimal example

From `notebooks/src/lab-3-2-block.py` (`apply_rope` on `Q` or `K` of shape `[T, d_head]`):

```python
def apply_rope(x, positions, base=10000.0):
    d = x.shape[-1]
    freqs = base ** (-torch.arange(0, d, 2, dtype=x.dtype, device=x.device) / d)
    angles = positions.to(x.dtype).unsqueeze(-1) * freqs
    cos_a, sin_a = torch.cos(angles), torch.sin(angles)
    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    return torch.stack([x_even * cos_a - x_odd * sin_a, x_even * sin_a + x_odd * cos_a], dim=-1).flatten(-2)
```

With `θ = 30°` and `q = k = [1, 0]`, pairs `(3, 1)`, `(5, 3)`, and `(10, 8)` (all `m − n = 2`) produce the exact same dot product `0.5000`.

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `1.19e-07` vs `2.0076` | Unmasked diff on `"dog bites man"` vs `"man bites dog"` without vs with `wpe` | Ch 3.2 |
| `5.96e-08` vs `0.1442` | Causal diff at final `"."` without vs with `wpe` (a single causal block) | Ch 3.2 |
| `786,432` | GPT-2 small learned `wpe` parameters (`1,024 × 768`, `0.63 %` of model) | `data/lab-3-2-block/param-breakdown.csv` |
| `0` | Learnable parameters added by RoPE | Ch 3.2 |
| `5.96e-07` | Diff between `dot(m=3, n=1)` and `dot(m=17, n=15)` under `d_head = 16` RoPE | Ch 3.2 |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| `"dog bites man ."` and `"man bites dog ."` produce the same output at `"."` from one block (`diff = 5.96e-08` causal, `1.19e-07` unmasked) | Position encoding omitted; in a single block even a causal mask leaves earlier tokens as an unordered multiset (deeper stacks recover only a weak order signal) | Add `wpe[pos]` to embeddings or apply RoPE to `Q` and `K` inside every attention layer |
| Index error or hard cutoff past `T = 1,024` | Learned absolute `wpe` table has no rows beyond `max_seq_len` | Switch to RoPE (with larger base such as `500,000` for long contexts) rather than a fixed table |
| Cached decode output degrades or repeats after the prompt | Passing `position_ids = 0` at every decode step rotates new `Q`/`K` with the wrong position | Pass the true running sequence index `past_len` into `position_ids` during KV-cached decode |

## Related

- [Attention: query, key, value](attention-query-key-value.html)
- [The Transformer block and its parameters](the-transformer-block-and-its-parameters.html)
- [The KV cache](the-kv-cache.html)
- [Embeddings](embeddings.html)
- [Ch 3.2 · The Transformer Block](../vol-3/ch-3-2.html)
- [Lab 3.2](../vol-3/lab-3-2.html)
