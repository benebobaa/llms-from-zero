# The KV cache

## What and why

Because causal attention prevents earlier tokens from depending on later ones, a token's key `k_i` and value `v_i` in every layer never change once computed. The **KV cache** stores those past keys and values in GPU memory so each decode step computes `q, k, v` only for the single new token, appends `k` and `v`, and attends `q` against the cached history instead of recomputing the whole prefix. Queries are used once and never cached. Cache size scales linearly with layers, key-value heads, context length, and batch size, making it the primary capacity limit of an LLM server — which is why modern models use grouped-query attention (GQA) to shrink `kv_heads`.

## Diagram

{{diagram ../../vol-6/diagrams/ch-6-1-04.jsx | KV cache of one sequence: one K and one V tensor per layer, shaped [batch, kv_heads, tokens, head_dim]}}

## Minimal example

From `notebooks/src/lab-6-1-kvcache.py` (`kv_bytes` formula verified to the exact byte via `torch.cuda.memory_allocated()`):

```python
def kv_bytes(tokens, batch=1, kv_heads=2, layers=28, head_dim=128, item=2):
    return 2 * layers * kv_heads * head_dim * item * tokens * batch

# Qwen2.5-1.5B-Instruct (fp16, GQA 12 query / 2 KV heads):
# kv_bytes(1)    == 28,672 B (28 KiB/token; 6x smaller than 12-head MHA: 172,032 B)
# kv_bytes(4096) == 117,440,512 B (112 MiB per 4,096-token sequence)
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `28,672` B (`28 KiB`) | Qwen2.5-1.5B-Instruct fp16 KV cache per token (`2 × 28 × 2 × 128 × 2`), measured exact | `data/lab-6-1-kvcache/kv-bytes.csv` |
| `112 MiB` / `2 GiB` / `512 MiB` / `1.25 GiB` | 4,096-token fp16 cache: Qwen2.5-1.5B, Llama 2 7B (MHA), Llama 3 8B (GQA), Llama 2 70B (GQA) | Ch 6.1 (`data/models.json`) |
| `543` vs `147,200` (`271×`) | Positions processed for 32 prompt + 512 new tokens, with vs without cache (`10.28 s` vs `24.98 s`, `2.4×`) | Ch 6.1 |
| `74` fit / `78` OOM | Allocation test of 4,096-token sequences in `8.39 GiB` free VRAM on the RTX 3060: only `69`, `74`, `78`, `84` were tried, so the limit lies between `74` and `77` (formula `76.7`) | `data/lab-6-1-kvcache/oom.csv` |
| `2.87 ms` vs `1.80 ms` | At 16,384 tokens, rebuilding a growing cache via `torch.cat` costs more than reading it in attention | `data/lab-6-1-kvcache/decode-kernels.csv` |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Output degrades to `12` unique tokens in `40` and repeats `heavedaved…` (vs `30` unique correctly; printed output in `data/lab-6-1-kvcache/failure-7a-output.txt`) | Each decode step runs on a copy of the prefill cache that is discarded instead of updated | Pass and retain the updated `past_key_values` object across every decode iteration |
| Fluent English with no error, yet the 2nd generated token diverges and only `2` of `60` match | `position_ids` restarted at `0` on decode; RoPE rotates new `q, k` with wrong positions | Pass `position_ids = prompt_len + step - 1` matching the cached sequence length |
| `OutOfMemoryError` once `78` users reach 4,096 tokens, or decode slows from `torch.cat` copies (`2.87 ms`) | Unbounded per-user cache growth or naive concatenation copying the whole cache every step | Budget capacity from `free_mem ÷ (per_token_bytes × context)` and use pre-allocated paged blocks (PagedAttention) |

## Related

- [Prefill and decode](prefill-and-decode.html)
- [PagedAttention and prefix caching](pagedattention-and-prefix-caching.html)
- [Position: learned embeddings and RoPE](position-learned-embeddings-and-rope.html)
- [The causal mask](the-causal-mask.html)
- [Ch 6.1 · Prefill, Decode and the KV Cache](../vol-6/ch-6-1.html)
- [Lab 6.1](../vol-6/lab-6-1.html)
