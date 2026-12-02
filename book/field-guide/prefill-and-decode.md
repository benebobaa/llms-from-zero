# Prefill and decode

## What and why

Generating text splits every request into two phases with opposite hardware bottlenecks. **Prefill** processes the entire prompt of `P` tokens in one parallel pass, multiplying every weight matrix by `[1, P, d_model]` so arithmetic intensity scales with `P` and crosses the roofline ridge into compute-bound territory (`P > 95` on the RTX 3060). **Decode** then produces the reply one token at a time (`[1, 1, d_model]`), reading every weight from VRAM for a single multiply-add (`~1 FLOP/byte`), which makes it memory-bandwidth-bound — unless Python kernel-launch overhead slows it down first.

## Diagram

{{diagram ../../vol-6/diagrams/ch-6-1-02.jsx | The shape of the work: prefill multiplies the weights by a tall matrix of P tokens, decode by a single vector}}

## Minimal example

From `notebooks/src/lab-6-1-kvcache.py` (`generate_cache`: one prefill pass, then one-token decode steps):

```python
# Prefill: whole prompt [B, P] in one pass -> builds KV cache + first token
out = model.model(input_ids=ids, position_ids=torch.arange(P, device=DEVICE)[None], use_cache=True)
cache, nxt = out.past_key_values, last_token(out.last_hidden_state)

# Decode: one token [B, 1] per step, reading weights + cache
for i in range(1, n_new):
    out = model.model(input_ids=nxt[:, None], position_ids=torch.full((B, 1), P + i - 1, device=DEVICE),
                      past_key_values=cache, use_cache=True)
    nxt = last_token(out.last_hidden_state)
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `9.18 ms` (`108.9` tok/s) | Batch-1 decode weight-read ceiling for Qwen2.5-1.5B-Instruct fp16 (`3,087,428,608 B ÷ 336.2 GB/s`) | Ch 6.1 |
| `20.00 ms` (`50` tok/s) | Measured eager Python decode median (`46 %` of ceiling; `1,198` kernels/step) | Ch 6.1 |
| `11.68 ms` (`85.6` tok/s) | CUDA-graph decode at 16-token context (`78.6 %` of ceiling; GPU busy `11.71 ms`) | `data/lab-6-1-kvcache/decode-vs-context.csv` |
| `607.49 ms` (`6,743` tok/s) | Measured 4,096-token prefill TTFT (compute floor `458.3 ms`; `30×` one decode step) | `data/lab-6-1-kvcache/ttft.csv` |
| `0.85 × P` vs `~1 FLOP/byte` | Prefill vs decode arithmetic intensity against the 3060's `80.3` float16 ridge | Ch 6.1 |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Eager Python decode stalls at `20 ms` (`46 %` of bandwidth ceiling) while GPU is busy `11.7 ms` | Launching `1,198` small kernels/step takes Python `18` to `23 ms` with the profiler recording (an upper estimate: the unprofiled loop takes `19.7` to `21.7 ms`), still longer than the GPU's `11.7 ms`, so decode is overhead-bound | Replay decode steps from a CUDA graph (or use a serving engine like vLLM) to remove Python dispatch |
| Prefill of `32,768` tokens crashes with OOM even though its KV cache (`896 MiB`) easily fits in `8.39 GiB` free | Scoring every prompt position allocates `[32,768, 151,936]` fp16 logits (`9.27 GiB`) | Compute `lm_head` only on the last prompt position (`out.last_hidden_state[:, -1, :]`) |
| A long prompt (`8,192` tokens, `1.26 s` prefill) freezes every other decoding user's token stream | Unchunked prefill monopolises the GPU for over a second while decode waits | Enable chunked prefill (`--max-num-batched-tokens`) or disaggregate prefill and decode onto separate GPUs |

## Related

- [The KV cache](the-kv-cache.html)
- [TTFT and TPOT](ttft-and-tpot.html)
- [Batching and continuous batching](batching-and-continuous-batching.html)
- [Chunked prefill](chunked-prefill.html)
- [Ch 6.1 · Prefill, Decode and the KV Cache](../vol-6/ch-6-1.html)
- [Lab 6.1](../vol-6/lab-6-1.html)
