# Speculative decoding

## What and why

Because verifying `k + 1` tokens in one forward pass reads a 16-bit target model's weights once and costs nearly the same as decoding one token, **speculative decoding** lets a small draft model propose `k` tokens cheaply and checks all of them in a single target pass. The engine keeps the longest prefix the target agrees with plus one target token of its own (`1` to `k + 1` tokens per round), using rejection sampling `min(1, p(x) / q(x))` so the output distribution matches the target unchanged. It only speeds up generation when the step is memory-bound, the acceptance rate `α` is high, and the draft step is much cheaper than the target (`c = t_draft / t_target ≪ 0.3`).

## Diagram

{{diagram ../../vol-6/diagrams/ch-6-3-09.jsx | One round of speculative decoding: k cheap draft steps, one verification pass, keep the longest agreeing prefix}}

## Minimal example

From `notebooks/src/lab-6-3-quant.py` (expected tokens per round and speed-up):

```python
def expected_tokens(alpha, k):
    return (k + 1) if alpha >= 1 else (1 - alpha ** (k + 1)) / (1 - alpha)

def predicted_speedup(alpha, k, t_draft, t_target, t_verify=None):
    t_verify = t_target if t_verify is None else t_verify
    return expected_tokens(alpha, k) * t_target / (k * t_draft + t_verify)

# alpha = 0.7, k = 4 -> 2.77 tokens/round; with c = 0.3 -> 1.26x speed-up
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `12.49 ms` → `13.96 ms` (`1.12×`) | 16-bit 1.5B graph forward pass for `1` vs `9` tokens (vs `8.33 → 15.53 ms`, `1.86×` for `5` tokens in NF4) | `data/lab-6-3-quant/verify-cost.csv` |
| `0.804` (`3.44` tok/round) | Measured acceptance rate `α` and tokens/round for 0.5B draft + 1.5B target at `k = 4` (graph, 6 prompts) | `data/lab-6-3-quant/spec-decode.csv` |
| `0.73×` eager / `1.05×` graph | Average speed-up at `k = 4` (`c = 0.84` eager `17.66 / 20.93 ms`; `c = 0.48` graph `6.53 / 13.53 ms`; the step times were printed by the notebook, and the CSV's formula columns reproduce `c`) | `data/lab-6-3-quant/spec-decode.csv`, `reruns/csv_arithmetic-output.txt` |
| `1.535×` (`α = 0.97`) | Best single run: Python-code prompt at `k = 6` in graph mode (story prompt at `k = 3`: `0.96×`, `α = 0.71`) | `data/lab-6-3-quant/spec-decode.csv` |
| `0.00028` (`0.6500`) | Max empirical gap from `p` over `2,000,000` draws of the sampling rule (theory acceptance `0.650`; accepted share of the draws `0.64998`, from the CPU rerun) | `data/lab-6-3-quant/spec-sampling-exact.csv`, `reruns/sampling_acceptance-output.txt` |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| `IndexError` (`151,645` > `50,257`), or clamped loop accepts `3.2 %` and runs at `0.46×` speed | Draft model (`GPT-2 124M`) uses a different tokenizer from the target (`Qwen2.5-1.5B`) | Pair only models with identical tokenizers and log acceptance rate `α` in production |
| Speculation is slower (`0.58×`–`0.75×` eager; `0.68×` in `transformers` `generate`; `0.70×` on NF4 target) | Draft cost ratio `c` is too high (`0.84` eager) or quantized target lacks a fast multi-token verify kernel (`1.86×` at `5` tokens) | Use CUDA graphs, pick a much smaller draft (`c < 0.3`), and verify `t_verify` stays close to `t_target` |
| `6` of `84` greedy runs diverge from plain decode at a single token | Two candidate logits (`21.047` vs `21.062`, gap `0.016`) are one fp16 ULP (`0.0156`) apart; batched verify sums in different order | Expect exact equivalence in exact maths and up to 1-ULP ties in 16-bit floats |

## Related

- [Quantization](quantization.html)
- [Prefill and decode](prefill-and-decode.html)
- [Sampling: top-k and top-p](sampling-top-k-and-top-p.html)
- [Batching and continuous batching](batching-and-continuous-batching.html)
- [Ch 6.3 · Quantization and Speculative Decoding](../vol-6/ch-6-3.html)
- [Lab 6.3](../vol-6/lab-6-3.html)
