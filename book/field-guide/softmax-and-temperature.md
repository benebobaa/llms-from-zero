# Softmax and temperature

## What and why

Softmax converts a model's raw output scores (logits) into a probability distribution over the vocabulary: `p_i = e^(z_i) / Σ e^(z_j)`. Because only differences between logits matter (`p_i / p_j = e^(z_i − z_j)`), subtracting the maximum logit `m = max(z)` leaves the exact probabilities unchanged while preventing `e^z` from overflowing to `inf` and `NaN`. Temperature `T` divides every logit by `T` before softmax: `T < 1` stretches logit gaps to sharpen the distribution toward greedy decoding (`T → 0`), `T = 1` preserves the trained distribution, and `T > 1` flattens it toward uniform.

## Diagram

{{diagram ../../vol-2/diagrams/ch-2-3-02.jsx | Softmax in two steps: raw logits exponentiated and divided by their sum}}

## Minimal example

From `notebooks/src/lab-2-3-softmax.py`: subtract the max logit before `exp` and scale logits by `1 / T`:

```python
def softmax_stable(z, temperature=1.0, dim=-1):
    scaled = z / temperature
    m = scaled.max(dim=dim, keepdim=True).values
    ez = torch.exp(scaled - m)
    return ez / ez.sum(dim=dim, keepdim=True)
# On [4.0, 2.5, 2.0, 1.0, -1.0]: T=1.0 -> p[0]=0.7067 | T=0.5 -> 0.9340 | T=2.0 -> 0.4661
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `11.0899` (`float16`), `88.72` (`fp32`/`bf16`) | `log(max)`: threshold where naive `e^z` overflows to `inf` | Ch 2.3 |
| `0.7067` → `0.9340` (`T=0.5`) / `0.4661` (`T=2.0`) | top token `" time"` probability on `[4.0, 2.5, 2.0, 1.0, −1.0]` | Ch 2.3 |
| `90.0 %` → `1.32 %` (`1.3 %`) | top token probability collapse at `T = 2.0` on `V = 50,257` with no tail filter | Ch 2.3, Lab 2.3 |
| `76.8 %` vs `0.4 %` | mean repeated 4-gram share on GPT-2 small (`200` tokens): greedy (`T=0`) vs `T=1.0` | Ch 2.3, Lab 2.3 |
| `2.74e-06` | max abs diff of hand `softmax_stable` vs `F.softmax` on `[64, 50,257]` `fp32` | Lab 2.3 |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| `[NaN, NaN, 0]` in `float16` on logits `[12, 14, 11]` | Naive `e^z` overflows `65,504` past `11.0899` and divides `inf / inf` | Subtract `m = max(z)` before calling `exp` (or use `F.softmax` in `fp32`) |
| `log(softmax([0, −120]))` returns `[0.0, −inf]` in `fp32` | Small probability underflows to `0.0` before `log` | Compute `log_softmax` directly via log-sum-exp (or pass raw logits to `F.cross_entropy`) |
| Unfiltered `T = 2.0` emits incoherent word salad on `V = 50,257` | `50,256` junk tail tokens overwhelm the top token (`90 % → 1.3 %`) | Cut the tail with `top-p` before raising `T`, or lower `T` |

## Related

- [Loss and cross-entropy](loss-and-cross-entropy.html)
- [Sampling: top-k and top-p](sampling-top-k-and-top-p.html)
- [Online softmax and FlashAttention](online-softmax-and-flashattention.html)
- [Ch 2.3 · Softmax, Cross-Entropy and Sampling](../vol-2/ch-2-3.html)
- [Lab 2.3](../vol-2/lab-2-3.html)
