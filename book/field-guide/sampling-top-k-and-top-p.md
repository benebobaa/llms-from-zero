# Sampling: top-k and top-p

## What and why

Greedy decoding (`argmax`) is deterministic but loops on long outputs, while unfiltered sampling at high temperature lets tens of thousands of unlikely tail tokens produce word salad. `top-k` and `top-p` (nucleus sampling) zero out low-probability tail tokens and renormalise the survivors before drawing from the cumulative distribution. `top-k` keeps a fixed number `k` of top tokens regardless of confidence, whereas `top-p` keeps the smallest set of top tokens whose cumulative probability reaches at least `p`—shrinking to one token when the model is sure and expanding when many continuations fit.

## Diagram

{{diagram ../../vol-2/diagrams/ch-2-3-06.jsx | Sampling pipeline on five tokens: divide by T, softmax, apply top-k (k = 2) or top-p (p = 0.9), and renormalise}}

## Minimal example

From `notebooks/src/lab-2-3-softmax.py`: apply `top-p` after `softmax` by sorting probabilities descending, masking entries once cumulative probability reaches `p` (always keeping rank 0), and renormalising:

```python
def apply_top_p(probs, p):
    sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
    cum_p = torch.cumsum(sorted_p, dim=-1)
    remove = (cum_p - sorted_p) >= p
    remove[..., 0] = False                        # always keep at least one token
    kept = torch.zeros_like(probs).scatter(-1, sorted_idx, sorted_p.masked_fill(remove, 0.0))
    return kept / kept.sum(dim=-1, keepdim=True)
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `0.8176`, `0.1824` | five-token example renormalised after `top-k = 2` (`0.7067 + 0.1577 = 0.8644`) | Ch 2.3 |
| `0.7361`, `0.1643`, `0.0996` | five-token example renormalised after `top-p = 0.9` (`3` tokens, sum `0.9601`) | Ch 2.3 |
| `76.8 %` (`51.3 %`–`89.3 %`) | GPT-2 small mean repeated 4-gram share under greedy (`T = 0`, `5` prompts, `200` tokens) | Ch 2.3, Lab 2.3 |
| `0.4 %` / `19.9 %` | mean repeated 4-gram share at `T = 1.0` vs `T = 0.7, top-p = 0.9` (`15` runs each) | Ch 2.3, Lab 2.3 |
| `0.0039` / `0.0074` | max `|empirical − exact|` over `10,000` CDF draws (`T = 1.0`; `T = 1.0, top-p = 0.9`) | Lab 2.3, `data/lab-2-3-softmax/sampling-10k.csv` |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Greedy output loops: `"wearing a white robe and a white shirt"` occurs `16` times in `200` tokens, `14` of them as the full sentence (`82.2 %` rep-4) | `argmax` has no randomness to escape self-reinforcing loops | Sample with `top-p` (e.g. `0.9`) and `T > 0` |
| `NaN` probabilities after masking logits | Hand-written `top-k` with `k = 0` or a bad mask set every logit to `−∞` (`(−∞) − (−∞) = NaN`) | Treat `k <= 0` as disabled and always keep at least rank 0 in `top-p` |
| Same `seed` yields different text across GPUs or dynamic batch sizes | Floating-point sums add in different orders, flipping near-ties even at `T = 0` | Log model/hardware/settings and do not promise bit-identical served output |

## Related

- [Softmax and temperature](softmax-and-temperature.html)
- [Loss and cross-entropy](loss-and-cross-entropy.html)
- [Speculative decoding](speculative-decoding.html)
- [Ch 2.3 · Softmax, Cross-Entropy and Sampling](../vol-2/ch-2-3.html)
- [Lab 2.3](../vol-2/lab-2-3.html)
