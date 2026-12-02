# Loss and cross-entropy

## What and why

A loss function turns "how wrong the model is" into one smooth number that gradients can follow, because accuracy only jumps when a decision flips. Cross-entropy scores a prediction by `−log p` of the true outcome: near zero when confident and right, `log 2 ≈ 0.693` for a two-class coin flip, and unbounded when confidently wrong. Extending binary cross-entropy from two classes to a vocabulary of size `V` gives next-token cross-entropy, the training loss of every language model in this book. Paired with softmax (or sigmoid), its gradient with respect to raw logits simplifies cleanly to `p − onehot(y)`, avoiding flat tails.

## Diagram

{{diagram ../../vol-2/diagrams/ch-2-3-05.jsx | Cross-entropy gradient p − onehot(y): pulls the true logit up and pushes wrong logits down}}

## Minimal example

From Ch 2.3: flatten `[batch, seq, V]` raw logits to `[N, V]` and `[batch, seq]` integer targets to `[N]`, then pass raw logits directly to `F.cross_entropy`:

```python
import torch.nn.functional as F

# logits: [8, 1024, 50257], targets: [8, 1024]
loss = F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1))
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `0.693` (`log 2`) | binary cross-entropy of an undecided `p = 0.5` prediction | Ch 1.1 |
| `0.105` vs `4.605` | `−log p` at `p = 0.9` (confident right) vs `p = 0.01` (confidently wrong) | Ch 1.1 |
| `10.825` (`log 50,257`) | expected step-zero cross-entropy for GPT-2's `50,257`-token vocabulary | Ch 2.3 |
| `9.825` (`≈ log 50,257 − 1`) | loss floor if `softmax` is applied twice before `F.cross_entropy` | Ch 2.3 |
| `1.65 GB` / `8.41 GB` | `float32` logits memory at `8 × 1,024` (`V = 50,257`) and `8 × 2,048` (`V = 128,256`) | Ch 2.3 |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| `ValueError: math domain error` or `NaN` in custom loss | `log(softmax(z))` underflows a probability to `0.0` and takes `log(0)` | Pass raw logits to `F.cross_entropy` (or `F.binary_cross_entropy_with_logits`) |
| Loss stalls near `9.825` on `V = 50,257` with no error | Calling `softmax` before `F.cross_entropy` applies softmax twice | Return raw logits from `model.forward()`, never probabilities |
| Step-zero loss is `30` instead of `≈ log V` | Overconfident initial weights | Check weight initialisation |
| Step-zero loss is right, but the loss falls toward `0` within about a hundred steps (`0.95` against `5.07` in a small rerun) | Targets not shifted by one token: each position predicts the token it was given. A fresh model hides this at step zero (`10.02` against `11.06` on GPT-2 small) | Verify targets are shifted by one token; watch the first hundred steps, not only step zero |

## Related

- [Softmax and temperature](softmax-and-temperature.html)
- [Perplexity](perplexity.html)
- [Backpropagation](backpropagation.html)
- [Ch 2.3 · Softmax, Cross-Entropy and Sampling](../vol-2/ch-2-3.html)
- [Lab 2.3](../vol-2/lab-2-3.html)
