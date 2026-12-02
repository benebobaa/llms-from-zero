# Gradient descent and the learning rate

## What and why

Gradient descent trains a network by stepping every weight downhill against its loss gradient: `w ← w − lr × ∂loss/∂w`. The learning rate (`lr`) is a chosen hyperparameter setting the step size. Too small and training crawls; too large and steps jump across the valley, causing loss spikes, bouncing, or divergence. Finding the narrow useful range—and pairing it with warm-up and decay in larger runs—governs whether training converges cleanly.

## Diagram

{{diagram ../../vol-1/diagrams/ch-1-1-06.jsx | Measured loss curves on 20 students across three learning rates in Lab 1.1}}

## Minimal example

From Ch 1.1 (`notebooks/src/lab-1-1-neuron.py`): nudge each weight against its gradient on every step:

```python
w1 -= lr * grad_w1
w2 -= lr * grad_w2
b  -= lr * grad_b
```

From `(0, 0, 0)` for `3000` steps, `lr = 0.1` reaches `20/20` at step `778` and finishes at loss `0.1928` with `0` uphill steps.

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `0.2654` (`20/20` at step `1556`) | Lab 1.1 loss after `3000` steps at `lr = 0.05` (`0` uphill steps) | Ch 1.1 |
| `0.1928` (`20/20` at step `778`) | Lab 1.1 loss after `3000` steps at `lr = 0.1` (`0` uphill steps) | Ch 1.1, Lab 1.1 |
| `7.996` (step `36`), `563` uphill steps | worst loss spike at `lr = 0.7`; settles at step `936`, ends `0.0367` | Ch 1.1 |
| `lr ≥ 0.75` | Lab 1.1 crashes from overshooting (a probability rounds to exactly `1.0`): step `236` at `0.75`, step `5` at `0.84`–`0.90` | Ch 1.1 |
| `lr = 2.0` (`16/16` dead) | kills all `16` ReLU units in Lab 1.3 playground 8c | Ch 1.3, Lab 1.3 |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Loss spikes to `7.996` or crashes (`lr ≥ 0.75`) | Step overshoots valley and pushes logits into overflow | Lower `lr`, use fused logit loss, add warm-up/decay |
| Loss freezes at `0.6931`; `16/16` ReLUs output `0` | Huge step (`lr = 2.0`) pushed pre-activations permanently `< 0` | Lower `lr`, switch to Adam/AdamW, or use GELU |
| Loss drops smoothly but crawls after thousands of steps | Learning rate is far too small for the gradient scale | Raise `lr` or switch to an adaptive optimizer |

## Related

- [The neuron](the-neuron.html)
- [Backpropagation](backpropagation.html)
- [PyTorch autograd and the training loop](pytorch-autograd-and-the-training-loop.html)
- [Ch 1.1 · A Single Neuron](../vol-1/ch-1-1.html)
- [Lab 1.1](../vol-1/lab-1-1.html)
