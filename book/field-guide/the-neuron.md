# The neuron

## What and why

An artificial neuron multiplies each input by a learned weight, adds a bias, and applies an activation function such as the sigmoid `σ(z) = 1 / (1 + e⁻ᶻ)`. Weights rotate the decision boundary `z = 0` while the bias shifts it without turning. Alone, one sigmoid neuron is logistic regression and draws only one straight line (or flat plane). Stacking neurons into layers turns those sums into matrix multiplies that carve curved boundaries.

## Diagram

{{diagram ../../vol-1/diagrams/ch-1-1-02.jsx | One artificial neuron with real numbers on every wire (Ch 1.1)}}

## Minimal example

From `notebooks/src/lab-1-1-neuron.py`: predict exam pass probability for `x1 = 6.0` (studied), `x2 = 7.5` (slept) with the Ch 1.2 weights:

```python
import math

def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))

def neuron(w1, w2, b, studied, slept):
    return sigmoid(w1 * studied + w2 * slept + b)

neuron(1.1, 0.8, -10.5, 6.0, 7.5)   # z = 2.1 -> 0.890903
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `σ(0) = 0.5000` | output at `z = 0` (all-zero weights; undecided) | Ch 1.1 |
| `σ(2) = 0.8808`, `σ(6) = 0.9975` | sigmoid outputs showing flat tails | Ch 1.1 |
| `0.25` | max slope of `σ'(z) = σ(z)(1 − σ(z))` at `z = 0` | Ch 1.2, Ch 1.3 |
| `w1 = 1.116, w2 = 0.826, b = −10.459` | learned weights on 20 students (`20/20`, loss `0.1928`) | Ch 1.1, Lab 1.1 |
| `0.6931` (`log 2`) | starting loss of an all-zero neuron (`10/20` right) | Ch 1.1, Lab 1.1 |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Loss stays pinned at `0.6931` on XOR-like data | One neuron draws one straight line and cannot split opposite corners | Add a hidden layer with a nonlinearity (Ch 1.3) |
| `ValueError: math domain error` from large weights or a big learning rate | `σ(z)` rounds to exact `1.0`, so `log(1 − p)` takes `log(0)`; a loss that writes both terms and multiplies the unused one by `0` crashes even for a student the neuron got right | Use fused `F.binary_cross_entropy_with_logits` |
| Hidden sigmoid units stop learning in deep nets | Flat tails (`σ'(±4) = 0.0177`) shrink gradients toward zero | Use ReLU or GELU in hidden layers |

## Related

- [Loss and cross-entropy](loss-and-cross-entropy.html)
- [Gradient descent and the learning rate](gradient-descent-and-the-learning-rate.html)
- [Layers, activations and the MLP](layers-activations-and-the-mlp.html)
- [Ch 1.1 · A Single Neuron](../vol-1/ch-1-1.html)
- [Lab 1.1](../vol-1/lab-1-1.html)
