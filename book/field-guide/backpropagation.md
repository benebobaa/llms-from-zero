# Backpropagation

## What and why

Backpropagation computes exact gradients for every weight in one backward pass, replacing `2W` numerical nudging passes with roughly twice one forward pass of arithmetic. It records operations in a computational graph, keeps intermediate activations, and walks backward in reverse topological order multiplying each node's upstream gradient by its local derivative (the chain rule). When a value feeds multiple branches, its gradients add (`+=`). The trade-off is memory: forward activations stay alive until backward consumes them.

## Diagram

{{diagram ../../vol-1/diagrams/ch-1-2-04.jsx | Computational graph for the worked student with forward values above and gradients below}}

## Minimal example

From `notebooks/src/lab-1-2-backprop.py`: each `Value` operation records its children and accumulates gradients with `+=`:

```python
def __mul__(self, other):
    out = Value(self.data * other.data, (self, other), "*")
    def _backward(grad):
        self.grad += other.data * grad
        other.grad += self.data * grad
    out._backward = _backward
    return out
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `~3×` one forward pass | forward + backward cost (`~2×` for backward), independent of `W` | Ch 1.2 |
| `932.005` vs `124.084 ms` (`7.51×`) | Lab 1.2 step time at `n = 512` (`513` params): float nudging vs `Value` | Ch 1.2, `data/lab-1-2-backprop/step-time.csv` |
| `6.37 × 10⁻¹⁰` / `2.74 × 10⁻¹⁰` | max relative error vs centred finite difference (`h = 10⁻⁵`) | Ch 1.2, Lab 1.2 |
| `2.107 × 10⁻²¹` | `dy/dx` after `32` chained sigmoids (`σ'(z) ≤ 0.25`) | Ch 1.2, Lab 1.2 |
| `−0.654581`, `−0.818226`, `−0.109097` | exact `dL/dw1`, `dL/dw2`, `dL/db` on Ch 1.2's worked student | Ch 1.2, Lab 1.2 |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| `x * x` at `x = 3.0` returns `grad = 3.0` (`50 %` error) | Backward used `=` instead of `+=`, overwriting one branch | Accumulate with `+=` and verify with `grad_check` |
| Diamond graph has `a.grad = 18.0` yet `x.grad = 9.0` | Breadth-first traversal ran `a` before `b` finished | Walk the graph in reverse topological order |
| Early-layer gradients collapse (`2.107 × 10⁻²¹` at depth 32) | Multiplying many slopes `< 1` shrinks gradients exponentially | Use ReLU/GELU and residual connections |

## Related

- [Gradient descent and the learning rate](gradient-descent-and-the-learning-rate.html)
- [PyTorch autograd and the training loop](pytorch-autograd-and-the-training-loop.html)
- [Activation checkpointing](activation-checkpointing.html)
- [Ch 1.2 · Gradients and Backpropagation](../vol-1/ch-1-2.html)
- [Lab 1.2](../vol-1/lab-1-2.html)
