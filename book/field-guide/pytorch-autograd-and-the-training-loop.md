# PyTorch autograd and the training loop

## What and why

PyTorch replaces scalar `Value` objects with hardware-accelerated tensors that build a dynamic computational graph whenever `requires_grad=True`. One five-line loop trains any model: forward pass, loss, `optimizer.zero_grad()`, `loss.backward()`, and `optimizer.step()`. Moving model and data to a GPU takes only `.to(device)`, though tiny models run faster on CPU due to GPU launch overhead. Wrapping evaluation in `with torch.no_grad():` disables graph tracking to save memory and time.

## Diagram

{{diagram ../../vol-1/diagrams/lab-1-3-01.jsx | Lab 1.3 path: hand-set 2-2-1, PyTorch five-line loop, spirals sweep, CPU vs GPU}}

## Minimal example

From Ch 1.3: the five-line training loop with raw logits and `F.binary_cross_entropy_with_logits`:

```python
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
for step in range(2000):
    logits = model(X)                                        # 1. forward
    loss = F.binary_cross_entropy_with_logits(logits, y)     # 2. loss
    optimizer.zero_grad()                                    # 3. clear grads
    loss.backward()                                          # 4. backward
    optimizer.step()                                         # 5. update
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `0.7375 → 0.0082` (`8/8`) | `MLP(2, 2, 1)` loss on `XOR_LIKE` over `2000` SGD steps (`lr = 0.1`) | Ch 1.3, Lab 1.3 |
| `0.077` vs `0.642 ms` (`8.3×` slower) | `2 → 2 → 1` (`9` params, batch `8`): M1 CPU vs M1 GPU (`mps`) | Ch 1.3, `data/lab-1-3-layers/device-speed.csv` |
| `0.215` vs `0.464 ms` (`2.2×` slower) | `2 → 2 → 1`: PC CPU vs RTX 3060 (`cuda`) | Ch 1.3, `data/lab-1-3-layers/device-speed-rtx3060.csv` |
| `8.872` vs `0.669 ms` (`13.3×` faster) | `512 → 2048 → 512` (`2,099,712` params, batch `256`): PC CPU vs RTX 3060 | Ch 1.3, `data/lab-1-3-layers/device-speed-rtx3060.csv` |
| `0.94 → 5.14` | summed gradient norm (each parameter's gradient length, added) climbing by step `20` when `optimizer.zero_grad()` is omitted | Ch 1.3, Lab 1.3 |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Summed gradient norm climbs (`0.94 → 5.14`) and loss stalls near `0.50` | `optimizer.zero_grad()` omitted, so `.grad` accumulates stale slopes | Call `optimizer.zero_grad()` before every backward pass |
| `RuntimeError`: tensors on different devices | Model moved to `cuda`/`mps` while `X` or `y` stayed on `cpu` | Move both model and data with `.to(device)` |
| Out of memory during validation or plotting | Autograd kept saving activations with no `.backward()` to free them | Wrap evaluation in `with torch.no_grad():` |

## Related

- [Backpropagation](backpropagation.html)
- [Layers, activations and the MLP](layers-activations-and-the-mlp.html)
- [Gradient accumulation](gradient-accumulation.html)
- [Ch 1.3 · Layers and PyTorch](../vol-1/ch-1-3.html)
- [Lab 1.3](../vol-1/lab-1-3.html)
