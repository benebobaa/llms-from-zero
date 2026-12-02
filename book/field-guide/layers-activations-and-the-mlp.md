# Layers, activations and the MLP

## What and why

A multi-layer perceptron (MLP) stacks layers of neurons with a nonlinear activation between them, carving curved boundaries no single neuron can draw. Each layer runs all its neurons over a batch as one matrix multiply plus broadcast bias (`Z = X W + b`), mapping `[batch, inputs]` to `[batch, hidden]`. Without a nonlinearity like ReLU (`max(0, z)`) or GELU, adjacent linear layers collapse into one matrix `W_eff = W1 W2`. Inside every Transformer block, a two-layer MLP (`d_model → 4·d_model → d_model`) holds nearly half the weights.

## Diagram

{{diagram ../../vol-1/diagrams/ch-1-3-05.jsx | A layer as a matrix multiply with tensor shapes for XOR and GPT-2 small}}

## Minimal example

From Ch 1.3: a two-layer MLP returning raw logits (`nn.Linear` stores `weight` transposed as `[out_features, in_features]`):

```python
class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim=1):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `(inputs + 1) · hidden` | learnable weights + biases in one linear layer | Ch 1.3 |
| `9` params (`8/8`, loss `0.0367`) | hand-set `2 → 2 → 1` ReLU MLP on `XOR_LIKE` | Ch 1.3, Lab 1.3 |
| `59.0 %` → `100.0 %` (loss `0.0005`) | spiral accuracy from `hidden = 1` (`5` params) to `32` (`129`); one run (`seed = 5`), accuracy measured on the training points; across seeds `32` units gave `100 %` every time, `2` units `50`–`76 %` | Ch 1.3, `data/lab-1-3-layers/hidden-size.csv` |
| `4,722,432` / block (`56,669,184` total) | GPT-2 small `768 → 3072 → 768` MLPs across `12` layers | Ch 1.3 |
| `0.25` vs `1.00` | max slope of sigmoid vs ReLU (over `10` layers with weights near size `1`: `0.25¹⁰ = 1 / 1,048,576`) | Ch 1.3 |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Two `nn.Linear` layers stall at `0.6931` (`2/8` on XOR) | Missing activation lets `W1 W2` collapse into one layer | Insert `F.relu` or `F.gelu` between linear layers |
| `16/16` ReLU units output `0` on every input at `lr = 2.0` (loss frozen at `0.6931`) | Dead ReLU: negative pre-activations have `0` output and slope, so plain SGD gives the unit no gradient | Lower `lr`, check initialisation, or use GELU |
| `RuntimeError: mat1 and mat2 shapes cannot be multiplied (8x2 and 3x4)` | `[8, 2]` input passed to `nn.Linear(3, 4)` (`weight.T` is `(3, 4)`) | Match `in_features` to the input's last dimension |

## Related

- [The neuron](the-neuron.html)
- [PyTorch autograd and the training loop](pytorch-autograd-and-the-training-loop.html)
- [The Transformer block and its parameters](the-transformer-block-and-its-parameters.html)
- [Ch 1.3 · Layers and PyTorch](../vol-1/ch-1-3.html)
- [Lab 1.3](../vol-1/lab-1-3.html)
