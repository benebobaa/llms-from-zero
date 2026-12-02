# Residual connections and LayerNorm

## What and why

Deep Transformers need both residual connections and LayerNorm together: residual additions (`y = x + f(x)`) create a `+1` gradient highway straight back to layer 1 so gradients do not vanish, while LayerNorm rescales each token vector across its own `d_model` features (`dim = -1`) so residual sums do not explode. Modern LLMs place LayerNorm *before* each sublayer (pre-norm) so the residual spine holds only additions, finishing with one final LayerNorm (`ln_f`) before the output head. Unlike BatchNorm, LayerNorm uses only a token's own features, giving identical behaviour at `batch = 1` and zero cross-example leakage.

## Diagram

{{diagram ../../vol-3/diagrams/ch-3-2-04.jsx | Layer-1 gradient norms and activation std across depths 2 to 32 for all four ablations (Lab 3.2)}}

## Minimal example

From `notebooks/src/lab-3-2-block.py` (`layer_norm_by_hand` and pre-norm residual update):

```python
def layer_norm_by_hand(x, gamma, beta, eps=1e-5):
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, unbiased=False, keepdim=True)
    return gamma * (x - mean) / torch.sqrt(var + eps) + beta

x = x + attn(ln1(x))
x = x + mlp(ln2(x))
```

On `[3, 9, 11, 17]`, `μ = 10.0`, `σ² = 25.0`, and `x̂ = [-1.4, -0.2, +0.2, +1.4]`; scaling by `10` or shifting by `+100` gives the exact same normalised vector (`max diff ≤ 3.58e-07`).

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `3.61e-02` / `1.99` | Pre-norm + residual at `L = 32`: layer-1 `‖∂L/∂W_q0‖` and `act_std` (one seed, `0`: read as direction, not exact sizes) | Ch 3.2 |
| `4.54e-10` | Layer-1 `‖∂L/∂W_q0‖` at `L = 32` with LayerNorm but no residuals (block 1 as a whole still gets `4.63e-01`, so LayerNorm keeps the block-level gradient alive) | Ch 3.2 |
| `10.65` / `4.32e+01` | `act_std` and `‖∂L/∂block_0‖` at `L = 32` with residuals but no LayerNorm (this variant also drops `ln_f`; with `ln_f` put back the growth is about `3.2×`, not `76×`) | Ch 3.2 |
| `0.00e+00` | Layer-1 gradient norms at `L = 32` with neither residuals nor LayerNorm | Ch 3.2 |
| `2.7280` / `6.5524` | `B = 1` mismatch and cross-example leak when normalising across `dim = 0` | Ch 3.2 |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Layer-1 attention query gradients vanish (`4.538e-10` with LN, `0.000e+00` without LN) while layer 32 trains normally; with LN, block 1 as a whole still gets `4.63e-01` | Residual addition `x +` removed; gradients multiply through 64 sublayer Jacobians | Restore `x = x + sublayer(ln(x))` on both attention and MLP branches |
| Activations grow to `act_std = 10.65` and layer-1 block gradients jump `76×` (`0.569` → `43.24`) at `L = 32` | LayerNorm omitted while residual additions keep adding onto an unscaled stream. The `76×` has two causes: dropping `ln_f` inflates every gradient (with only `ln_f` put back: `3.2×`), so only a small part is the stream growing | Add pre-norm LayerNorm before each sublayer, final `ln_f`, and `1 / √(2L)` init scaling on `w_o` and `fc2` |
| Healthy on `B = 16`, collapses to `0.0` at `B = 1` and changes when other batch items change (`6.5524` leak) | Normalising across batch `dim = 0` (or using BatchNorm) instead of feature `dim = -1` | Use `nn.LayerNorm(d_model)` over `dim = -1`; assert `batch = 1` matches slice `[0]` of a batch |

## Related

- [The Transformer block and its parameters](the-transformer-block-and-its-parameters.html)
- [Backpropagation](backpropagation.html)
- [Training a tiny GPT](training-a-tiny-gpt.html)
- [Ch 3.2 · The Transformer Block](../vol-3/ch-3-2.html)
- [Lab 3.2](../vol-3/lab-3-2.html)
