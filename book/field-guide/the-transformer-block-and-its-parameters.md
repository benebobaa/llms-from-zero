# The Transformer block and its parameters

## What and why

A pre-norm Transformer block combines two residual branches: `LayerNorm → multi-head attention → add` to move information across tokens, followed by `LayerNorm → d → 4d → d GELU MLP → add` to transform each token independently. Because input and output share the exact shape `[B, T, d_model]`, stacking 12 or 96 blocks is a plain loop. Two-thirds of every block's weights sit in the MLP (`8d² + 5d`) and one-third in attention (`4d² + 4d`), while LayerNorm takes under `0.05 %`; at large scale, block weights dominate and total model size follows `params ≈ 12 L d²`.

## Diagram

{{diagram ../../vol-3/diagrams/ch-3-2-02.jsx | Pre-norm Transformer block: residual stream, tensor shapes, and pre-norm vs post-norm}}

## Minimal example

From `notebooks/src/lab-3-2-block.py` (`TransformerBlock` forward pass):

```python
x = x + self.attn(self.ln1(x))   # [B, T, d] -> [B, T, d]
x = x + self.mlp(self.ln2(x))    # [B, T, d] -> [B, T, 4d] -> [B, T, d]
```

Check GPT-2 small (`d = 768, L = 12, V = 50,257, T_max = 1,024`, tied `lm_head`): one block holds `12(768²) + 13(768) = 7,087,872` parameters; 12 blocks plus `wte`, `wpe`, and `ln_f` sum to `124,439,808`.

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `12d² + 13d` | Parameters in one GPT-2 block (`4d² + 4d` attn, `8d² + 5d` MLP, `4d` LayerNorms) | Ch 3.2 |
| `7,087,872` | One GPT-2 small block (`33.33 %` attn, `66.63 %` MLP, `0.04 %` LayerNorms) | `data/lab-3-2-block/param-breakdown.csv` |
| `124,439,808` | GPT-2 small total (`85,054,464` in 12 blocks, `38,597,376` tied `wte`, `786,432` `wpe`, `1,536` `ln_f`) | `data/lab-3-2-block/param-breakdown.csv` |
| `49,984` | Lab 3.2 test block at `d = 64` (`12 × 64² + 13 × 64`) | Ch 3.2 |
| `96.9 %` | Block share at `d = 4,096, L = 32` (`6,444,154,880` block vs `205,852,672` tied `wte`) | Ch 3.2 |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Deep post-norm stack diverges early unless warm-up is tuned tightly | Placing LayerNorm on the residual spine forces gradients through `2L` norm divisions | Use pre-norm (`x + sublayer(ln(x))`) with one final `ln_f` before the output layer |
| Residual stream variance grows with depth (`act_std: 1.10 → 1.99` at `L = 32`) | Every block adds onto the residual stream at full initial scale | Scale initial weights of residual-writing projections (`w_o`, `fc2`) by `1 / √(2L)` |
| Parameter count mismatches published GPT-2 small by `38,597,376` | Output projection `lm_head.weight` allocated separately instead of tied to `wte.weight` | Tie `lm_head.weight = wte.weight` and verify against the closed-form formula |

## Related

- [Residual connections and LayerNorm](residual-connections-and-layernorm.html)
- [Multi-head attention](multi-head-attention.html)
- [Position: learned embeddings and RoPE](position-learned-embeddings-and-rope.html)
- [Layers, activations and the MLP](layers-activations-and-the-mlp.html)
- [Ch 3.2 · The Transformer Block](../vol-3/ch-3-2.html)
- [Lab 3.2](../vol-3/lab-3-2.html)
