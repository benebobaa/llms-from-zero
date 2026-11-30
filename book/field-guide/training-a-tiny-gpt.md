# Training a tiny GPT

## What and why

A GPT wires token and position embeddings, a stack of causal Transformer blocks, a final LayerNorm, and a tied output head into a next-token cross-entropy loop. Each random window of `T + 1` tokens yields `T` training examples at once (`x = data[i : i+T]`, `y = data[i+1 : i+T+1]`), trained with AdamW, linear warm-up plus cosine decay, and gradient clipping at norm `1.0`. You read a run from three signals together: whether step-zero loss starts near `log V`, how fast validation loss drops below the unigram baseline without separating sharply from train loss, and what the generated text actually looks like.

## Diagram

{{diagram ../../vol-3/diagrams/ch-3-3-05.jsx | Reference TinyGPT training and validation loss (RTX 3060) against log V and unigram loss}}

## Minimal example

From `notebooks/src/lab-3-3-tinygpt.py` (core training step):

```python
lr = lr_at(step, max_lr, warmup, steps)
for g in opt.param_groups:
    g["lr"] = lr
x, y = get_batch(data_train, batch, gen, device)
with autocast_for(device):
    _, loss = model(x, y)
opt.zero_grad(set_to_none=True)
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
opt.step()
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `3,263,232` | Reference TinyGPT weights (`L = 4, H = 4, d = 128, T = 256, V = 19,040` tied) | Ch 3.3 |
| `9.8543` (`log 19,040`) | Expected step-0 loss (measured `9.8723` train, `9.8731` val); unigram baseline `6.0062` | Ch 3.3 |
| `2.0653` (±`0.0074`) | Final validation loss over all `2,240` windows (perplexity `7.9`) after `8,000` steps (`131,072,000` tokens) | Ch 3.3 |
| `334,406` tokens/s | RTX 3060 bfloat16 batch-64 speed (`395` s of steps for reference run; `34×` M1 CPU) | Ch 3.3 |
| `22.1` MB | Activations saved per forward pass without `torch.no_grad()` (`1.37×` slower GPU generation) | Ch 3.3 |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| No crash or `NaN`, yet val loss stalls near unigram (`5.83` vs healthy `4.47` at step 200; unigram `6.0062`) | Learning rate `100×` too high; clipping bounds step length but not bad direction | Lower `max_lr` (reference `2 × 10⁻³`), keep linear warm-up (`200` steps) and cosine decay to `0.1×` |
| Reported validation loss drops to `2.88` while unseen-story loss rebounds from `4.67` to `4.74` | Evaluating on windows from the training slice (`50,000` tokens memorised by `3,263,232` weights) | Split by whole story before tokenising and evaluate on fixed held-out validation windows |
| Generation leaks `22.1` MB/pass, slows `1.37×` on GPU, and varies on identical inputs when dropout exists | Autograd left on and model left in train mode during inference | Wrap generation in `torch.no_grad()` and call `model.eval()` |

## Related

- [The Transformer block and its parameters](the-transformer-block-and-its-parameters.html)
- [Loss and cross-entropy](loss-and-cross-entropy.html)
- [Gradient descent and the learning rate](gradient-descent-and-the-learning-rate.html)
- [Looking inside: attention maps, probes, logit lens](looking-inside-attention-maps-probes-logit-lens.html)
- [Ch 3.3 · A Tiny GPT](../vol-3/ch-3-3.html)
- [Lab 3.3](../vol-3/lab-3-3.html)
