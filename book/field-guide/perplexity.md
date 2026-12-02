# Perplexity

## What and why

Perplexity is `e^loss`, converting average next-token cross-entropy loss (in natural-log nats) into an effective branching factor: "as uncertain as choosing uniformly among this many tokens." A model that guesses uniformly over GPT-2's `V = 50,257` tokens has loss `log 50,257 = 10.825` and perplexity `50,257`, and a freshly initialised model starts near that (`10.8254` for a random untied model; `11.06` for tied GPT-2 small); as training improves predictions, loss falls toward `2.0` and perplexity drops to `7.4`. Because perplexity is computed *per token* over a specific evaluation window, it is only comparable across models that share the exact same tokenizer, held-out text, and context window. To compare models with different tokenizers, divide total negative log-likelihood in bits by the text's UTF-8 bytes (**bits per byte**).

## Diagram

{{diagram ../../vol-2/diagrams/ch-2-3-04.jsx | Cross-entropy loss from 0 to 11 mapped onto perplexity e^loss beneath it}}

## Minimal example

From Ch 2.3 and Ch 2.1: compute perplexity from mean natural-log cross-entropy, or bits per byte when tokenizers differ:

```python
import math

loss_nats = 3.7812                 # Lab 2.2 final val loss (V = 8,343)
ppl = math.exp(loss_nats)          # 43.9 effective choices

# Comparing different tokenizers: divide total NLL in bits by UTF-8 bytes
bpb = (loss_nats / math.log(2)) / bytes_per_token
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `50,257` (loss `10.825`) | perplexity of a uniform guess over `V = 50,257` (what a fresh model starts near) | Ch 2.3, Lab 2.3 |
| `20.1` / `7.4` / `1.41` | perplexity at average losses `3.0`, `2.0`, and `0.347` | Ch 2.3 |
| `43.9` (loss `3.7812`) | Lab 2.2 tiny MLP final validation perplexity on TinyStories (`V = 8,343`) | Ch 2.2, Lab 2.2 |
| `23.673` vs `16.237` | same `Qwen2.5-0.5B` on WikiText-2 at window `256` vs `1,024` | Lab 6.3, `data/lab-6-3-quant/ppl-comparability.csv` |
| `31.174` (`1.1191` bpb) vs `16.237` (`0.9462` bpb) | `GPT-2 124M` vs `Qwen2.5-0.5B` on WikiText-2 (`1,024` window, different tokenizers; the two runs score spans of text `4.3 %` apart in bytes, so the bpb gap is close to, not exactly, like-for-like) | Lab 6.3, `data/lab-6-3-quant/ppl-comparability.csv` |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Smaller-vocabulary model shows lower perplexity (`1.6` vs `2.0` nats/tok) yet worse compression (`0.53` vs `0.50` nats/B) | Shorter subword tokens are easier to predict individually | Compare different tokenizers with bits per byte (`total NLL bits / UTF-8 bytes`), not perplexity |
| Same model appears `46 %` worse (`23.673` vs `16.237`) across two eval scripts | Context window changed from `1,024` down to `256` tokens | Hold evaluation text, context window, stride, and tokenizer strictly identical |
| Perplexity is computed with `2^loss` on natural-log `F.cross_entropy` | Mixed base-2 bits with base-`e` nats | Use `math.exp(loss)` for `F.cross_entropy` (natural log); use `2**loss` only for base-2 bits |

## Related

- [Loss and cross-entropy](loss-and-cross-entropy.html)
- [Tokens and BPE](tokens-and-bpe.html)
- [Quantization](quantization.html)
- [Ch 2.3 · Softmax, Cross-Entropy and Sampling](../vol-2/ch-2-3.html)
- [Lab 2.3](../vol-2/lab-2-3.html)
