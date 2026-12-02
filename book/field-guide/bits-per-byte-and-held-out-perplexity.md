# Bits per byte and held-out perplexity

## What and why

Bits per byte divides a model's total surprise on a text by the text's bytes, so models with different tokenizers share one scale. For each true next token the model gives a probability `p_i`. The **negative log-likelihood** (NLL) is `−Σ ln p_i`, the total surprise in nats. **Perplexity** is `exp(NLL / N)` for `N` tokens, and it counts tokens, so it belongs to a tokenizer. Divide the NLL by `ln 2 × bytes` instead, and the text, the one thing every model shares, sets the scale. Score only **held-out** text: stories the model never trained on.

## Diagram

{{diagram ../../vol-7/diagrams/ch-7-3-02.jsx | The eval harness: held-out data, scoring rule, numbers with intervals, verdicts}}

## Minimal example

The serving model on `2,188` held-out stories:

```python
nll = -sum(log_p)                        # total surprise, in nats
ppl = math.exp(nll / n_tokens)           # per token: 5.480
bpb = nll / (math.log(2) * n_bytes)      # per byte
# ln 5.480 x 378,585 ~ 644,000 nats
# 644,000 / (0.6931 x 1,622,879) = 0.5725 bits per byte
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `2,188` of `2,659` stories, `1,622,879` bytes | the held-out set: validation stories of at most `255` GPT-2 tokens | Ch 7.3, `data/lab-7-3-evals/perplexity.csv` |
| `0.7063` [0.7001, 0.7124] | Vol 3 GPT (3.3 M weights), bits per byte; perplexity `7.760` | Ch 7.3, `data/lab-7-3-evals/perplexity.csv` |
| `0.5725` [0.5685, 0.5764] | Qwen2.5-1.5B-Instruct, 16-bit; perplexity `5.480` | Ch 7.3, `data/lab-7-3-evals/perplexity.csv` |
| `0.5937` [0.5897, 0.5976] | the same model in 4-bit NF4; perplexity `5.837` | Ch 7.3, `data/lab-7-3-evals/perplexity.csv` |
| `31.2` and `16.2` vs `1.12` and `0.95` | GPT-2 and Qwen2.5-0.5B on WikiText-2, per token vs per byte (the scored spans are `290,306` and `278,241` bytes, 4 % apart) | Ch 7.3 (Lab 6.3 playground 7b) |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Per-token perplexity says one thing (`31.2` against `16.2`), per byte says another gap (`1.12` against `0.95`) | The two tokenizers cut the same text into different numbers of tokens | Report bits per byte |
| Your reproduced validation loss disagrees with the training run | The held-out split is not the one the model never saw | Repeat the exact cut (seed `0`) and match Lab 3.3's loss first: `2.0649` against `2.0653` |
| A model scores `0.8566` bits per byte on its training stories, `1.1336` on unseen ones | It trained `17.1` passes over `2,000` stories and memorised them | Score only held-out stories; for a closed model say that the data cannot be checked |

## Related

- [Perplexity](perplexity.html)
- [Loss and cross-entropy](loss-and-cross-entropy.html)
- [Contamination](contamination.html)
- [Ch 7.3 · Observability and Model Evals](../vol-7/ch-7-3.html)
- [Lab 7.3](../vol-7/lab-7-3.html)
