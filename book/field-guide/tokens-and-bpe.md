# Tokens and BPE

## What and why

A tokenizer converts raw text into integer token IDs from a fixed vocabulary before the model ever sees it, and decodes IDs back into text. Starting from all `256` UTF-8 byte values guarantees zero unknown tokens for any language or emoji; **byte-pair encoding (BPE)** then repeatedly merges the most frequent adjacent pair of tokens into a new token until the target vocabulary size is reached. More merges shorten sequences (cutting attention work and decode steps) at the price of a larger embedding and output matrix. Because BPE reflects its training corpus, underrepresented languages such as Indonesian get cut into far more tokens per word than English.

## Diagram

{{diagram ../../vol-2/diagrams/ch-2-1-03.jsx | Byte-pair encoding on the toy corpus: eight merges shrinking "newest" from six tokens to one}}

## Minimal example

From `notebooks/src/lab-2-1-tokens.py`: each BPE step picks the most frequent adjacent pair and replaces every occurrence with `new_id = 256 + rank`:

```python
def merge_ids(ids, pair, new_id):
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id); i += 2
        else:
            out.append(ids[i]); i += 1
    return out
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `50,257` / `128,256` / `200,019` | vocabulary sizes of GPT-2, Llama 3, and `o200k_base` (with special tokens) | Ch 2.1 |
| `2.87` / `3.70` / `4.07` bytes/token | compression on `1,000` held-out TinyStories (`797,839` B): `500` merges, `2,000` merges, GPT-2 | Ch 2.1, Lab 2.1 |
| `1.13` vs `2.59` tokens/word (`2.06×`) | English (`342` tok) vs Indonesian (`706` tok) same content under GPT-2 | Ch 2.1, `data/lab-2-1-tokens/tokens-per-word.csv` |
| `1.13` vs `1.57` tokens/word (`1.26×`) | English (`341` tok) vs Indonesian (`429` tok) under `o200k_base` | Ch 2.1, `data/lab-2-1-tokens/tokens-per-word.csv` |
| `38.6 million` (`31.0 %` of 124.4M) | GPT-2 small's tied embedding/output weights (`50,257 × 768`) | Ch 2.1, Ch 2.3 |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Indonesian job costs `~2×` planned budget (`2,586,080` vs `1.3 M` tokens for `1 M` words) | Sized cost and context from an English tokens-per-word rule of thumb | Measure token counts on your real language mix with the model's exact tokenizer |
| Streamed output shows `` characters while full decode is clean | A token boundary split a multi-byte UTF-8 character (`日` is `3` bytes) | Buffer undecoded bytes until they form complete UTF-8 sequences |
| Decoded text is gibberish (`ivementheest com anhe haomeO`) or raises `KeyError` | Encoded with one tokenizer and decoded with a different one | Ship and load the exact tokenizer frozen with the model's weights |

## Related

- [Embeddings](embeddings.html)
- [Perplexity](perplexity.html)
- [Softmax and temperature](softmax-and-temperature.html)
- [Ch 2.1 · Tokens](../vol-2/ch-2-1.html)
- [Lab 2.1](../vol-2/lab-2-1.html)
