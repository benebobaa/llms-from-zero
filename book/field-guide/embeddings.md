# Embeddings

## What and why

An embedding table is a learned `[V, d]` matrix that maps each integer token ID to a `d`-dimensional vector, because a network cannot do arithmetic on arbitrary IDs. Looking up row `i` is mathematically identical to multiplying a one-hot vector by the table, costing only `d` memory reads instead of `V × d` multiply-adds. Under gradient descent, a step updates only the rows of tokens that appeared in the batch, and next-token prediction pulls words used in similar contexts toward each other (the distributional hypothesis). Each token has only one static row in the table; attention later mixes in surrounding context.

## Diagram

{{diagram ../../vol-2/diagrams/ch-2-2-02.jsx | Multiplying a one-hot vector by the [V, d] embedding table equals a row lookup}}

## Minimal example

From Ch 2.2 (Lab 2.2): `nn.Embedding(V, d)` replaces `[B, k]` integer token IDs with `[B, k, d]` vectors; compare similarity with cosine similarity (`a · b / (|a| |b|)`):

```python
emb = nn.Embedding(V, d)       # [8343, 32] = 266,976 learnable weights
vecs = emb(token_ids)          # [512, 3] -> [512, 3, 32]

def cosine(a, b):
    return (a @ b) / (a.norm() * b.norm())
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `V × d` (`38,597,376` in GPT-2 small) | table weights (`50,257 × 768`, `31 %` of 124M, tied with output head) | Ch 2.2 |
| `539` of `8,343` rows (`6.5 %`) | rows modified by one SGD step on a `512 × 3` batch (`539` distinct tokens) | Ch 2.2, Lab 2.2 |
| `4.9386 → 3.7812 → 3.7311` | Lab 2.2 validation loss at `d = 1`, `d = 32`, and `d = 64`, on the first 10,000 validation windows (unigram `5.9310` on all validation tokens) | Ch 2.2, `data/lab-2-2-embeddings/d-sweep.csv` |
| `16.8 %` (`9.0 % + 7.8 %`) | variance kept by 2-D PCA of the top `200` learned `d = 32` rows | Ch 2.2, Lab 2.2 |
| `4 of 8` | analogy pairs solved at rank 1 on Lab 2.2's `d = 32` table | Ch 2.2, Lab 2.2 |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| No error, yet validation stalls at `4.6270` (vs `3.7812`) and neighbours stay random | Embedding table was frozen or omitted from the optimizer | Verify `emb.weight.requires_grad` is `True` and included in `optimizer.param_groups` |
| Validation loss caps at `4.9386` and `girl`'s cosine neighbours are punctuation | Embedding dimension `d = 1` puts every token on one line. The punctuation list is a cosine tie: with one number, cosine is only the sign, and 1,473 tokens tie with `girl` at `+1.0` | Increase `d` (e.g. `32` in Lab 2.2; `768` in GPT-2 small). Do not read a neighbour list from a tied score |
| Top-5 neighbours of `5/12` words contain closing quotes (`,"`, `?"`, `!"`, `."`) | Ranked by raw dot product, which mixes frequency-correlated vector length (`r = +0.365` over tokens seen at least 20 times) | Normalise vectors and rank by cosine similarity; filter very rare tokens |

## Related

- [Tokens and BPE](tokens-and-bpe.html)
- [Position: learned embeddings and RoPE](position-learned-embeddings-and-rope.html)
- [Attention: query, key, value](attention-query-key-value.html)
- [Ch 2.2 · Embeddings](../vol-2/ch-2-2.html)
- [Lab 2.2](../vol-2/lab-2-2.html)
