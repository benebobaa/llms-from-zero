# Lab 2.2 · Embeddings: Train, Map and Break a Table of Word Vectors

**Goal:** show that an embedding lookup is a matrix product, train a tiny next-token model on TinyStories and watch similar words move together, project the vectors to 2-D with PCA, measure how large `d` must be, and break the pipeline three ways.

**Time:** about 3 hours (the notebook itself runs for about 10 minutes). **Runs on:** any laptop, CPU only; also Kaggle or Colab. On a laptop, run it with `uv run --with torch --with tiktoken --with matplotlib jupyter lab`. The notebook downloads a 4 MB slice of TinyStories (validation split, licence CDLA-Sharing-1.0) from Hugging Face by itself, so it needs internet once.

**Versions tested:** Python 3.12.10, PyTorch 2.15.0, tiktoken 0.14.0, matplotlib 3.11.2 on Apple M1 (`cpu`), executed headless on 2026-11-30 in 9 min 34 s.

{{diagram lab-2-2-01.jsx | What you will build}}

{{notebook notebooks/lab-2-2-embeddings.ipynb | Lab 2.2 · Embeddings}}

## Steps

The notebook walks through each step with code you run and change. In outline:

1. **Predict first.** Before running anything, write down the distance between any two one-hot vectors, the size of an embedding table, how many rows one gradient step should change, and whether a frozen random table stalls at `log V`.
2. **A lookup is a matrix product.** Build a `[4, 3]` table and multiply a one-hot vector by it; compare with `E[i]` and `nn.Embedding`.
3. **Similarity.** Dot product and cosine similarity on small vectors.
4. **Data.** Download the slice, split stories 90 / 10 into train and validation, tokenise with `tiktoken` `gpt2`, renumber the tokens that occur to `0 … V-1`. Compute the unigram loss, the reference line a model without context can reach.
5. **Model.** `nn.Embedding(V, d)` → flatten `k` rows → `Linear` + `tanh` → `Linear` to `V` logits. Take one SGD step and count which rows of the table changed.
6. **Train and look.** 2,000 steps with Adam; nearest neighbours by cosine for twelve words, before and after.
7. **Measure.** Loss curve with reference lines; PCA of the 200 most frequent tokens with `torch.linalg.svd`; eight analogy tests; a sweep over `d`, a check of the train-validation gap on the same footing (`gap-check.csv`), and a sweep over the context length `k`.
8. **Checkpoint, Explore, Failure playground** (below), then a last cell that prints the versions that ran.

Everything is seeded. The notebook saves its measurements to `data/lab-2-2-embeddings/`.

## Checkpoint

The notebook prints these lines (the last digit may differ across PyTorch versions and hardware).

One-hot and lookup:

```text
one-hot distances between all pairs (Euclidean):
   [0.0, 1.4142, 1.4142, 1.4142]
one-hot cosine similarity of cat and dog: 0.0
row lookup  : [0.5684, -1.0845, -1.3986]
one-hot @ E : [0.5684, -1.0845, -1.3986]
max abs difference: 0.0
```

The data and the reference losses:

```text
train tokens 865,078   val tokens 85,043   vocabulary used V = 8,343 (of 50,257)
tokens that occur only in validation: 148 (249 occurrences); V - those = 8,195 seen in training
log V = 9.0292
unigram (no context) validation loss: 5.9310
```

One gradient step touches only the rows that were read:

```text
step-zero loss 9.0241   (log V = 9.0292)
distinct input tokens in the batch: 539
rows of the table that changed:     539 of 8343
Adam step 1 changed 539 rows (batch 1 holds 539 distinct tokens)
Adam step 2 changed 837 rows; batch 2 holds 537 distinct tokens, so 300 rows moved although they are not in batch 2
```

Training (`d = 32`, `k = 3`, `H = 128`, Adam `lr = 3e-3`, batch 512, 2,000 steps):

```text
[learned_d32] step     0  train     nan  val 9.0234
[learned_d32] step  1000  train  3.6812  val 3.9373
[learned_d32] step  2000  train  3.4193  val 3.7812
model step 2000 val   : 3.7812   (perplexity 43.9)
```

Neighbours after training (cosine, tokens seen at least 20 times):

```text
     dog -> ['cat', 'puppy', 'Max', 'turtle', 'by']
     mom -> ['mum', 'mother', 'dad', 'Jane', 'judge']
     sad -> ['scared', 'thirsty', 'frustrated', 'disappointed', 'cry']
    play -> ['playing', 'played', 'organize', 'bake', 'filled']
    Lily -> ['Sue', 'Daisy', 'Mia', 'Sally', 'Sarah']
```

PCA and analogies:

```text
learned table: PC1 carries 9.0 % of the variation, PC2 7.8 %, together 16.8 %
top-1 correct: 4 of 8
top-1 correct when the rows are NOT scaled to length 1 first: 3 of 8
```

The sweep over `d` (validation loss):

```text
d=  1  val 4.9386      d=  8  val 4.0220      d= 32  val 3.7812
d=  2  val 4.5653      d= 16  val 3.8684      d= 64  val 3.7311
d=  4  val 4.2795
```

And over the context length `k`: `4.0897`, `3.8398`, `3.7812`, `3.7786` for `k = 1, 2, 3, 4`.

The gap between train and validation loss, on the same footing (section 10b, `gap-check.csv`; final weights, all 865,075 training windows and all 85,040 validation windows):

```text
           run  train(rolling)  train(final,all)  val(first 10k)  val(all)  gap reported  gap final/all
           d=1          4.8163            4.7976          4.9386    4.7542       +0.1222        -0.0434
           d=8          3.7528            3.7347          4.0220    3.7782       +0.2692        +0.0435
          d=32          3.4193            3.4030          3.7812    3.5261       +0.3618        +0.1231
          d=64          3.3206            3.3068          3.7311    3.4752       +0.4105        +0.1684
```

The validation loss of the sweep uses the first 10,000 validation windows (stories in file order, not shuffled), and the train loss is the mean of the last 100 batches. Both make the reported gap larger than the gap between the finished model's losses over all windows. The unigram loss is `5.9310` over all validation tokens and `6.0240` over the first 10,000 windows.

Other numbers that no CSV holds (`148` validation-only tokens, the Adam steps, the unscaled analogy count, the PCA shares, the correlations) are in `data/lab-2-2-embeddings/summary.json`; the full printed output is `data/lab-2-2-embeddings/reruns/printed-output.txt`.

You are done with the build part when:

- all off-diagonal one-hot distances are `1.4142`, and the lookup and the matrix product agree exactly;
- one gradient step changes exactly as many rows as there are distinct tokens in the batch;
- the validation loss falls from about `log V` (`9.03`) to below the unigram line (`5.93`) and ends near `3.8`;
- the neighbours of `dog`, `mom` and `Lily` are animals, parents and girls' names, even if some neighbours are odd.

## Explore

The notebook's Explore table has five knobs: `d` beyond the sweep (`8`, `128`), the context length `k`, the learning rate, the hidden width `H`, and the training length. For each, write one sentence: *what changed, and why*. Two answers connect to later chapters: why a bigger table keeps helping the training loss but not the validation loss (Vol 5, overfitting and data) and why a context of a fixed number of slots is the thing attention replaces (Vol 3).

## Failure playground

| | Break | Symptom you will see | What you are learning |
| --- | --- | --- | --- |
| 14a | the embedding table left out of the optimiser (frozen at its random start) | no error; the loss falls but ends at validation `4.6270` against `3.7812` for the learned table; the neighbours of `girl` are unrelated words | embeddings are weights; what the layers above can and cannot learn from fixed random rows; how to check which parameters the optimiser holds |
| 14b | `d = 1` | no error; validation loss `4.9386` against `3.7812`; ranked by cosine, the neighbours of `girl` are punctuation. That list is a tie: 1,473 tokens share the sign of `girl`, so all score `+1.0` and `topk` picks five by row position. Ranked by distance on the number line they are `goes`, `friendship`, `fields`, `bottom`, `musician` | what one number per token can express, how the loss falls as `d` grows (`d-sweep.csv`), and why a similarity measure can fail silently when `d` is tiny |
| 14c | neighbours ranked by raw dot product instead of cosine | different words get alike lists of the same punctuation tokens | the dot product mixes angle with length, and length is related to how frequent a token is |

Diagnose each one in writing before you fix it: the symptom, the cause, the evidence that convinced you, the fix. Review 2.2 has hints.

A note on one trap in the data: `" Tim"` (with a space) and `"Tim"` (without) are different tokens (Ch 2.1), so the neighbours of `Tim` can contain `Tim`.
