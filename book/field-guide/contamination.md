# Contamination

## What and why

A benchmark is contaminated when its questions or answers appear in the training data, so the score measures memory, not ability. The standard check is mechanical. Take every run of `n` consecutive words of a test item (its **n-grams**). Look each one up in a set of hashes of all the n-grams of the training text. Any hit means that stretch was in the training data. Small `n` flags common phrases; large `n` misses paraphrases. So the check can prove a leak and can never prove its absence. For a closed model you can check only against public corpora, and you must say which.

## Diagram

{{diagram ../../vol-7/diagrams/ch-7-3-07.jsx | An n-gram overlap check: every run of n words of the test item is looked up in a hash set of the training text}}

## Minimal example

From `notebooks/src/lab-7-3-evals.py`, indexing `20,000` training stories:

```python
def ngram_hashes(ws, n):
    return {hashlib.blake2b(" ".join(ws[i:i + n]).encode(), digest_size=8).digest()
            for i in range(len(ws) - n + 1)}

index = {n: set() for n in (5, 8, 13)}          # filled from the training stories
flagged = any(h in index[n] for h in ngram_hashes(words(item), n))
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `28`, `5`, `0` of `30` | story items flagged at `n = 5`, `8`, `13` words | Ch 7.3, `data/lab-7-3-evals/contamination.csv` |
| `30` of `30` at every `n` | passages copied from the corpus (a planted leak) that were found | Ch 7.3, `data/lab-7-3-evals/contamination.csv` |
| `30`, `30`, `0` of `30` | reworded copies (every 10th word replaced) found at `n = 5`, `8`, `13` | Ch 7.3, `data/lab-7-3-evals/contamination.csv` |
| `2,720,647` / `3,205,886` / `3,214,546` | distinct 5-, 8- and 13-grams in `20,000` stories | Ch 7.3 |
| `63.0 %` vs `46.7 %` | accuracy of a memorising GPT on questions built from seen vs unseen stories | Ch 7.3, `data/lab-7-3-evals/failure-train-eval.csv` |
| `100.0 %` vs `17.1 %` | eight-word n-grams of those questions found in the corpus | Ch 7.3 |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| A paraphrased leak is missed: found at `n = 5` and `8`, not at `13` (`0` of `30`) | A longer n-gram needs an exact run of words | Treat "no hits" as "no proof of a leak"; check at several `n` |
| `28` of `30` fresh story items are flagged at `n = 5` | Five words match common phrases ("went to the park") | Read larger `n`: `5` of `30` at 8 words, `0` at 13 |
| Scores look inflated: `0.8566` against `1.1336` bits per byte, `63.0 %` against `46.7 %` | The model trained `17.1` passes over the stories it was tested on | Remove flagged items, or report the score with and without them |

## Related

- [Bits per byte and held-out perplexity](bits-per-byte-and-held-out-perplexity.html)
- [Multiple-choice evals and the bootstrap](multiple-choice-evals-and-the-bootstrap.html)
- [The regression check](the-regression-check.html)
- [Ch 7.3 · Observability and Model Evals](../vol-7/ch-7-3.html)
- [Lab 7.3](../vol-7/lab-7-3.html)
