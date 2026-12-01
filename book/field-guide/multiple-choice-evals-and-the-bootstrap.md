# Multiple-choice evals and the bootstrap

## What and why

A multiple-choice score needs no generation, and an accuracy on 70 questions is one draw that needs an error bar. The harness runs the model on `prompt + option` for each option and adds the log-probabilities of the option's tokens; the highest score is the answer. The rule matters: sum, mean per token or sum per byte can give opposite answers. The **bootstrap** redraws the 70 results with replacement 10,000 times, computes each accuracy, and reads the 2.5th and 97.5th percentiles: the 95 % interval. It needs no formula.

## Diagram

{{diagram ../../vol-7/diagrams/ch-7-3-04.jsx | The bootstrap: resample the 70 results with replacement, take the accuracy of each resample, read the 2.5th and 97.5th percentiles}}

## Minimal example

From `bootstrap_stats` and `ci95` in `notebooks/src/lab-7-3-evals.py`:

```python
rng = np.random.default_rng(0)
idx = rng.integers(0, 70, size=(10_000, 70))     # 10,000 resamples with replacement
stats = correct[idx].mean(1)                     # accuracy of each resample
lo, hi = np.percentile(stats, 2.5), np.percentile(stats, 97.5)
# 66 right of 70 -> [88.6 %, 98.6 %]
# option A: 2 tokens at -1.5 -> sum -3.0, mean -1.5;  option B: 6 tokens at -0.8 -> sum -4.8, mean -0.8
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `53`, `65`, `66` of `70` | correct under sum, mean per token, sum per byte: `75.7 %`, `92.9 %`, `94.3 %` | Ch 7.3, `data/lab-7-3-evals/mc-accuracy.csv` |
| `94.3 %` [88.6 %, 98.6 %] | the 1.5 B model's bootstrap interval; the textbook formula gives `5.4` points around it | Ch 7.3, Lab 7.3 |
| `60.0 %` [43.3 %, 76.7 %] | Vol 3 GPT on the `30` story openings; chance is `25 %` | Ch 7.3, `data/lab-7-3-evals/mc-accuracy.csv` |
| `59` vs `66` of `70` | the 0.5 B and the 1.5 B model; `9` items differ, `8` in the large model's favour | Ch 7.3 |
| `13, 18, 18, 21` | how often the answer sits at position 0, 1, 2, 3: no position signal | Ch 7.3, Lab 7.3 |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| The same model scores `75.7 %` or `94.3 %` on the same questions | A sum penalises a longer option for being long, not wrong | Use the per-byte rule and state which rule you used |
| The 0.5 B and 1.5 B intervals overlap, so "no difference" | A small sample cannot separate them; on `20` questions the intervals overlap in `94.3 %` of draws | Compare item by item (paired), and use more items |
| "The 4-bit model is `15` points better" | The 16-bit model ran with the chat template, the 4-bit model with the plain prompt | Hold the prompt format fixed for every variant |

## Related

- [The regression check](the-regression-check.html)
- [Bits per byte and held-out perplexity](bits-per-byte-and-held-out-perplexity.html)
- [Contamination](contamination.html)
- [Ch 7.3 · Observability and Model Evals](../vol-7/ch-7-3.html)
- [Lab 7.3](../vol-7/lab-7-3.html)
