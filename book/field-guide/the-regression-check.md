# The regression check

## What and why

A regression check compares a candidate build with a baseline, item by item, against a margin chosen before the run, and returns pass, inconclusive or regression. Fix the margin `m` first: the loss you accept, such as `2` points of accuracy or `0.01` bits per byte. Chosen after the data, any result can be called acceptable. Compute the paired interval of `candidate − baseline` over the same items. The whole interval beyond the margin, so that a loss larger than `m` is indicated at 95 % confidence, is a *regression*. A loss larger than `m` ruled out at that confidence is a *pass*, even if a smaller loss is real. Anything else is *inconclusive*, which means "measure more", not "fine".

## Diagram

{{diagram ../../vol-7/diagrams/ch-7-3-06.jsx | The regression check: baseline and candidate, paired interval, margin chosen in advance, three verdicts}}

## Minimal example

Shortened from `regression_verdict` in `notebooks/src/lab-7-3-evals.py`:

```python
lo, hi = ci95(delta_stats)          # bootstrap of (candidate - baseline)
if hi < -margin:     verdict = "REGRESSION"      # whole interval beyond the margin
elif lo >= -margin:  verdict = "PASS"            # a loss beyond the margin is ruled out
else:                verdict = "INCONCLUSIVE"    # measure more
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `+0.0212` [+0.0207, +0.0217] | bits per byte the 4-bit model costs, paired by story; margin `0.01`, so REGRESSION | Ch 7.3, `data/lab-7-3-evals/compare-fp16-nf4.csv` |
| `66` / `4` / `0` / `0` | both right / both wrong / only 16-bit right / only 4-bit right, of `70` items | Ch 7.3, `data/lab-7-3-evals/compare-fp16-nf4.csv` |
| `5.1 %` | upper end of the exact 95 % interval for the share of items lost when `0` of `70` differ; above the `2 %` margin, so INCONCLUSIVE | Ch 7.3, `data/lab-7-3-evals/compare-fp16-nf4.csv` |
| `183` | items needed to rule out a 2-point loss when none flips (`ln 0.025 / ln 0.98`) | Ch 7.3 |
| `5.480` to `5.837` | perplexity per token, 16-bit to 4-bit: `+6.5 %` | Ch 7.3, `data/lab-7-3-evals/perplexity.csv` |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| The 4-bit build "gains `15` points": `77.5 %` (16-bit, chat template) against `92.5 %` (4-bit, plain) | The two builds were scored in different prompt formats | Fix the format and harness version; in plain format the gap is `0.0` |
| Paired interval `[0.0, 0.0]` looks like "no change" | No item disagrees, so every resample gives the same number and the interval proves nothing | Use the exact interval for the items lost and gained (upper end `5.1 %` against `2 %`) and add items |
| Questions show "no change" but bits per byte rose `+0.0212` | A set the 1.5 B model gets `94 %` right is too easy to react to a small loss | Run both tests: perplexity for a small broad loss, questions for a failing skill |

## Related

- [Multiple-choice evals and the bootstrap](multiple-choice-evals-and-the-bootstrap.html)
- [Bits per byte and held-out perplexity](bits-per-byte-and-held-out-perplexity.html)
- [Quantization](quantization.html)
- [Ch 7.3 · Observability and Model Evals](../vol-7/ch-7-3.html)
- [Lab 7.3](../vol-7/lab-7-3.html)
