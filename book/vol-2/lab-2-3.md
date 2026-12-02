# Lab 2.3 · Softmax, Cross-Entropy and Sampling

**Goal:** predict the step-zero loss of a 50,257-token model, build numerically stable softmax, log-softmax and cross-entropy by hand against PyTorch's `F.cross_entropy`, implement temperature, `top-k`, `top-p` and seeded CDF sampling, measure 4-gram repetition in 200-token outputs of GPT-2 small, and break the pipeline three ways.

**Time:** about 2 hours (the notebook itself runs in about 3–6 minutes on CPU, or under 30 seconds on a GPU). **Runs on:** any laptop, CPU only; also Kaggle or Colab. On a laptop, run it with `uv run --with torch --with transformers --with tiktoken --with matplotlib jupyter lab`. The notebook downloads GPT-2 small (`gpt2`, 124M parameters, ~548 MB) from Hugging Face once and caches it.

**Versions tested:** Python 3.12.10, PyTorch 2.15.0, transformers 5.24.1, tiktoken 0.14.0, matplotlib 3.11.2 on Apple M1 (`cpu`), executed headless on 2026-11-30 in 5 min 54 s.

{{diagram lab-2-3-01.jsx | What you will build}}

{{notebook notebooks/lab-2-3-softmax.ipynb | Lab 2.3 · Softmax, Cross-Entropy and Sampling}}

## Steps

The notebook walks through each step with code you run and change. In outline:

1. **Predict first.** Before running anything, write down the step-zero loss and perplexity for `V = 50,257`, what adding `+10` to every logit does, what naive `float16` softmax produces on `[12, 14, 11]`, the lowest loss a double softmax can ever reach, and whether greedy or sampling repeats more 4-grams.
2. **Build softmax, log-softmax and cross-entropy by hand.** Write `softmax_naive`, `softmax_stable` (max-subtracted), `log_softmax_stable` (log-sum-exp), and `cross_entropy_hand`. Reproduce the five-token worked example, verify shift invariance and the two-class sigmoid identity, check that autograd matches `p − onehot(y)` for `" day"`, compare against `F.softmax`, `F.log_softmax` and `F.cross_entropy` on a `[64, 50,257]` batch, and run the step-zero check.
3. **Build temperature, top-k, top-p and CDF sampling.** Reproduce the chapter's temperature and filter tables on the five-token example, check the `V = 50,257` high-temperature tail collapse (`90.0% → 1.32%`), and draw 10,000 seeded samples to compare empirical frequencies against exact probabilities.
4. **Measure GPT-2 small repetition.** Generate 200 new tokens from `gpt2` across five prompts under `greedy` (`T = 0`), `T = 1.0`, and `T = 0.7, top-p = 0.9` (3 seeds each for sampling), and measure the share of repeated token 4-grams (`1 − unique / 197`).
5. **Checkpoint, Explore, Failure playground** (below), then a last cell that prints the versions that ran.

Everything is seeded. The notebook saves its measurements to `data/lab-2-3-softmax/`.

{{diagram lab-2-3-02.jsx | Measured repeated 4-gram share across five prompts and three decoding rules on GPT-2 small}}

## Checkpoint

The notebook prints these lines (the last digit may differ slightly across PyTorch versions and hardware).

Five-token worked example, gradient check, PyTorch agreement and step-zero check:

```text
sum(e^z) = 77.256   sum(p) = 1.0000
ratio p(time)/p(day) = 4.48   e^1.5 = 4.48
shift invariance max |softmax(z+10) - softmax(z)| = 0.00e+00
softmax([2, 0]) = [0.8808, 0.1192]   sigmoid(2) = 0.8808

Gradient for true token = ' day' (index 1):
  " time"       autograd +0.7067   p - onehot +0.7067
  " day"        autograd -0.8423   p - onehot -0.8423
  " sunny"      autograd +0.0956   p - onehot +0.0956
  " little"     autograd +0.0352   p - onehot +0.0352
  " banana"     autograd +0.0048   p - onehot +0.0048
sum of gradients = +3.47e-17   max diff = 1.39e-17

Hand-written vs PyTorch on [64, 50257] float32 logits:
  softmax max abs diff      : 2.74e-06
  log_softmax max abs diff  : 1.14e-05
  cross_entropy hand        : 14.996462
  F.cross_entropy           : 14.996455
  cross_entropy abs diff    : 6.68e-06

Step-zero check (V = 50,257):
  exact log(50,257)         : 10.8249   perplexity 50257
  all-zero logits loss      : 10.8249   perplexity 50257.0
  small random (std=0.01)   : 10.8252   perplexity 50270.1
```

Temperature, filters, tail collapse and 10,000 draws (`seed = 42`):

```text
Tail collapse at V = 50,257: T=1.0 top token = 90.0%  ->  T=2.0 top token = 1.32%

Sampling 10,000 draws (seed 42):
  T=1.0               max |empirical - exact| = 0.0039
  T=2.0               max |empirical - exact| = 0.0019
  T=1.0, top-p=0.9    max |empirical - exact| = 0.0074
```

GPT-2 small 200-token repetition (`data/lab-2-3-softmax/repetition.csv`):

```text
Loaded gpt2 on cpu in 8.36s | total params = 124,439,808 | output matrix = 38,597,376 (31.0%)

Strategy           Runs  Mean rep-4      Min      Max  Mean max-count
greedy                5       76.8%    51.3%    89.3%            13.2
T=1.0                15        0.4%     0.0%     2.0%             1.5
T=0.7, top-p=0.9     15       19.9%     0.5%    57.4%             4.8
```

The 7c run at `T = 2.0` is not in `repetition.csv`. Its printed result (`0.0%` repeated 4-grams) and every other line of the notebook are saved in `data/lab-2-3-softmax/reruns/printed-output.txt`, from a second full execution on 2026-12-02 whose CSVs are identical to the committed ones.

You are done with the build part when:

- your hand-written `softmax_stable`, `log_softmax_stable` and `cross_entropy_hand` agree with PyTorch to within about `1e-5` on `[64, 50,257]` `float32` logits;
- the step-zero loss sits at `10.8249` (perplexity `50,257`);
- 10,000 CDF draws match the exact probabilities within `0.01`;
- your GPT-2 small run confirms that greedy decoding repeats most 4-grams while `T = 1.0` sampling drops repetition below `1%`.

## Explore

The notebook's Explore table has five knobs: temperature `T` (`0.2` to `2.0`), `top_p` (`0.5` to `1.0`), `top_k` (`5`, `40`, `200`), vocabulary size `V` (`27` to `200,000` in the tail-collapse calculation), and `seed` & `prompt` on GPT-2 small. For each, write one sentence: *what changed, and why*. Two answers carry forward into Vol 6: why fixing a seed does not guarantee identical text across hardware or serving batches, and why APIs recommend tuning temperature *or* `top_p` rather than both at once.

## Failure playground

| | Break | Symptom you will see | What you are learning |
| --- | --- | --- | --- |
| 7a | naive `float16` softmax on `[12, 14, 11]` and `log(softmax([0, −120]))` in `float32` | `[nan, nan, 0.0]` from `exp(z) = [inf, inf, 59872.0]`, and `[0.0, -inf]` from `log(0)` underflow | why max-subtraction prevents overflow, and why training uses fused log-sum-exp (`F.cross_entropy`) instead of `log(softmax)` |
| 7b | calling `F.softmax` before `F.cross_entropy` on `V = 50,257` | no error; `p(true)` after the first softmax reaches `1.0000`, yet the loss stalls at `9.8249` forever | how silent double softmax traps the loss above `−log(e / (e + V − 1)) ≈ log V − 1`, and why `F.cross_entropy` takes raw logits |
| 7c | `greedy (T = 0)` next to `T = 2.0` unfiltered on the same prompt | greedy loops at `82.2%` repeated 4-grams (the clause `"wearing a white robe and a white shirt"` occurs 16 times in the 200 tokens, 14 of them as the full sentence `"He was wearing a white robe and a white shirt."`); `T = 2.0` hits `0.0%` repetition yet emits incoherent word salad | the two opposite decoding failures on a 50,257-token vocabulary, and why tail cutting (`top-p`) fixes high-temperature junk before lowering `T` |

Diagnose each one in writing before you fix it: the symptom, the cause, the evidence that convinced you, the fix. Review 2.3 has hints.
