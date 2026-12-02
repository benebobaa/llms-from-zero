# Lab 3.4 · Look Inside the Tiny GPT

**Goal:** load the trained model of Lab 3.3 and examine it with four instruments (attention patterns, a repeated-token copying test with head ablation, linear probes with a control, and the logit lens), then break each instrument once.

**Time:** about 3 hours. **Runs on:** any laptop, CPU only; no GPU is needed because every step is a forward pass of a 3.3 million-weight model. The whole notebook ran in 280 s on an M1 CPU (4 threads). Run it locally with `uv run --with torch --with tiktoken --with numpy --with matplotlib jupyter lab`. The notebook downloads the same 120 MB slice of TinyStories as Lab 3.3 once, and uses only the 2 % of its stories that Lab 3.3 held out for validation.

**You need the Lab 3.3 reference checkpoint**, `data/lab-3-3-tinygpt/tinygpt-reference.pt` (13 MB, in the book's repository; the vocabulary table is stored inside it). Without it, run Lab 3.3 with `TINYGPT_SETTING=quick` (about 13 minutes on an M1 CPU), then set `TINYGPT_CKPT` to the `tinygpt-quick.pt` it writes. That model is weaker (validation loss `3.2329`), so every number below will differ and the effects will be weaker; the instruments work the same way.

**Versions tested:** Python 3.12.10, PyTorch 2.15.0, tiktoken 0.14.0, numpy 2.3.2, matplotlib 3.11.2, Apple M1 laptop (macOS arm64), cpu, float32, executed headless with `jupyter nbconvert` on 2026-11-30, against the reference checkpoint (step 8,000, trained on the RTX 3060 in bfloat16). Not run here: Colab, Kaggle, a GPU, the quick checkpoint.

{{diagram lab-3-4-01.jsx | What you will build}}

{{notebook notebooks/lab-3-4-inside.ipynb | Lab 3.4 · What did the model learn?}}

## Steps

The notebook walks through each step with code you run and change. In outline:

1. **Predict first.** Before running anything, write down what attention behaviours you expect, the loss on the first and second copy of repeated random tokens, how many heads matter when removed, the accuracy of a probe at the embedding layer, a probe on random labels, and what the logit lens prints at the embedding.
2. **Load.** The checkpoint, the validation stories (the split is rebuilt and checked against the 573,450 validation tokens Lab 3.3 reported), and `run()`: the model's forward pass written out block by block so it returns the attention weights, the hidden state after every block and the output of every head, and can remove chosen heads. Check that it reproduces the model.
3. **Attention patterns.** The 16 heads on an 80-token story; four scores per head over 256 windows (previous token, first position, name, entropy); the matrices saved to JSON.
4. **The induction test.** 200 sequences of 64 random tokens written twice; loss per position; four variants (frequency-weighted tokens, the 200 most frequent tokens, natural text, four copies of 32 tokens), each with a control whose second half is *not* a copy; the induction score of every head; zero- and mean-ablation of each head, of each layer and of the two top candidates.
5. **Probes.** Two properties labelled automatically (inside a quote; next token is a name), a linear probe on the embedding and after each of the four blocks, 5 story-level splits, a shuffled-label control and a token-only baseline.
6. **The logit lens.** The top-1 token after every block for four sentences, and the loss of the lens over 65,536 positions.
7. **Checkpoint, Explore, Failure playground** (below), then a last cell that prints the versions that ran.

Everything is seeded. The notebook saves its measurements to `data/lab-3-4-inside/`.

## Checkpoint

The notebook prints these lines (the last digit may differ with the PyTorch version; the pattern should not):

```text
validation tokens 573,450 (Lab 3.3 reported 573,450)
run() vs model(): max abs difference of the logits 4.3e-05
validation loss on the 256 evaluation windows (float32, cpu): 2.0392   (Lab 3.3: 2.0653 on all 2,240 windows, bfloat16)
68 name tokens, e.g. [' Lily', ' Tim', ' Max', ' Lucy', ' Tom', ' Jane', ' Spot', ' Sarah', ' Jack', ' Benny', ' Sue', ' Bob']
L1H2    0.397   0.004    0.43    0.293          (previous-token score, first-position score, name score, entropy ratio)
loss on the first copy  (positions 0..62):   12.598
loss on the second copy (positions 64..126): 12.156
natural (control: 2nd half NOT a copy)       2.243        2.129   0.113  (+- 0.037)
        inside a quote  after block 3     0.968   0.006   0.974 |         0.499   0.543 |      0.726
 after block 4       2.039              0.527                1.000                0.000                    37.6
```

You are done with the build part when:

- `run()` reproduces the model (a difference far below `1e-3`) and the validation loss on the 256 windows is about `2.04`;
- the first-copy loss is above `log V = 9.854`, and you can say, with the control rows next to it, how much of the second-copy drop is copying;
- the "inside a quote" probe rises from about `0.75` at the embedding to about `0.97` after block 4, the shuffled-label control stays near `0.5` at every layer, and the token-only baseline sits near `0.73` (the notebook fits it on the probe's own small training set; fitted on all training stories it is `0.75`, and for the name property `0.82` against the notebook's `0.79`);
- the logit lens after block 4 has the model's own loss (`2.039`) and top-1 agreement `1.000` with the final prediction.

## Explore

The notebook's Explore table has seven knobs: the repeat length (`HALF = 16, 32, 128`), removing several heads together, mean-ablating the flat head `L0H2` per position instead of with one average, the probe's weight decay, the number of probe examples, a new property to probe (the next token is a full stop; a pronoun) and your own sentences for the logit lens. For each, change one thing and write one sentence: *what changed, and why*. Two questions connect to later volumes: how much of the loss rise when a whole layer's attention is removed is explained by its single heads (Vol 5: what depth buys), and whether the logit lens would work as well if the output matrix were not tied to the embedding (Ch 3.3, weight tying; you would have to train that model).

## Failure playground

| | Break | Symptom you will see | What you are learning |
| --- | --- | --- | --- |
| 9a | a linear probe, then a small network, trained on **random labels** at block 4, with 100 to 9,474 examples | with 100 examples train accuracy is `1.000` on random labels (test `0.514`); the network reaches `0.993` train and `0.503` test on random labels, while on real labels the same two probes reach `0.890` and `0.966` test | train accuracy of a probe means nothing alone; the shuffled-label control and the real-minus-control gap are the evidence; a more powerful probe makes the problem worse |
| 9b | reading the role of one head from one story: the head with the largest name score (`L1H0`) | on the fixed story `0.90` of its weight from the first full stop goes to ` Lily`; over 256 windows its name score runs from `0.15` to `3.78` (median `1.49`) and is below 1 in 70 of them; on a second story its top keys are mostly the first word and ` They` | one example suggests a story; the distribution over many examples decides it |
| 9c | trusting attention patterns: the sharpest head (`L1H2`), the largest name score (`L1H0`) and the flattest head (`L0H2`), each removed | the loss rises by `+0.147`, `+0.066` and `+0.940` (mean-ablation `+0.146`, `+0.068`, `+1.014`); rank correlations of the four pattern scores of Ch 3.4 with damage are between `−0.22` and `+0.32` (the story-start score gives `−0.24`); without `L0H2` they are `+0.51`, `−0.16`, `−0.41`, `+0.60` | where a head looks does not tell you how much the model needs it; one outlier can decide a 16-point rank correlation; zero and mean ablation can disagree, here because the single mean ignores position (a per-position mean of `L0H2` gives `+0.065`, a rerun that is not in the notebook); an ablation shows dependence, not meaning |

Diagnose each one in writing before you read the numbers in the table: the symptom, the cause, the evidence that convinced you, what you would measure next. Review 3.4 has hints.

A note on a finding you may not expect: the induction test does **not** show the sharp drop on the second copy that the literature describes for other models. The notebook reports this with controls. If your run (for example with another checkpoint) shows a big drop, that is a result worth explaining, not a bug to fix.

## Checkable lab outputs

Compare these with your notebook before you move on:

- validation loss on the 256 evaluation windows `2.0392`; `run()` differs from the model by about `4e-5` in the logits
- 68 name tokens (40 that follow ` named` at least three times, plus 28 spellings without the leading space); 128 stories of 256 tokens for the story-start score
- previous-token score `0.397` for `L1H2`; five heads above `0.2`; largest name score `1.48` (`L1H0`); flattest head `L0H2` (entropy ratio `0.971`)
- repeated uniform random tokens: first copy `12.598`, second copy `12.156`; control (second half fresh) `12.570` and `12.270`
- repeated natural text: first `2.362`, second `2.062`; control `2.243`, `2.129`
- single-head ablation: the largest rise is `L0H2` at `+0.940`, the next `L1H3` at `+0.202` (`0.2015` before rounding), the smallest `L0H3` at `+0.019`; with `L0H2` replaced by its mean per position (a rerun, not in the notebook) the rise is `+0.065`
- probe, inside a quote: `0.753`, `0.844`, `0.938`, `0.968`, `0.969` from the embedding to block 4; shuffled labels `0.497` to `0.500`; token-only `0.726`
- probe, next token is a name: `0.801`, `0.807`, `0.846`, `0.871`, `0.874`; token-only `0.792`
- logit lens loss by layer: `33.184`, `6.793`, `6.390`, `4.489`, `2.039`; top-1 equals the input token at the embedding in `90.2 %` of positions
