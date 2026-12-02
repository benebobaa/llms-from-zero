# Lab 7.3 · A Tiny Eval Harness and the Serving Metrics That Matter

**Goal:** build the smallest honest evaluation harness for a language model. Score held-out TinyStories text for the Vol 3 GPT and the serving model in bits per byte, write a 70-question multiple-choice set and score it by the log-likelihood of each option, put bootstrap intervals on every number, compare the serving model in 16 and 4 bits with a paired regression check, check your questions for contamination by n-gram overlap, and read the alert thresholds off Lab 6.2's load test. Then break the harness three ways.

**Time:** about 3 hours. **Runs on:** an NVIDIA GPU with at least 12 GB for everything the book measured (the Qwen cells need about 4 GB at the 16-bit size; the 4-bit load needs bitsandbytes). Without a GPU the notebook uses the 0.5 B sibling of the model in float32, skips the 4-bit rows and the comparison, and shrinks the training of the overfitting GPT to a few steps; every number is then different, the method is the same (the fast CPU mode, `LAB_FAST=1`, runs in a few minutes). The first run downloads about 3 GB of weights, about 1 GB for the 0.5 B model and 120 MB of TinyStories; no login needed. Run it from the repository root or from `notebooks/`: it reads the Vol 3 checkpoint `data/lab-3-3-tinygpt/tinygpt-reference.pt` and Lab 6.2's CSV files in `data/lab-6-2-batching/`.

**Versions tested:** the book's numbers come from the `ai` machine: NVIDIA GeForce RTX 3060 12 GB (compute capability 8.6, driver 580.178.04), Python 3.12.3, PyTorch 2.15.0+cu132 (CUDA runtime 13.2), transformers 5.24.1, bitsandbytes 0.50.2, tiktoken 0.14.0, numpy 2.5.5, Linux. Models `Qwen/Qwen2.5-1.5B-Instruct` at revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` (float16 and NF4) and `Qwen/Qwen2.5-0.5B-Instruct` at `7ae557604adf67be50417f59c2c2f167def9a775` (float16); the Vol 3 GPT checkpoint of Lab 3.3's reference run (step 8,000); the first 120 MB of `TinyStories-train.txt`, split as in Lab 3.3; bootstrap with 10,000 resamples and numpy seed 0; executed headless on 2026-11-30. The CPU path (0.5 B model, float32, 60 stories, 1,000 resamples) was also executed on the same machine. Not run here: a T4, other quantization formats, any model other than the four listed.

{{diagram lab-7-3-01.jsx | What you will build}}

{{notebook notebooks/lab-7-3-evals.ipynb | Lab 7.3 · A tiny eval harness and the serving metrics that matter}}

## Steps

The notebook walks through each step with code you run and change. In outline:

1. **Predict first.** Before running anything, write down the bits per byte of the Vol 3 GPT, which of the GPT and the 1.5 B model should win and by how much, the width of the interval around 56 right answers out of 70, how many questions the 4-bit model should lose, which of two options a sum and a mean choose, and how many 8-word sequences of your own story questions you expect to find in 20,000 TinyStories stories.
2. **Held-out text and the Vol 3 GPT.** Repeat Lab 3.3's random 98 % / 2 % split of the stories (numpy seed 0), load the checkpoint, and reproduce Lab 3.3's validation loss over all 2,240 windows before trusting anything else.
3. **Perplexity by hand and bits per byte.** Write `score_stories` (one forward pass per batch of `[start token] + story`, the loss of every story token) and a bootstrap over stories. Score the 2,188 held-out stories of at most 255 GPT-2 tokens with the Vol 3 GPT, Qwen2.5-0.5B-Instruct and the serving model in 16 and 4 bits (`perplexity.csv`).
4. **A multiple-choice set and its scoring rule.** Read the 70 questions (`items.csv`: 40 facts, 30 story openings, answers shuffled with a fixed seed). Write `option_scores` (the log-probability of each option's tokens, given the prompt) and three rules: sum, mean per token, sum per byte. Score every model, with three prompt formats for the facts; put a bootstrap interval on every accuracy (`mc-accuracy.csv`, `mc-per-item.csv`).
5. **A fair comparison and a regression check.** Pair the items of the 16-bit and 4-bit models, run the paired bootstrap, the exact intervals for the items lost and gained and the same check on bits per byte paired by story, with margins chosen before the run (`compare-fp16-nf4.csv`).
6. **Contamination.** Index the n-grams (5, 8 and 13 words) of 20,000 training stories and check your questions, 30 passages copied from the corpus and the same passages with every 10th word replaced (`contamination.csv`).
7. **Observability.** Read Lab 6.2's `requests-raw.csv` and `server-startup.csv`; compute TTFT percentiles, the share of requests over 1 s, the cache use and which thresholds fire at which number of users (`serving-alerts.csv`; remember that Lab 6.2's load test was a closed loop of at most 64 users, so its queue never formed); print the alert rules with the metric names of vLLM 0.34.0.
8. **Check your Predict answers** against the printed numbers, then the Explore table and the three failure playgrounds.

## Checkpoint

On the RTX 3060 the notebook printed these lines (the timings differ on your machine; the counts, accuracies and bits per byte must match to the digits printed, because every random choice is seeded):

```text
stories: train 130,263, validation 2,659
validation tokens 573,450 (Lab 3.3: 573,450) | 2,240 windows | mean loss 2.0649 nats (Lab 3.3, bf16: 2.0653) | perplexity 7.88
held-out stories of at most 255 GPT-2 tokens: 2,188 of 2,659 validation stories (82 %), 1,622,879 bytes
Vol 3 GPT (3.3 M)    held-out stories            2188 stories  387,742 tokens  4.19 bytes/token  ppl   7.760  bits/byte 0.7063  [0.7001, 0.7124]
Qwen2.5-0.5B-Instruct fp16    2188 stories  378,585 tokens  4.29 bytes/token  ppl   6.888  bits/byte 0.6495  [0.6456, 0.6531]
Qwen2.5-1.5B-Instruct fp16    2188 stories  378,585 tokens  4.29 bytes/token  ppl   5.480  bits/byte 0.5725  [0.5685, 0.5764]
Qwen2.5-1.5B-Instruct NF4     2188 stories  378,585 tokens  4.29 bytes/token  ppl   5.837  bits/byte 0.5937  [0.5897, 0.5976]
70 items; 40 facts, 30 stories
answer positions: [13, 18, 18, 21] (position 0, 1, 2, 3)
Vol 3 GPT                    plain  S     byte   30      18    60.0 %  [ 43.3 %,  76.7 %]
Qwen2.5-0.5B-Instruct fp16   plain  all   byte   70      59    84.3 %  [ 75.7 %,  92.9 %]
Qwen2.5-1.5B-Instruct fp16   plain  all   byte   70      66    94.3 %  [ 88.6 %,  98.6 %]
Qwen2.5-1.5B-Instruct NF4    plain  all   byte   70      66    94.3 %  [ 88.6 %,  98.6 %]
  sum  : 53/70 = 75.7 %
  token: 65/70 = 92.9 %
  byte : 66/70 = 94.3 %
  multiple-choice accuracy (per-byte), 70 items: delta +0.0000 [+0.0000, +0.0000] -> INCONCLUSIVE: 0 of 70 items disagree; a net loss of up to 5.1 % of the items (upper end of the exact 95 % interval) is not ruled out, margin 0.02
  bits per byte on held-out stories: delta +0.0212 [+0.0207, +0.0217] -> REGRESSION: the whole 95 % interval is beyond the margin; a loss larger than 0.01 is indicated at 95 % confidence
items: both right 66, both wrong 4, only 16-bit right 0, only 4-bit right 0
indexed 20,000 training stories in 9 s: 2,720,647 distinct 5-grams, 3,205,886 distinct 8-grams, 3,214,546 distinct 13-grams
F: your facts                                    0/40      0.0 %           0/40      0.0 %           0/40      0.0 %
S: your story items                             28/30     19.9 %           5/30      1.8 %           0/30      0.0 %
planted: 30 passages copied from the corpus     30/30    100.0 %          30/30    100.0 %          30/30    100.0 %
planted, every 10th word replaced               30/30     52.2 %          30/30     22.0 %           0/30      0.0 %
   32      192   657.8ms   993.4ms    0.0%   16.82ms     8.6%  False | True
   64      384   735.9ms  1769.6ms   20.8%   22.49ms    17.2%  True  | True
```

**Provenance notes.** Some numbers of the Checkpoint and of Ch 7.3 were printed by the notebook and not saved at the time: the validation loss 2.0649 and perplexity 7.88, the three n-gram index sizes, the 17.1 passes of playground 10a and its 100.0 % and 17.1 % 8-gram overlaps. A CPU rerun with the notebook's own code reproduces all of them and saves them in `data/lab-7-3-evals/reruns/printed_numbers.json` (the 1,500-step training of 10a is a GPU run and is not repeated). The two verdict lines above come from the corrected `accuracy_verdict` and `regression_verdict`; `data/lab-7-3-evals/reruns/accuracy_verdict.py` reruns them on the saved per-item picks and rewrote the `verdict` column of `compare-fp16-nf4.csv`, leaving every number as the GPU run saved it.

You are done with the build part when:

- you reproduce Lab 3.3's validation loss (2.0649 against 2.0653) before scoring anything else, and can say why that check comes first;
- you can say why the Vol 3 GPT's bits per byte and the serving model's can be compared and their per-token perplexities, in general, cannot;
- the same model scores 75.7 %, 92.9 % and 94.3 % on the same 70 questions under three division rules, and you can say which you would report and why;
- the 16-bit and 4-bit models answer all 70 questions identically, the paired interval of their accuracy has width 0, and you can say why the harness calls that "inconclusive" while the same models differ by +0.0212 bits per byte with a tight interval;
- the n-gram check finds all 30 planted passages at 5, 8 and 13 words, finds the reworded copies at 5 and 8 but not 13, and flags few of your own questions at 8 words;
- you can read from the table of users which alert threshold fires where, and which metric stays quiet through the whole test.

## Explore

The notebook's Explore table has eight knobs: the normalisation (sum, token, byte), the shuffle seed of the options, the number of bootstrap resamples, the prompt format, the n-gram size, the story-length filter, the margin of the regression check, and the number of items. For each, write one sentence: *what changed, and why*. Two of the answers connect to the rest of Vol 7: what a regression margin means for the cost per token of Ch 7.2 (a cheaper build that fails its check is not cheaper), and which of the alerts would have caught the load behaviour measured in Ch 7.1.

## Failure playground

| | Break | Symptom you will see | What you are learning |
| --- | --- | --- | --- |
| 10a | evaluate a GPT on the stories it trained on (a copy of the Vol 3 GPT trained for 1,500 steps on 2,000 stories) | bits per byte 0.8566 on the 2,000 stories it trained on against 1.1336 on unseen ones, and 63.0 % against 46.7 % on questions built from each (the Vol 3 GPT: 0.6926 against 0.7079, and 76.7 % against 76.3 %) | what a held-out set is for, how contamination inflates both perplexity and accuracy, and which number of the n-gram check warns you |
| 10b | compare a 16-bit model with the chat template against a 4-bit model with the plain prompt | "4-bit is 15 points better"; the same two models score the same in one format and up to 20 points apart across formats | that a harness has weights and a format, and what must be held fixed |
| 10c | decide from 10, 20 or 40 questions | on 20 random questions the 95 % intervals of the 0.5 B and the 1.5 B model (really 10 points apart) overlap in 94.3 % of 300 draws and the small model ties or wins in 12.3 %; the 16-bit and 4-bit models tie in 100 % of the draws | what an interval around a small sample can and cannot tell you, and why "no difference found" is not "no difference" |

Diagnose each one in writing before you fix it: the symptom, the cause, the evidence that convinced you, the fix. Review 7.3 has hints.
