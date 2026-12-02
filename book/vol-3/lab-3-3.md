# Lab 3.3 · Build and Train a Tiny GPT

**Goal:** assemble the GPT of Ch 3.3 in about 200 lines of PyTorch, check it five ways before training, train it on TinyStories in a quick setting (a laptop CPU) and a reference setting (a GPU), read the loss curves and the stories it writes at four checkpoints, time training on every device you have, and break the training loop three ways.

**Time:** about 4 hours (the notebook itself runs for about 13 minutes in the quick setting on an M1 CPU, and about 7 minutes in the reference setting on an RTX 3060). **Runs on:** any laptop, CPU only for the quick setting; the reference setting wants a GPU (an NVIDIA card, or Apple `mps`: about 1 h 39 min on the M1's GPU by the measured rate). Kaggle and Colab were not run here; the reference setting uses bfloat16 autocast on CUDA, so on a GPU older than Ampere make `autocast_for` return `nullcontext()` (float32), also not run here. On a laptop, run it with `uv run --with torch --with tiktoken --with matplotlib jupyter lab`. The notebook downloads 120 MB of TinyStories (training split, licence CDLA-Sharing-1.0) from Hugging Face by itself, so it needs internet once. Choose the setting with the environment variable `TINYGPT_SETTING` (`quick`, the default, or `reference`) and the device with `TINYGPT_DEVICE` (`cpu`, `mps`, `cuda`; default: the fastest present).

**Versions tested:**
- quick setting: Python 3.12.10, PyTorch 2.15.0, tiktoken 0.14.0, matplotlib 3.11.2, Apple M1 laptop (macOS arm64) (cpu), executed headless on 2026-11-30 (training steps 512 s, 784 s with evaluation and sampling, on a machine that was also running other jobs).
- reference setting: Python 3.12.3, PyTorch 2.15.0+cu132, tiktoken 0.14.0, matplotlib 3.11.2, NVIDIA GeForce RTX 3060 (cuda), executed headless on 2026-11-30 (training steps 395 s, 402 s with evaluation and sampling).

{{diagram lab-3-3-01.jsx | What you will build}}

{{notebook notebooks/lab-3-3-tinygpt.ipynb | Lab 3.3 · A Tiny GPT}}

## Steps

The notebook walks through each step with code you run and change. In outline:

1. **Predict first.** Before running anything, write down the formula for the weight count, the step-zero loss, the number of tokens in a step and steps in a pass, tokens per second on three devices, and whether training or validation loss ends lower.
2. **Data.** Download 120 MB of TinyStories, split the stories at random 98 % / 2 %, tokenise with `tiktoken` `gpt2`, renumber the tokens that occur to `0 … V-1`, write two `uint16` arrays. Print the counts and check the round trip.
3. **Build the GPT.** `CausalSelfAttention`, `Block`, `GPT` (token and position embeddings, four blocks, final LayerNorm, output layer tied to the token embedding) and `generate`, about 200 lines.
4. **Five checks before training.** The weight count against the formula; shapes; the step-zero loss against `log V`; library attention against the hand-written mask-and-softmax; changing a future token must not change earlier logits.
5. **Batches, schedule, loop.** Random windows with the target shifted by one; linear warm-up and cosine decay; AdamW with weight decay on matrices only; gradient clipping; a fixed evaluation set; a checkpoint at every evaluation. Print the learning rate at five steps and save the whole schedule.
6. **Time it.** Three warm-up and ten timed training steps on each device present (cpu, `mps` or `cuda`, and float32 and bfloat16 on CUDA); convert tokens per second to estimated GFLOP/s and compare with Lab 0.1.
7. **Train.** One setting per run. Print a line at every evaluation; save the loss curve.
8. **Read the run.** Samples from three fixed prompts at four checkpoints; the loss curves against `log V` and the unigram loss; the gap between training and validation with its standard error; generation with your own prompt at several temperatures.
9. **Checkpoint, Explore, Failure playground** (below), then a last cell that prints the versions that ran.

Everything is seeded: `1337` for the training run's model and batches, and a separate model with seed `0` for the five checks before training (so the checks' step-zero loss `9.8897` and the training run's `9.8723` are two different random models). The notebook saves its measurements to `data/lab-3-3-tinygpt/` and a checkpoint (13.1 MB) to `.work/`.

## Checkpoint

The notebook prints these lines. The last digit may differ across PyTorch versions and hardware; the quick and the reference setting share everything up to the training line. All blocks below are from the reference run on the RTX 3060 unless marked.

The data:

```text
stories 132,922 (train 130,263, validation 2,659)
train tokens 28,302,567   validation tokens 573,450   vocabulary used V = 19,040 (of 50,257)
bytes per token: 4.16        (the 120 MB file divided by all tokens; the story text alone is about 4.1)
log V = 9.8543
round trip: Once upon a time, there was a little girl named Lily.
```

The five checks:

```text
parameters: 3,263,232   formula V·d + T·d + L·(12d² + 13d) + 2d = 3,263,232
  token embedding (also the output layer) 2,437,120 = 74.7 % of the model
  position embedding 32,768   the 4 blocks 793,088   final LayerNorm 256
shapes: ids (1, 256) -> logits (1, 256, 19,040)
step-zero loss 9.8897   (log V = 9.8543)
library attention vs hand-written attention: max abs difference of the logits 7.75e-07
changing token 100: logits before position 100 differ by 0.0e+00, from position 100 on by 1.4e+00
```

The schedule (reference: 8,000 steps of 64 windows, 4.63 passes over the data):

```text
reference: 8000 steps x 64 windows x 256 tokens = 131,072,000 tokens = 4.63 passes over the 28,302,567 training tokens
  lr at step     0: 1.000e-05
  lr at step   199: 2.000e-03
  lr at step   200: 2.000e-03
  lr at step  4000: 1.136e-03
  lr at step  7999: 2.000e-04
```

The speed benchmark, on the M1 (quick run) and on the RTX 3060 (reference run), with the one-minute load average of the machine in the last column. The Mac was running other jobs, so treat its rows as upper bounds on how long you will wait, not as a clean benchmark:

```text
Apple M1 (quick run):
approximate training FLOPs per token: 20,914,176
device     dtype batch  ms/step  tokens/s  GFLOP/s   load
   cpu   float32    16    413.8     9,898      207   10.2
   mps   float32    16    184.9    22,149      463   10.2

RTX 3060 and the VM's CPU (reference run):
approximate training FLOPs per token: 20,914,176
device     dtype batch  ms/step  tokens/s  GFLOP/s   load
   cpu   float32    16    536.1     7,640      160    1.1
  cuda   float32    16     25.4   161,113    3,370    1.1
  cuda   float32    64     94.2   173,937    3,638    1.1
  cuda  bfloat16    16     14.4   284,296    5,946    1.1
  cuda  bfloat16    64     49.0   334,406    6,994    1.1
```

Training, quick setting (M1 CPU, `d = 128`, 4 layers, 1,000 steps of 16 windows):

```text
[quick] step     0  lr 6.67e-05  train 9.8723  val 9.8732  (   14 s)
[quick] step   100  lr 1.98e-03  train 4.5682  val 4.5777  (   76 s)
[quick] step   500  lr 1.14e-03  train 3.5628  val 3.5628  (  328 s)
[quick] step  1000  lr 0.00e+00  train 3.2224  val 3.2230  (  784 s)
step 0: train 9.8723  val 9.8732   (log V = 9.8543)
final : train 3.2224  val 3.2230   gap +0.0007   perplexity 25.1
4,096,000 tokens in 512 s of training steps = 7,998 tokens/s (784 s with evaluation and sampling)
```

Training, reference setting (RTX 3060, bfloat16, 8,000 steps of 64 windows):

```text
[reference] step     0  lr 1.00e-05  train 9.8723  val 9.8731  (    0 s)
[reference] step   250  lr 2.00e-03  train 3.6943  val 3.6925  (   13 s)
[reference] step   500  lr 1.99e-03  train 3.0369  val 3.0421  (   26 s)
[reference] step  2000  lr 1.77e-03  train 2.3600  val 2.3760  (  101 s)
[reference] step  8000  lr 0.00e+00  train 2.0242  val 2.0529  (  402 s)
step 0: train 9.8723  val 9.8731   (log V = 9.8543)
final : train 2.0242  val 2.0529   gap +0.0287   perplexity 7.8
131,072,000 tokens in 395 s of training steps = 331,861 tokens/s (402 s with evaluation and sampling)
```

The `lr` printed at step 8,000 (and at step 1,000 of the quick run) is `0`: the loop prints 0 for the final evaluation, which comes after the last update. The last update, at step 7,999, used `2.0e-4`, a tenth of the peak.

How big the gap is, with standard errors:

```text
       train, the 256 fixed windows of the table:   256 windows  loss 2.0242 +- 0.0232
  validation, the 256 fixed windows of the table:   256 windows  loss 2.0529 +- 0.0212
                     train, 1,280 random windows:  1280 windows  loss 2.0225 +- 0.0097
                   validation, all 2,240 windows:  2240 windows  loss 2.0653 +- 0.0074
```

The stories at step 500, 2,000 and 8,000 are in Ch 3.3; yours will be identical to them if you run the reference setting on a GPU with the same PyTorch, and close in quality if you do not. The quick run reaches validation loss `3.2329` on all validation windows, and writes sentences with names and a subject but loses the thread within a few sentences.

You are done with the build part when:

- the parameter count equals the formula, and the step-zero loss is within `0.1` of `log V`;
- library and hand-written attention agree to about `1e-6`, and the causal check shows `0.0` before position 100;
- the validation loss falls from about `log V` to below the unigram loss (`6.0062`) in a few hundred steps, and ends at about `3.2329` (quick) or `2.0653` (reference);
- the first sample, at step 0, is random tokens, and the last one is made of sentences with names, places and quotation marks.

## Explore

The notebook's Explore table has six knobs: the model size (`n_layer`, `d_model`), the context length, the number of steps, the learning rate, the sampling settings (`temperature`, `top_k`) and dropout. For each, change one thing in the quick setting and write one sentence: *what changed, and why*. Two answers connect to later volumes: why a larger model at the same step count does or does not give a better validation loss (Vol 5: scaling) and why a longer context costs more per token (Vol 4: attention memory).

## Failure playground

| | Break | Symptom you will see | What you are learning |
| --- | --- | --- | --- |
| 10a | the learning rate multiplied by 10 and by 100 (200 steps of batch 8) | no error and no `nan`; validation loss at step 200 is `4.47` for the healthy run, `5.41` at 10 times the rate and `5.83` at 100 times (the unigram loss is `6.0062`); clipping does not rescue the 100 times run | a rate that is too high shows as a slow curve far behind the healthy one, not as a crash (all runs are still falling at step 200); a loss near the unigram value suggests the model has learned little beyond token frequencies; the effect of clipping is one seed per run and changes sign between the two machines (`0.07` better on the GPU, `0.15` worse on the M1), so it is not explained here |
| 10b | evaluating on windows of the training slice instead of on unseen stories (a 50,000-token slice, 600 steps) | the "validation" loss on the training slice falls to `2.88` while the loss on unseen stories has its minimum `4.67` at step `200` and then rises to `4.74` | a validation set must be data the optimiser never saw; what overfitting looks like when the two curves part; why this model, with more weights than the slice has tokens, overfits it (the loss on the slice stays at `2.88`, not near `0`, so the slice is not memorised yet) |
| 10c | generating without `torch.no_grad()` and without `model.eval()` | no error; one forward pass of 256 tokens has autograd save `22.1` MB for a backward pass that never comes (`12.9` MB of them are the model's own weights, in memory anyway; about `9.2` MB are activations) and takes `1.7` ms instead of `1.2` ms on the GPU (on the busy M1 CPU: no measurable difference; the notebook also prints a ratio for 40 greedy tokens, `1.37` in the GPU run, but does not save it, so it is not a checked number); with dropout `0.2` the same input gives different outputs twice in train mode and identical ones in eval mode | what autograd stores and when; why `no_grad` is not optional in an inference loop; which layers behave differently in train and eval mode (the model of the lab has no dropout, so `eval()` changes nothing there, and the lab shows what it does when dropout exists) |

Diagnose each one in writing before you fix it: the symptom, the cause, the evidence that convinced you, the fix. Review 3.3 has hints.

A note on two traps in the data: the notebook renumbers the tokens that occur in the slice, so a prompt containing a token that never occurs raises a `KeyError` in `encode()` (try a word from a different domain); and the end-of-story token `<|endoftext|>` appears inside a sample whenever the model decides a story is over, because the generation loop does not stop at it.
