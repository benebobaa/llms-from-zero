# Lab 5.4 · From Predictor to Assistant

**Goal:** see what instruction tuning changes in a real model, then do it yourself: put the same prompts to a base model and its instruction-tuned sibling, print the chat template as tokens, build the loss mask that trains only on the answer, write LoRA by hand on `nn.Linear`, fine-tune a 0.5 B-parameter model on a small instruction set written for this book, measure what full fine-tuning and LoRA at three ranks cost in memory and time, run a tiny DPO step, and break fine-tuning three ways.

**Time:** about 3 hours, of which the whole notebook runs in about 6 minutes on the reference GPU. **Runs on:** a CUDA GPU with 12 GB or more; the reference run is the book's RTX 3060 12 GB. A free Colab or Kaggle T4 (16 GB) should fit everything (the full fine-tuning row is the one that may not, and the code catches an out-of-memory error and records it); a T4 has no bfloat16 compute, so the code switches its compute type to float16 and the fine-tuning loop uses a loss scaler. A loss scaler can only unscale float32 gradients, so on that path the LoRA adapters train in float32 (LoRA r = 8 peaks at 3,939 MiB instead of 2,989 MiB) and the full fine-tuning row with bfloat16 weights is skipped. That path was tested end to end by forcing it on the RTX 3060 (`LAB54_DTYPE=float16`; `data/lab-5-4-finetune/reruns/fp16-path-output.txt`), not on a real T4, so T4 speeds are not measured. The DPO loop has no loss scaler. There is no CPU variant: a 0.5 B model trains far too slowly on a CPU. Install locally with `uv run --with torch --with transformers==5.24.1 --with peft --with jupyter jupyter lab`.

**Models:** `Qwen/Qwen2.5-0.5B-Instruct` (revision `7ae557604adf67be50417f59c2c2f167def9a775`) and its base `Qwen/Qwen2.5-0.5B` (revision `060db6499f32faf8b98477b0a26969ef7d8b9987`): Apache-2.0, not gated, 494,032,768 parameters each, the same vocabulary. The notebook pins both revisions.

**Data:** a narrow task (support-ticket triage into one fixed line) with 160 training and 48 held-out messages that a script builds from sentences **written for this book**; 20 training and 8 held-out preference pairs, also written for this book. No scraped or copyrighted text. They are saved as CSVs in `data/lab-5-4-finetune/`.

**Versions tested:** Python 3.12.3, PyTorch 2.15.0+cu132 (CUDA 13.2), transformers 5.24.1, peft 0.22.0 on an NVIDIA GeForce RTX 3060 12 GB (the `ai` VM, Linux x86_64), compute dtype bfloat16. Executed headless on 2026-12-02.

{{diagram lab-5-4-01.jsx | What you will build}}

{{notebook notebooks/lab-5-4-finetune.ipynb | Lab 5.4 · From predictor to assistant}}

## Steps

The notebook walks through each step with code you run and change. In outline:

1. **Predict first.** Write down what a base model does with a raw question, what share of the loss an answer is when nothing is masked, how many numbers LoRA adds to one `896 × 896` layer at rank 8, what full fine-tuning's memory bill is, and what you expect LoRA to need.
2. **Base against instruct.** The same five prompts, raw and through the chat template, greedy decoding; whether each answer stops by itself. Save `base-vs-instruct.csv`.
3. **The chat template as tokens.** Print the template for one message, then its 36 token ids; the special tokens.
4. **Loss masking.** Build the label list with `-100` on the prompt and print the mask for one example (`chat-template-tokens.csv`); write the masked cross-entropy by hand and compare it with the library's.
5. **LoRA by hand.** A `LoRALinear` module (frozen `W`, `A` and `B`, scale `α/r`); check that step 0 is unchanged, that merging gives the same output, that only `A` and `B` get gradients; count parameters for one layer and for the whole model at `r = 4, 8, 16` (`lora-params.csv`), and compare with `peft`.
6. **The data.** Read how the 160 + 48 messages are built; the held-out set uses 16 unseen issue sentences; its openers and closers are only partly new (15 of 48 messages have a new opener, 27 of 48 a new closer).
7. **Fine-tune.** A plain PyTorch loop (padding, masked loss, AdamW, warm-up and linear decay, clipping); baselines first, then LoRA `r = 8`; before and after on held-out messages (`before-after.csv`, `training-curve.csv`).
8. **Measure.** Trainable parameters, peak GPU memory, time per step and held-out quality for full fine-tuning (fp32 and bf16 weights), LoRA `r = 4, 8, 16`, LoRA with fp32 weights and LoRA on the base model (`finetune-measure.csv`); the predicted bill against the measured peak; the embedding rows of `<|im_end|>` in the two models (`embedding-rows.csv`).
9. **DPO.** The loss with a worked number; a tiny DPO run with the adapters-off model as reference, at two learning rates (`dpo-worked.csv`, `dpo-run.csv`, `dpo-answers.csv`).
10. **Checkpoint, Explore, Failure playground** (below), then a last cell that prints the versions that ran.

## Checkpoint

The notebook prints these lines (exact digits differ a little between GPUs and library versions; times depend on the machine).

The template and the mask:

```text
60 tokens in total, 8 in the loss (13.3%)
loss by hand 4.97217 | the library's 4.97217 | difference 0.00e+00
same example, loss on every token (no mask): 4.86371
```

LoRA by hand:

```text
q_proj 896x896: full 802,816 | LoRA r=8: A 8x896 + B 896x8 = 14,336  (1.79% of the layer)
at step 0 the output is unchanged: True
merged layer equals the layer with adapters: max abs difference 5.96e-07  (float32 rounding)
whole model r=8: 24 x 183,296 = 4,399,104 trainable = 0.89% of 494,032,768
peft r=8 on the same seven layers: 4,399,104 trainable of 498,431,872 (ours: 4,399,104)
```

Before and after, 48 held-out messages (the instruction never states the output format):

```text
instruct (untuned)   {'format_ok': '0.0%', 'exact': '0.0%', 'category_ok': '8.3%', 'urgency_ok': '0.0%', 'first_line_exact': '0.0%', 'stopped': '6.2%'} | held-out loss on the answer tokens 5.357
loss at step 1: 5.3177 | step 5: 1.2332 | last step: 0.0003
epoch 3: train loss 0.0004  held-out loss 0.0174
after LoRA r=8 on the instruct model: {'format_ok': '100.0%', 'exact': '93.8%', 'category_ok': '93.8%', 'urgency_ok': '100.0%', 'first_line_exact': '93.8%', 'stopped': '100.0%'}
```

Cost, RTX 3060 12 GB, 160 examples, batch 8, 3 epochs:

```text
full fine-tuning (fp32 weights)    trainable 494,032,768 (100.00%)  peak   10258 MiB  step  278.0 ms
full fine-tuning (bf16 weights)    trainable 494,032,768 (100.00%)  peak    5416 MiB  step  188.1 ms
LoRA r=4                           trainable   2,199,552 (  0.45%)  peak    2959 MiB  step  131.0 ms
LoRA r=8                           trainable   4,399,104 (  0.89%)  peak    2989 MiB  step  132.7 ms
LoRA r=16                          trainable   8,798,208 (  1.78%)  peak    3050 MiB  step  133.9 ms
LoRA r=8 (fp32 weights)            trainable   4,399,104 (  0.89%)  peak    4875 MiB  step  145.0 ms
full fine-tuning, static state: 494,032,768 x (4 weights + 4 gradients + 8 AdamW) = 7,538 MiB
```

DPO:

```text
margin = beta x (1.5 - (-1.0)) = 0.1 x 2.5 = 0.2500
sigma(margin) = 0.5622  ->  loss = -ln 0.5622 = 0.5759
first training step: loss 0.6946 (ln 2 = 0.6931 expected when policy = reference)
    4   0.0000 |      16.8552   100.0% |         16.6263   100.0%
greedy answer length on the 8 held-out questions (tokens, mean): before 30.2, after 10.1
```

You are done with the build part when:

- the instruct model's untuned answers are chatty and 0 % are in the exact format, and after LoRA nearly all are;
- the hand-written masked loss equals the library's, and you can say which tokens carry the signal;
- LoRA's trainable parameter count equals `peft`'s, and LoRA's peak memory is a fraction of full fine-tuning's;
- you can compute the DPO loss of the worked example by hand.

## Explore

The notebook's Explore table has eight knobs: the rank (1, 2, 32, 64), `alpha`, the learning rate, which layers get adapters (only `q_proj` and `v_proj` as in the original paper, or all seven), the number of training examples, the number of epochs, a different system prompt at inference, and DPO's `beta`. For each, write one sentence: *what changed, and why*. Two connect straight to the chapter: how few examples teach the format (is it the format or the urgency that needs more?), and what happens to the held-out loss when you train for more epochs (compare with playground 13c).

## Failure playground

| | Break | Symptom you will see | What you are learning |
| --- | --- | --- | --- |
| 13a | train with a label on every token (`mask=False`) | the held-out score is as good as before, yet the model's loss on the user's own tokens drops and it writes the instruction itself when given an empty user turn | what the loss mask decides: not the score, but what the model learns to produce |
| 13b | seven ways to format the prompt at inference | the same weights answer in the right format, in the right format without stopping, or not at all | the template is part of the model; what matters in it is the end of the prompt, and the end token is what stops generation |
| 13c | 24 examples, 30 epochs, rank 64 and a 10 times higher learning rate | training loss near zero while held-out loss turns upward and the score drops | overfitting a tiny set; that at rank 64 the learning rate decides the damage (the small-rank, high-rate run was not tried); recording held-out loss every epoch |

Diagnose each one in writing before you fix it: the symptom, the cause, the evidence that convinced you, the fix. Review 5.4 has hints.
