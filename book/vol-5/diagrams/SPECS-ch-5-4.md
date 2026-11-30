# Diagram specs · Chapter 5.4 · From Predictor to Assistant

The illustrator draws only what is written here. Every number below comes from `book/vol-5/ch-5-4.md`, from Lab 5.4's
executed run, or from `data/lab-5-4-finetune/*.csv`. Colours are `var(--cds-*)` tokens only. House style: match
`book/vol-1/diagrams/ch-1-1-*.jsx` (fonts, stroke widths, arrowheads, caption position). A plain-text `aria-label` / `<title>`
on every diagram states its one point. Honesty rule: anything measured is tagged "RTX 3060 12 GB, Qwen2.5-0.5B-Instruct (494,032,768
parameters), 160 examples, batch 8, 3 epochs"; the data is "written for this book". Never colour alone: every colour also has a text
label.

Fixed colour roles (reuse in every diagram of this chapter): frozen weights = one neutral token; trained numbers (LoRA A and B, or
all weights in full fine-tuning) = a second, accented token; loss-bearing (trained) tokens = the same accented token; ignored tokens
(`-100`) = a muted token with a dashed outline; preference "chosen" = a third token, "rejected" = a fourth.

---

## ch-5-4-01 · Ch 5.4 at a glance (concept map)

Point: one network, three stages of training, and a small trick to do the later ones on a small GPU.

Left to right, three boxes joined by arrows: **"Pretraining (base model)"** with the sub-line "predicts the next token of web text;
continues, does not answer; Ch 3.3-5.3" -> **"Supervised fine-tuning (SFT)"** with "prompt -> answer pairs, chat template, loss on the answer
only" -> **"Preference tuning"** with "chosen vs rejected answers: RLHF (reward model + PPO) or DPO". Above the three boxes, a bracket
labelled "same network, same loss family". Under the SFT box, a chip "part 1: chat template" and a chip "part 2: loss mask". Under
the preference box, a chip "part 5: DPO loss". Below the whole row, a wide band "LoRA (part 3): freeze W, train B x A" with an arrow to
both SFT and preference tuning, and the line "4,399,104 trainable numbers = 0.89 % of 494,032,768 (r = 8)". A right-hand strip "what we
measured (part 4)": "peak memory: LoRA r = 8 2,989 MiB vs full fp32 10,258 MiB". Bottom strip: "scope: inside the model only; tools, retrieval and agents are a later book". No other numbers.

## ch-5-4-02 · The post-training pipeline

Point: three stages, each with its own data, and what each one adds.

Three columns. Column 1 "Pretraining": data "web-scale text" (no number); output "base model: continues text; does not stop"; mini example: prompt "What is the capital of France?" -> "France is the capital of France. The capital of France is Paris. ... What is the capital of Germany? ..." (the lab's base-model answer, abbreviated). Column 2 "SFT": data "prompt -> answer pairs"; the same example -> "The capital of France is Paris." + a chip "<|im_end|>"; caption "stops by itself". Column 3 "Preference tuning": data "a prompt with a chosen and a rejected answer"; mini example from the lab: chosen "Tokyo." (3.8 tokens on average) against rejected "Great question! The capital city of Japan is Tokyo, ... I hope that helps, ..." (43.1 tokens on average). Arrows between columns labelled "loss on all tokens", "loss on answer tokens only", "loss compares two answers". Under column 3 two small boxes "RLHF: reward model + PPO (InstructGPT)" and "DPO: one loss, no reward model". Bottom: "LoRA can train stages 2 and 3 on one 12 GB GPU".

## ch-5-4-03 · The loss mask over one chat example

Point: the model reads the whole conversation but is graded only on the answer: 8 of 60 tokens.

A horizontal strip of 60 token cells split into groups (do not draw all 60 separately: draw the groups to scale, with the first and last tokens of each group shown). Groups, in order: "system turn" (positions 0-23, ends with `<|im_start|>user\n`), "user text" (24-46, `Triage this support message. ... This is urgent.`), "template tail" (47-51: `<|im_end|>`, `\n`, `<|im_start|>`, `assistant`, `\n`), "answer" (52-58: `category` `=b` `illing` `;` ` urgency` `=` `high`), "end token" (59: `<|im_end|>`). The first three groups are muted with a dashed outline and the label `-100` ("ignored"); the last two use the accent colour and show the true labels below: `5471`, `22086`, `9400`, `26`, `53817`, `28`, `11892`, `151645`. Above the strip: "52 prompt tokens" over the first three groups and "8 answer tokens" over the last two. Below: a ruler "positions 0 ... 59" and the lines "8 of 60 tokens = 13.3 % in the loss" and "in the 160 training examples: answers are 12.4 % of all tokens". A callout with an arrow to the last token: "`<|im_end|>` is in the loss: this is how the model learns to stop". A second small strip below for the unmasked case where all cells are accented, captioned "no mask: every token is graded (playground 13a)". Footnote: "logits at position t predict token t + 1; the loss shifts by one".

## ch-5-4-04 · LoRA: W + B A, with shapes

Point: the frozen matrix plus a product of two thin matrices, and what is trained.

Left: a large square labelled **"W (frozen)"** with shape "[out, in] = [896, 896]" and "802,816 weights" (neutral colour, a padlock icon plus the text "frozen"). Right of it a plus sign and a product: a tall thin rectangle **"B"** "[896, r]" times a short wide rectangle **"A"** "[r, 896]", both in the accent colour, labelled "trained". Between B and A the width "r = 8" drawn as the small shared dimension. Below the product: "delta W = (alpha / r) B A: shape [896, 896], rank at most r"; "alpha = 2r, so alpha / r = 2". The data path underneath: "x [batch, seq, 896]" -> two parallel arrows: one through W, one through A ("[batch, seq, r]") then B, which then merge at a "+" -> "y [batch, seq, 896]". Annotations: "B starts at zero: at step 0 the layer equals the pretrained one", "A starts random (Kaiming uniform)", "after training: W' = W + (alpha/r) B A, one matrix, no extra cost at inference". Counts in a small box: "r = 8: A 8 x 896 = 7,168 + B 896 x 8 = 7,168 = 14,336 numbers = 1.79 % of the layer". No other numbers.

## ch-5-4-05 · Parameter-count comparison

Point: LoRA trains under 2 % of the numbers at every rank in the lab.

A horizontal bar chart on a log axis (powers of ten from 10^6 to 10^9, labelled), four bars from the data in the chapter: "full fine-tuning: 494,032,768 (100 %)", "LoRA r = 16: 8,798,208 (1.78 %)", "LoRA r = 8: 4,399,104 (0.89 %)", "LoRA r = 4: 2,199,552 (0.45 %)". Read values from `data/lab-5-4-finetune/finetune-measure.csv` (column `trainable_params` and `trainable_pct`). To the right of the LoRA bars a small table "per block, seven layers, r = 8: q 14,336 | k 8,192 | v 8,192 | o 14,336 | gate 46,080 | up 46,080 | down 46,080 = 183,296; x 24 blocks = 4,399,104" (from `lora-params.csv`). Footnote: "peft reports the same 4,399,104 for r = 8 on the same seven layers". Tag: "counted in the lab".

## ch-5-4-06 · Measured memory and time

Point: LoRA fits in about 3 GB where full fine-tuning in fp32 needs about 10 GB; rank barely changes the cost.

Two panels from `data/lab-5-4-finetune/finetune-measure.csv`, six runs on a shared category axis in this order: "full fp32", "full bf16", "LoRA r=4", "LoRA r=8", "LoRA r=16", "LoRA r=8 fp32 weights". Left panel: horizontal bars of `peak_mib`, each bar with a lighter inner segment up to `predicted_static_mib` (label "static bill: weights + gradients + optimizer state") and the rest labelled "activations and logits"; a vertical reference line at "12 GB card (11,910 MiB visible)". Values: full fp32 10,258 (static 7,538), full bf16 5,413 (3,769), LoRA r=4 2,959 (976), r=8 2,989 (1,009), r=16 3,049 (1,077), LoRA r=8 fp32 4,875 (1,952). Right panel: bars of `median_step_ms`: 278.8, 188.2, 131.2, 133.1, 134.1, 145.1. Tag: "RTX 3060 12 GB, Qwen2.5-0.5B-Instruct, batch 8, 3 epochs; peak memory = torch.cuda.max_memory_allocated". Legend states that LoRA bars use bf16 frozen weights except the last.

## ch-5-4-07 · Overfitting: train and held-out loss per epoch (playground 13c)

Point: the same 24 examples, three settings; only the high learning rate shows held-out loss turning upward.

Three small-multiple line charts sharing axes, one per run, read from `data/lab-5-4-finetune/failure-overfit.csv`: x axis epoch 1-30, y axis loss on a log scale from `0.001` to `5`; two lines per panel, "training loss" and "held-out loss". Panel titles: "r = 4, lr = 1e-4", "r = 64, lr = 1e-4", "r = 64, lr = 1e-3". Mark the lowest held-out loss with a dot and its label: "0.0224 at epoch 17", "0.0023 at epoch 27", "0.0373 at epoch 15". Mark the last epoch values: "train 0.0008 / held-out 0.0463", "0.0000 / 0.0024", "0.0001 / 0.1495". Under each panel the held-out exact-match: "91.7 %", "100 %", "72.9 %". Caption note: "held-out set = 48 messages; one message is 2.1 points". Tag: "RTX 3060, 24 training examples".

## lab-5-4-01 · What you will build

Point: the lab's path from base model to a tuned, measured, deliberately broken model.

A left-to-right chain of boxes: "base vs instruct (same 5 prompts)" -> "chat template as 36 tokens" -> "loss mask (8 of 60 tokens)" -> "LoRA by hand (W + B A; 4,399,104 numbers at r = 8)" -> "fine-tune 160 examples (about 8 s)" -> "before / after on 48 held-out messages: 0 % -> 93.8 % exact" -> "measure: full vs LoRA r = 4/8/16 -> CSV" -> "tiny DPO". Under the chain, three red-bordered boxes "13a no loss mask", "13b wrong chat template", "13c rank and lr too high" with dashed arrows up to the stages they break (mask, template, fine-tune). Right edge: the outputs, "finetune-measure.csv", "failure-overfit.csv", "before-after.csv". Tag: "RTX 3060 12 GB via agy-gpu; Colab T4: float16 path not run here".
