# Diagram specs: Ch 3.3 (A Tiny GPT) and Lab 3.3

All numbers come from `book/vol-3/ch-3-3.md`, `lab-3-3.md` and the CSVs and JSON in `data/lab-3-3-tinygpt/` (produced by
`notebooks/lab-3-3-tinygpt.ipynb`; provenance in `data/README.md`). Charts read props JSON generated from those CSVs by
`data/make-props.py` (to be extended by the illustrator, one `ch-3-3-NN.props.json` per chart). House style: one
`<svg viewBox="0 0 760 H">`, `var(--cds-*)` colours only, series told apart by tone, marker, dash and direct labels; one accent
colour for the highlighted element throughout, neutral grey for context. Tensor shapes are written in monospace as
`[B, T, d]` with the reference numbers beside them: `B = 64`, `T = 256`, `d = 128`, `V = 19,040`.

## ch-3-3-01 At a glance
Left-to-right pipeline in two rows. Top row, six boxes joined by arrows:
`TinyStories text (first 120 MB, 132,922 stories)` → `tokenise (GPT-2 BPE, renumbered: V = 19,040 of 50,257)` →
`uint16 array (28,302,567 train tokens · 573,450 validation tokens)` → `random windows [B, T+1] → input, target`
→ `GPT: embeddings → 4 blocks → LayerNorm → tied output` (accent colour, the biggest box) → `logits [B, T, V]`.
Second row, under the model box, right to left: `cross-entropy at every position (Ch 2.3)` → `backward + clip (norm ≤ 1.0)` →
`AdamW, lr from warm-up + cosine` with a dashed arrow back up to the model box labelled `"update the weights"`.
A separate branch from the model box going down-right: `generate: last-position logits → temperature, top-k (Ch 2.3) → append
→ repeat`. Three small numbers hanging off the diagram: `"step 0: loss = log V = 9.8543"`, `"end: validation loss 2.07
(perplexity 7.9)"`, `"3,263,232 weights · 402 s on an RTX 3060"`. Chapter links as small grey tags on the boxes: attention and block (Ch 3.1, 3.2),
tokenizer (Ch 2.1), embedding (Ch 2.2), loss and sampling (Ch 2.3), loop (Ch 1.3).

## ch-3-3-02 The full GPT with tensor shapes
A vertical flow, top to bottom, one box per step with the shape written on the right:
`token ids [B, T] = [64, 256]` → two parallel boxes `wte: Embedding [V, d] = [19,040, 128]` and `wpe: Embedding [T, d] = [256, 128]`
joined by a `+` → `[B, T, d] = [64, 256, 128]` → a bracket labelled `"× 4 blocks"` around the expanded block (shapes stay
`[64, 256, 128]` inside, except in the MLP): `LayerNorm → causal multi-head attention (4 heads × 32 = 128) → + (residual)`,
`LayerNorm → MLP 128 → 512 → 128, GELU → + (residual)`; the residual stream drawn as a straight vertical line with the two `+` nodes on it →
`final LayerNorm ln_f [64, 256, 128]` → `matmul with wteᵀ [128, 19,040]` → `logits [B, T, V] = [64, 256, 19,040]` →
`cross-entropy against ids shifted left by one → scalar`. A dashed accent-coloured curve joins the `wte` box to the output matmul box
labelled `"the same matrix: weight tying"`. Right margin, parameter counts next to each part:
`2,437,120 (74.7 %)` at `wte`, `32,768 (1.0 %)` at `wpe`, `198,272 per block, 793,088 in 4 (24.3 %)` at the bracket, `256` at `ln_f`;
under them `total 3,263,232`. Callout at the logits box: `"64 × 256 × 19,040 = 311,951,360 numbers = 1.25 GB in float32: the largest
tensor in the model"`. Footer: `"initialisation: std 0.02; residual-writing layers 0.02 / √(2 · 4)"`.

## ch-3-3-03 From text to training windows
Three stacked panels.
1. `stories`: a stack of rectangles, labelled `132,922 stories in the 120 MB slice`, split by a random shuffle (a small shuffle arrow
   labelled `"fixed seed"`) into `130,263 train stories` and `2,659 validation stories`.
2. `one ribbon of token IDs per set`: a long horizontal strip of small squares with a darker square labelled `<|endoftext|>` between
   stories; labels under the strip: `28,302,567 tokens (56.6 MB as uint16)` for train and `573,450 tokens` for validation. Above the strip
   a sample text `"One day, Tom found a big chest in his room."` (illustration: the first training story's first words) drawn over the first
   squares as its tokens.
3. `a window at a random start i`: the same strip with a bracket `data[i : i+T]` (accent colour) as the input and a bracket
   `data[i+1 : i+T+1]` (second tone) as the target, shifted right by one square. Below it the five-token illustration table:
   input `Once | upon | a | time`, target `upon | a | time | ,`, caption `"T = 4 for the picture; the lab uses T = 256: 256 training examples per window,
   64 windows = 16,384 examples per step"`. Footer: `"windows may cross a story boundary: the <|endoftext|> token says where one ended"`.

## ch-3-3-04 One training step and the learning-rate schedule
Two parts side by side.
Left, a vertical loop of boxes: `get_batch: 64 random windows [64, 256]` → `forward (bfloat16 on the GPU) → loss` → `backward` →
`clip: total gradient norm ≤ 1.0` → `AdamW step (lr from the schedule; weight decay 0.1 on matrices)` with a return arrow to the top.
A side box off the loop: `every 250 steps: loss on 256 fixed train windows and 256 fixed validation windows, print, save checkpoint`.
Right, CHART reading `data/lab-3-3-tinygpt/lr-schedule.csv`, rows with `setting = reference` (x = `step` 0 … 8,000, y = `lr`, 0 … 2.0e-3,
a line). Shade steps 0 … 200 and label `"warm-up: linear, 200 steps"`; label the rest `"cosine decay to 0.1 × peak"`. Mark and label four points with their values:
`step 0: 1.0e-5`, `step 200: 2.0e-3 (peak)`, `step 4,000: 1.136e-3`, `step 7,999: 2.0e-4`. Small grey line underneath for the quick setting
(`setting = quick`, 1,000 steps, warm-up 30; same shape, drawn on its own x-axis scaled to 1,000) is optional; omit it if it crowds the chart.
Axis titles: `"step"`, `"learning rate"`.

## ch-3-3-05 CHART: training and validation loss of the reference run (reads `loss-curves-reference.csv`)
Line chart, x = `step` (0 … 8,000), y = `train_loss` and `val_loss` (`train_loss` = loss on 256 fixed training windows, `val_loss` = on 256
fixed validation windows; both are in the CSV, written by the lab), y axis from 1.8 to 10. Two series, told apart by tone and marker, direct
labels at the right end: `train 2.02`, `validation 2.05`. Two horizontal reference lines: dotted `log V = 9.8543` (label `"a model that has learned nothing"`) and dashed
`unigram loss 6.0062` (label `"a model that ignores context: predicts every token from its frequency"`; both values are printed by the notebook, not in the CSV).
Short vertical ticks at steps 0, 500, 2,000 and 8,000 labelled `"samples in the chapter"`. Inset (or second panel), same series for steps 1,000 … 8,000 on
y 1.95 … 2.7, to show the two curves separating. Caption inside the figure: `"131,072,000 tokens, 4.63 passes over the data; a run on an RTX 3060 took 402 s"`.
Do not draw the quick run in this chart.

## ch-3-3-06 CHART: measured training speed by device (reads `tokens-per-second.csv` and `tokens-per-second-cuda.csv`)
Horizontal bar chart, one bar per row, x = `tokens_per_s` on a **log** axis (about 5,000 … 500,000) because the values span a factor of 40. Bars, top to bottom,
sorted by value, with the value written at the end of each bar and the estimated GFLOP/s (`gflops` column) in grey after it:
`RTX 3060 · bfloat16 · batch 64`, `RTX 3060 · bfloat16 · batch 16`, `RTX 3060 · float32 · batch 64`, `RTX 3060 · float32 · batch 16`,
`Apple M1 GPU (mps) · float32 · batch 16`, `Apple M1 CPU · float32 · batch 16`, `ai VM CPU (10 vCPU) · float32 · batch 16`. Accent colour on the first bar (the one that trained the reference run), neutral
tones for the rest; colour the three device groups (RTX 3060, M1 GPU, CPUs) by tone, with a legend. Footnote: `"GFLOP/s is an estimate: 6 × matmul weights + 12 · L · d · T operations per
token = 20,914,176; the Mac was running other jobs (load column in the CSV)"`. Reference marks on the axis: none. The values come from the
CSVs; do not retype them.

## lab-3-3-01 What you will build
A pipeline of notebook stages, left to right, each a rounded box with its output underneath:
`1 Predict` → `2 Data: download, tokenise, uint16 array (28.3 M tokens)` → `3 Build the GPT (~200 lines) + five checks` →
`4 Batches, schedule, loop` → `5 Time it: tokens/s on cpu, mps, cuda` → `6 Train (quick: 1,000 steps ≈ 13 min on an M1 CPU · reference: 8,000 steps ≈ 7 min on an RTX 3060)` →
`7 Read the run: samples at 4 checkpoints, loss curves, gap ± standard error` → `8 Generate with your own prompts`. Below the pipeline a row of three
red-outlined boxes (the failure playground) `10a learning rate ×10 and ×100`, `10b validating on the training data`, `10c no no_grad, no eval()`.
Output files as small file icons under the stages that write them: `lr-schedule.csv`, `tokens-per-second.csv`, `loss-curves-<setting>.csv`,
`final-eval-<setting>.csv`, `samples.json`, `config.json`, `failure-*.csv`, and a checkpoint (13.1 MB, `tinygpt-<setting>.pt`) written to `.work/` (or beside the notebook if there is no `.work/`).
