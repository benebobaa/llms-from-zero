# Vol 5 · Training at Scale — chapter specs

Readers trained a tiny GPT (Vol 3) and know the GPU's limits (Vol 4). This volume explains how real models
are trained. Honesty rule: the book has ONE RTX 3060. Multi-GPU techniques run either as several processes
on the CPU (PyTorch `gloo` backend — real code, real communication) or are explained with diagrams and
cited published numbers, labelled "not run here". Volume explorer: **training-memory calculator**
(Ch 5.1: parameters, precision, optimizer, batch, sequence → GB per component).

---

## Ch 5.1 · The Training Loop at Scale: Memory, Precision, Accumulation

Lab slug: `lab-5-1-memory`. Tabs: `ch-5-1`, `lab-5-1`, `review-5-1`.

**Question:** a model that fits on a GPU for inference often cannot be trained on it. Where does training
memory go, and what are the tricks that make it fit?

**Must teach:**
- The memory bill per parameter: weights, gradients, optimizer state (AdamW: 2 numbers), master weights in
  mixed precision — the 16 bytes/parameter accounting (ZeRO paper) vs 2 for fp16 inference (callback Ch 1.2).
- Activations: grow with batch × sequence × layers × d; why they dominate for long sequences.
- Mixed precision: fp16 vs bf16 (range vs precision; callback Ch 2.3's overflow table), loss scaling for
  fp16, autocast; what the 3060 supports (bf16 yes, FP8 no — cite).
- Gradient accumulation (callback Ch 1.2/1.3's "gradients add"): same result as a big batch (show
  numerically equal up to rounding).
- Activation checkpointing: trade compute for memory; measure both.
- In production: these four are on in essentially every large training run; the order engineers turn them on.

**Lab (on the 3060 via agy-gpu, with a CPU-only quick variant for students without a GPU):** take the Ch 3.3
GPT scaled up (e.g. d = 512, 8 layers) and MEASURE peak memory and step time for: fp32; bf16 autocast;
+ gradient accumulation; + activation checkpointing; find the largest batch that fits for each → CSV; check
accumulation equivalence (max abs difference of gradients). Failure playgrounds: (a) fp16 without loss
scaling → gradients underflow to zero (show the fraction of zero grads); (b) accumulating without dividing
the loss by the number of micro-batches → effective learning rate too high; (c) OOM: read the error and
compute which component did not fit.
**Diagrams:** at a glance; the memory bill stacked bar per parameter; activation memory growth; fp32/bf16/
fp16 bit layouts; accumulation timeline; checkpointing recompute diagram; measured memory/time chart; lab
what-you-will-build.
**Explorer `train-memory.jsx`:** inputs: parameter count, precision, optimizer, batch, sequence length,
layers, d_model, checkpointing on/off → stacked bar of GB (weights / grads / optimizer / activations) with
a 12 GB and an 80 GB reference line. Formulas stated in the chapter; activation estimate labelled as an estimate.
**References:** mixed-precision-training (core), zero (optional), hf-ultrascale-playbook (core).

---

## Ch 5.2 · Scaling Laws

Lab slug: `lab-5-2-scaling`. Tabs: `ch-5-2`, `lab-5-2`, `review-5-2`.

**Question:** if you have a fixed compute budget, should you train a bigger model on less data or a smaller
model on more? Can you predict the loss before training?

**Must teach:**
- Training compute ≈ 6 · N · D FLOP (N parameters, D tokens): derive the 6 (2 forward + 4 backward per
  parameter per token; callback Ch 1.2's "backward ≈ 2× forward").
- Power laws: loss falls as a power of N, D and compute (Kaplan 2020); log-log straight lines.
- Chinchilla (Hoffmann 2022): compute-optimal training uses roughly 20 tokens per parameter — state exactly
  what the paper found and its caveats; why many later models are trained far beyond that (inference cost).
- Using a small sweep to predict a bigger run; what scaling laws do not predict (specific abilities).
- In production: how labs plan runs; data becoming the constraint.

**Lab:** train the Vol 3 GPT at 4-6 sizes (e.g. 0.2 M … 10 M parameters) for a fixed token budget each on
TinyStories (on the 3060; a reduced sweep for CPU students), record final validation loss and compute (6ND)
→ CSV; fit a power law in log space (least squares, by hand with NumPy); predict the next size and then
train it to check. Failure playgrounds: (a) comparing models trained for different numbers of tokens
(confounded sweep); (b) fitting a line in linear space instead of log space; (c) extrapolating far beyond
the sweep (show the prediction error grows).
**Diagrams:** at a glance; 6ND derivation; power-law on log-log axes (concept); measured loss-vs-compute
chart with the fit; Chinchilla trade-off picture (cited numbers only); lab what-you-will-build.
**References:** kaplan-scaling-laws (core), chinchilla (core), google-deepmind-scaling-book (optional), gpt-3 (optional).

---

## Ch 5.3 · Many GPUs

Lab slug: `lab-5-3-parallel`. Tabs: `ch-5-3`, `lab-5-3`, `review-5-3`.

**Question:** a frontier model does not fit on one GPU and would take centuries to train on one. How is the
work split across thousands?

**Must teach:**
- Data parallelism (DDP): replicate the model, split the batch, all-reduce gradients; what all-reduce is
  (ring all-reduce with a worked 4-worker example and its 2(N−1)/N communication cost).
- Sharding (ZeRO stages / FSDP): split optimizer state, gradients, weights across workers; memory per GPU
  for each stage (worked numbers for a 7 B model on 8 GPUs using the 16 bytes/param accounting).
- Tensor parallelism (Megatron): split a layer's matrices across GPUs; where the communication happens.
- Pipeline parallelism (GPipe): split layers into stages, micro-batches, the bubble (compute its size).
- Interconnects: why NVLink/InfiniBand matter (cite bandwidths; "not run here").
- In production: 3D parallelism combinations; failures and checkpoint/restart at scale.

**Lab (CPU processes, gloo — real distributed code):** launch 2-4 processes with `torch.distributed`
(`torchrun` or `mp.spawn`) training the tiny GPT with DDP; verify gradients match a single-process run on
the full batch; MEASURE step time vs number of processes and the all-reduce share → CSV (CPU numbers,
clearly labelled); run FSDP on CPU if supported by the installed PyTorch (else explain and skip with the
error shown). Tensor and pipeline parallelism: implement a 2-way split of one MLP layer across two processes
by hand (column-parallel then row-parallel) and check it equals the unsplit layer. Failure playgrounds:
(a) different random seeds per rank for model init → replicas diverge (show); (b) forgetting to shard the
data (every rank sees the same batch) → no speed-up in data seen; (c) a deadlock from a collective called on
only some ranks (show with a timeout, then fix).
**Diagrams:** at a glance; DDP with all-reduce; ring all-reduce steps; ZeRO stages memory bars (worked
numbers); tensor-parallel matmul split; pipeline schedule with the bubble; measured CPU scaling chart; lab
what-you-will-build.
**References:** hf-ultrascale-playbook (core), zero (core), megatron-lm (optional), gpipe (optional).

---

## Ch 5.4 · From Predictor to Assistant: Instruction Tuning, Preferences and LoRA

Lab slug: `lab-5-4-finetune`. Tabs: `ch-5-4`, `lab-5-4`, `review-5-4`.

**Question:** a pretrained model continues text; a chat model answers. What training turns one into the other,
and how can you fine-tune a model on one small GPU?

**Must teach:**
- Base model vs instruction-tuned: supervised fine-tuning (SFT) on prompt/response pairs; chat templates and
  special tokens (a model-level mechanism; tool use is out of scope — the agents book).
- Loss masking: train only on response tokens (show the mask).
- Preference tuning: RLHF in outline (reward model + RL, InstructGPT) and DPO (the loss on chosen vs
  rejected pairs) — the DPO loss written out with a worked number.
- LoRA: freeze W, learn a low-rank update BA (rank r); parameter count for a d × d layer at r = 8 (worked);
  merge after training; why it fits on small GPUs.
- In production: the post-training stack; evaluation is hard (Vol 7).

**Lab (3060 via agy-gpu; Colab T4 for students):** pick a small open, ungated model with a permissive licence
that fits (≤ 0.5-1.5 B parameters; record which and its licence); SFT it with LoRA (write LoRA by hand on
`nn.Linear` first, then optionally with the `peft` library) on a tiny instruction dataset you write or a
small permissively licensed one (record the licence) — e.g. 200 examples of a narrow task; show
before/after generations on held-out prompts; MEASURE trainable parameters, memory and time for full
fine-tuning (if it fits) vs LoRA r = 4/8/16 → CSV. A DPO step on a handful of preference pairs is optional,
only if it runs. Failure playgrounds: (a) no loss masking → the model learns to write prompts; (b) wrong chat
template at inference → degraded answers; (c) LoRA rank/learning rate too high → overfits the tiny set
(show train vs held-out).
**Diagrams:** at a glance; pretraining → SFT → preference tuning pipeline; loss mask over a chat example;
LoRA as W + BA with shapes; parameter-count comparison; measured memory/time chart; lab what-you-will-build.
**References:** instructgpt (core), lora (core), dpo (optional).

---

## Vol 5 finish
Overview, glossary terms, publish when every page builds with zero warnings.
