# Vol 3 · The Transformer — chapter specs

The volume where the reader builds and trains their own GPT. Labs run on a laptop (CPU/MPS); the book's
reference runs also go on the RTX 3060 (`agy-gpu`) and the chapter reports both. Volume explorer:
**attention heatmap** (Ch 3.1). Running project: a tiny GPT on TinyStories.

Fix the reference model ONCE (Ch 3.3) and reuse it in 3.4 and later volumes:
`n_layer = 4, n_head = 4, d_model = 128, context = 256, vocab = the Ch 2.1 BPE tokenizer or tiktoken gpt2`
— the writer of 3.3 may adjust for training time but must record the final config in
`data/lab-3-3-tinygpt/config.json`, and train for a fixed number of steps with a fixed seed.

---

## Ch 3.1 · Attention

Lab slug: `lab-3-1-attention`. Tabs: `ch-3-1`, `lab-3-1`, `review-3-1`.

**Question:** an MLP sees a fixed window of tokens with fixed weights. How can each token look at *all*
earlier tokens and decide, per sentence, which ones matter?

**Must teach:**
- The problem with fixed windows and averaging (the "bank" example from Ch 0.1; "it" referring to different
  nouns in two sentences).
- Attention as a soft lookup: query, key, value; scores = q·k; softmax over positions (callback to Ch 2.3);
  output = weighted average of values. A fully worked example with 3-4 tokens and 2-D vectors: every number.
- Scaling by √d_k: why (variance of a dot product of random vectors grows with d; show numerically).
- The causal mask: a token may not look at the future during training (callback to Lab 1.1's "missing
  causal mask" idea; here it is real); implement with −∞ before softmax.
- Matrix form: Q = XW_q, K = XW_k, V = XW_v; `softmax(QKᵀ/√d_k + mask) V` with shapes [T, d]; cost grows
  with T² (compute the attention matrix size for T = 1,024 and 8,192 in float16: bytes).
- Multi-head attention: several smaller heads in parallel, concatenated, projected; why (different
  relations at once).
- In production: attention is the part whose cost grows with context length; the T² memory problem is what
  FlashAttention (Vol 4) and the KV cache (Vol 6) address; long-context models.

**Lab:** attention by hand in NumPy/PyTorch on a 4-token example (print every intermediate matrix); then
one self-attention layer as matrices; verify against `torch.nn.functional.scaled_dot_product_attention`
(max abs difference); MEASURE time and memory of naive attention vs T (T = 128 … 4,096 on the device
present; CSV); visualise the attention weights of a single head on a sentence (save the matrix as JSON
for the explorer). Failure playgrounds: (a) no causal mask → training loss collapses suspiciously fast
because the model reads the answer (use a tiny next-token task, measure); (b) no √d scaling with large d →
softmax saturates (show the max weight → 1.0 and tiny gradients); (c) mask applied after softmax (zeros
instead of −∞) → rows no longer sum to 1.
Explore: d_k, number of heads, T.

**Diagrams:** at a glance; q/k/v as a soft lookup (database analogy); worked 4-token attention with all
numbers; matrix form with shapes; causal mask as a triangle; multi-head split/concat; measured time/memory
vs T chart; lab what-you-will-build.
**Explorer `attention.jsx`:** a sentence of ~8 tokens; pick a query token, see its attention weights over
earlier tokens as bars/heatmap row; toggle causal mask; a temperature-like scale slider for √d_k
(demonstrating saturation). Weights from the lab's exported JSON (a real trained or hand-built head).

**References:** 3blue1brown-attention-ch6 (core), jay-alammar-illustrated-transformer (core),
attention-is-all-you-need (optional), lilian-weng-attention (optional).

---

## Ch 3.2 · The Transformer Block

Lab slug: `lab-3-2-block`. Tabs: `ch-3-2`, `lab-3-2`, `review-3-2`.

**Question:** attention mixes information across positions; what else does a block need so that dozens of
them can be stacked and still train?

**Must teach:**
- The block: x → LayerNorm → multi-head attention → add (residual) → LayerNorm → MLP (d → 4d → d, GELU,
  callback Ch 1.3) → add. Pre-norm vs post-norm (GPT-2 uses pre-norm).
- Residual connections as a gradient highway (callback Ch 1.2's vanishing gradients): measure gradient norm
  at layer 1 for a deep stack with and without residuals.
- LayerNorm: what it computes (mean/variance per token), worked example on a 4-number vector; why it keeps
  activations in range.
- Position information: attention is order-blind (permute the input → permuted output; show); learned
  absolute position embeddings (GPT-2) vs RoPE (rotary; explain the rotation idea in 2-D with a worked
  angle example).
- Counting parameters of one GPT-2-small block (attention 4·d² + 4d, MLP 8·d² + 5d, two LayerNorms 4d) and
  the whole model ≈ 124 M (verify exactly with PyTorch on a config, not from memory).
- In production: the same block in every modern LLM with small changes (RMSNorm, SwiGLU, RoPE, grouped-query
  attention) — name them, do not teach them in depth.

**Lab:** build the block in PyTorch from `nn.Linear` pieces (no `nn.Transformer`); check shapes; permutation
test with and without position embeddings; MEASURE gradient norm at the first layer vs depth (2, 8, 32
blocks) with and without residuals → CSV; parameter count of a GPT-2-small-sized config vs 124,439,808
(compute in the lab; that is GPT-2 small's published parameter count — verify by instantiating
`transformers.GPT2LMHeadModel(GPT2Config())` if available offline, else by your own formula, and report
which). Failure playgrounds: (a) residual removed in a 32-block stack → gradients vanish (measured);
(b) LayerNorm over the wrong dimension (batch instead of features) → train/eval mismatch (show);
(c) position embeddings missing → the model cannot tell "dog bites man" from "man bites dog" (show the
identical outputs up to permutation).

**Diagrams:** at a glance; the block diagram with the residual stream; residual as a highway (gradient
paths); LayerNorm worked example; position: permutation problem + learned vs rotary; parameter breakdown
of one block (bar or table chart from the lab); measured gradient-norm-vs-depth chart; lab
what-you-will-build. No explorer.

**References:** jay-alammar-illustrated-transformer (core), resnet (optional), layer-norm (optional),
roformer-rope (optional), gpt-2 (optional).

---

## Ch 3.3 · A Tiny GPT

Lab slug: `lab-3-3-tinygpt`. Tabs: `ch-3-3`, `lab-3-3`, `review-3-3`.

**Question:** put it all together: can you train a GPT yourself, on your laptop, that writes children's
stories?

**Must teach:**
- The full model: token + position embeddings → N blocks → final LayerNorm → output layer (tied) → logits;
  the training objective over all positions (callback Ch 2.3).
- Data pipeline: tokenize TinyStories slice once, store as a uint16 array, sample random windows of length
  T+1 for (input, target) pairs; train/validation split and why we watch validation loss.
- The training loop with AdamW, learning-rate warm-up and decay (cosine), gradient clipping; evaluation
  every K steps; checkpointing.
- Generation: the loop from Ch 0.1 made real (autoregressive sampling with temperature/top-k from Ch 2.3).
- Reading the run: step-zero loss ≈ log V; train vs validation curves; overfitting on a tiny slice.
- How long it takes and why: tokens per second on the M1 CPU, M1 GPU (mps) and RTX 3060 (measured) — tie
  to Vol 0's matmul measurements and preview Vol 4.
- In production: this is (a small) GPT-2; what changes at scale (Vol 5); TinyStories' result that tiny models
  can be coherent on simple language (cite the paper).

**Lab:** the full GPT in ~200 lines of PyTorch; train the reference config for a fixed budget (e.g. 10-20
minutes on MPS/GPU; a shorter "quick" setting for CPU-only students) → loss curves (train/val) CSV; MEASURE
tokens/second on each device available (M1 cpu, mps; RTX 3060 via agy-gpu) → CSV; generate samples at
T = 0.8 from fixed prompts at checkpoints (step 0, 500, 2000, final) and save them (the chapter shows real
samples, unedited). Save the final checkpoint under `data/lab-3-3-tinygpt/` ONLY if < 50 MB (else keep it on
the ai VM and describe how to reproduce). Failure playgrounds: (a) learning rate 10× too high → loss spikes /
NaN (measured); (b) training and validating on the same data → validation looks perfect; (c) forgetting
`model.eval()` / `torch.no_grad()` in generation → slower and memory grows (measure).
Explore: model size, context length, steps, temperature at generation.

**Diagrams:** at a glance; the full GPT architecture with shapes; data pipeline (text → ids → windows);
training loop with warm-up/decay schedule (plot of the actual LR schedule used); measured train/val loss
chart; measured tokens/s per device chart; a "samples over training" panel (text from the lab, rendered as
a diagram or a table in the chapter); lab what-you-will-build. No explorer.

**References:** karpathy-build-gpt (core), tinystories (core), gpt-2 (optional), karpathy-reproduce-gpt2 (optional).

---

## Ch 3.4 · What Did the Model Learn?

Lab slug: `lab-3-4-inside`. Tabs: `ch-3-4`, `lab-3-4`, `review-3-4`.

**Question:** the tiny GPT writes stories. Is there anything we can actually see inside it that explains
how context changes meaning?

**Must teach (only what the lab can show on the Ch 3.3 model; no claims about big models beyond cited papers):**
- Reading attention patterns: previous-token heads, heads that attend to the start, heads that look back
  at a name.
- Induction heads: the "[A][B] … [A] → [B]" copying circuit; the repeated-random-tokens test (loss on the
  second copy drops sharply if induction heads exist); cite the Anthropic papers.
- Probing: train a linear classifier on hidden states to detect a property (e.g. "is this token inside a
  quote", "is the subject plural" — pick something measurable in TinyStories) layer by layer.
- The logit lens: decode intermediate residual-stream states through the output layer to see the
  prediction forming layer by layer.
- Honest limits: correlation vs mechanism; small models vs large ones.
- In production: interpretability is an active research area; what it is used for (debugging, safety
  evaluations); no hype.

**Lab:** load the Ch 3.3 checkpoint (or retrain the quick config); plot attention patterns for a few heads on
a fixed story; run the repeated-random-tokens induction test (loss on first vs second half) → CSV; a linear
probe per layer → accuracy per layer CSV; logit lens top-1 token per layer for a sentence. Failure
playgrounds: (a) a probe that "works" on random labels too (overfitting the probe; measure the control);
(b) reading meaning into one head from one example (show the pattern changes across examples);
(c) attention ≠ explanation (zero-ablate a head with a striking pattern and measure the loss barely changes,
if that is what the lab finds — report what it actually finds).

**Diagrams:** at a glance; attention patterns of named heads (from the lab); the induction mechanism
(two-step circuit); measured induction test chart; probe accuracy by layer chart; logit lens table/diagram;
lab what-you-will-build.

**References:** anthropic-mathematical-framework-circuits (core), anthropic-induction-heads (core).

---

## Vol 3 finish
- Volume overview, glossary terms, library already placed; publish when all pages build with zero warnings.
