# LLMs from Zero — authoring rules (working title)

A learning book on how large language models work, from the neuron to the GPU to the serving
engine. Sister book of *Cloud Native from Zero* (`../cloud-native-from-zero`, rules in
`../cncf-k8s/CLAUDE.md`): same template, visual standard and toolchain unless a rule below says
otherwise. Decided by the operator in a grilling session on 2026-11-30; open decisions are marked.

## Settled decisions (do not re-litigate)
- **One book**, ~8 volumes + a Field Guide (one card per concept). Not separate books for
  training / GPU / inference: they share the same foundations.
- **Scope: the low level only** — what happens inside the model, the GPU and the serving engine,
  up to the point where tokens leave the server. RAG, tool calling, agents, prompt engineering,
  vector databases and agent frameworks belong to a later book on agentic engineering.
- **Finish line:** the reader has built and trained a tiny GPT from scratch, written a GPU kernel,
  served a real open model, and can predict the numbers (VRAM, tokens/s, TTFT, cost) by
  back-of-envelope maths, then measure them.
- **Readers:** can program in Python, high-school maths. Linear algebra, the chain rule and
  probability are taught inside the chapters, when first needed. Standalone (not a sequel).
- English only. 1 chapter = 1 teaching week; ~24 weeks. Self-study and lecturer-led.
- **Running project:** a tiny GPT trained on TinyStories, grown volume by volume. Indonesian text
  is the tokenizer failure playground (more tokens per word → higher cost, shorter context).
- **Volume order:** 0 Map · 1 Neural nets from scratch (backprop) · 2 Language as numbers (tokens,
  embeddings, softmax) · 3 Transformer (attention) · 4 Why GPUs (SRAM/HBM/DRAM, roofline, CUDA,
  Triton, FlashAttention) · 5 Training at scale · 6 Inference (prefill/decode, KV cache, batching,
  PagedAttention, quantization, speculative decoding) · 7 Serving at scale (open: see TRACKER).
- **Hardware for labs:** Vol 1–3, 5 on any laptop (CPU or Apple MPS, tiny models); Vol 4 and 6 on
  free Kaggle/Colab T4 GPUs. Book measurements on the operator's RTX 3060 12 GB (`ai` VM).
- **Honesty labels:** "Versions tested" only for commands actually run. Anything not run here
  (multi-GPU tensor/pipeline parallelism, FP8 — Ampere has none) is labelled "not run here" and
  uses published numbers with the source. Multi-GPU DDP/FSDP runs as CPU processes (gloo).

## Labs
- Jupyter notebooks (Kaggle/Colab are notebook platforms). Every notebook is executed headless
  (CPU and the 3060) before publishing.
- Order: **Predict** (student writes an estimate first) → **Build** (by hand, then the library) →
  **Checkpoint** (expected output) → **Explore** (knobs + a question per knob) →
  **Failure playground** (a pre-broken script: symptom → diagnose → fix).

## Visual standard (operator: "many visualizations; text alone is not enough")
- Per chapter: an "At a glance" concept map, ≥3 mechanism diagrams, tensor-shape diagrams
  (`[batch, seq, d_model]` through each step) wherever tensors move.
- Per lab: a "What you will build" diagram.
- ~1 interactive explorer per volume (tokenizer playground, softmax temperature, attention
  heatmap, embedding map, roofline plotter, KV-cache calculator, prefill/decode timeline).
  The build needs a browser-side render path for these (cncf-k8s renders diagrams to static SVG).
- Charts only from real measured data (the 3060 or a named public source). Never invent numbers.

## References
- End of every chapter: a **Watch · Read · Paper** box, 1–3 items, each with why and which
  minutes/sections; marked core or optional. A Library page groups all of them by volume.
- Every link checked before publishing. Primary sources first (papers, official docs, the
  author's own video/blog).

## GPU access (`ai` VM, 10.10.30.10)
- Operator allowed it for book work 2026-11-30. Started by the operator only; check it is up.
- Native installs + uv venvs, no Docker. Planned: a `book` user without sudo, a worker-only SSH key,
  and a worker_guard exception (`AGY_WORKER_GPU=1`), set up from `homeserver/services/ai/`.
