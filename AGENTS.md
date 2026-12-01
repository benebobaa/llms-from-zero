# LLMs from Zero — authoring rules

A learning book on how large language models work, from the neuron to the GPU to the serving
engine. Built on the same toolchain, page template and visual standard as *Cloud Native from Zero*
(`../cloud-native-from-zero`, rules in `../cncf-k8s/CLAUDE.md`) unless a rule below says otherwise.
The two books' topics are unrelated: never present them to readers as companions. Decided by the operator in a grilling session on 2026-11-30; open decisions are marked.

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
  PagedAttention, quantization, speculative decoding) · 7 Serving at scale (capacity, cost per token,
  multi-GPU serving, prefill/decode disaggregation, scheduling, observability, model-level evals).
  Vol 3 ends with "What did the model learn?" (induction heads, probing, why context changes meaning).
- **Scope boundary:** structured output only as a decoding mechanism (token masking); chat templates in
  instruction tuning; model-level evals only. Tool use, RAG, agents, app/agent evals → the agents book.
- **Title / site:** "LLMs from Zero", benelabs.tech/llms-from-zero. This directory is the (future
  public) repo; only the Instructor Companion (answer keys) is private (Claude Docs). Nothing private
  in the repo; local until the operator says push.
- **Process:** a pilot (Vol 0 + Ch 1.1) proves the template before scaling. Operator reviews the pilot
  and Vol 1 closely, then spot-checks later volumes from a one-page "what changed / what to check" sheet.
- **Prose writer:** decided by a blind bake-off on Ch 2.3 (agy Gemini Neon high vs Sonnet 5.5 high vs
  Opus 5.5); the director checks every technical claim whoever writes.
- **Hardware for labs:** Vol 1–3, 5 on any laptop (CPU or Apple MPS, tiny models); Vol 4 and 6 on
  free Kaggle/Colab T4 GPUs. Book measurements on the operator's RTX 3060 12 GB (`ai` VM).
- **Honesty labels:** "Versions tested" only for commands actually run. Anything not run here
  (multi-GPU tensor/pipeline parallelism, FP8 — Ampere has none) is labelled "not run here" and
  uses published numbers with the source. Multi-GPU DDP/FSDP runs as CPU processes (gloo).

## Labs
- Sources are `notebooks/src/<lab>.py` (percent format, reviewable); `python3 build/nb.py` generates
  the committed `.ipynb`. Every number quoted in a lab page or chapter comes from an executed run,
  saved under `data/` with its provenance in `data/README.md`.
- Jupyter notebooks (Kaggle/Colab are notebook platforms). Every notebook is executed headless
  (CPU and the 3060) before publishing.
- Order: **Predict** (student writes an estimate first) → **Build** (by hand, then the library) →
  **Checkpoint** (expected output) → **Explore** (knobs + a question per knob) →
  **Failure playground** (a pre-broken script: symptom → diagnose → fix).

## Build directives
`{{diagram name.jsx | caption}}` (static SVG at build time), `{{explorer name.jsx | caption}}`
(server-rendered + hydrated in the browser; lives in `book/vol-N/explorers/`), `{{notebook path | caption}}`
(Colab / Kaggle / download / run-locally box). Diagram and explorer colours: `var(--cds-*)` only.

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
  author's own video/blog). Source of truth: `reference/refs.json` (verified, with how);
  `build/library.py` places each item in a volume and writes `book/vol-0/library.md`.
- YouTube does not verify from the operator Mac (TLS interception on that path); check from the
  `ai` VM (`agy-gpu run --no-lock 'curl …oembed…'`).

## GPU access (`ai` VM, 10.10.30.10)
- Operator allowed it for book work 2026-11-30. Started by the operator only; check it is up.
- Native installs + uv venvs, no Docker. Workers reach it only through `~/.agents/bin/agy-gpu`
  (launched with `AGY_WORKER_GPU=1`) as the sudo-less `book` user (homeserver `services/ai/book-user.sh`);
  one GPU job at a time (lock). PyTorch 2.15.0+cu132 runs on the 580 driver (CUDA 13.0).
