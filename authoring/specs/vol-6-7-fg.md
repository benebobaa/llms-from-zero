# Vol 6 · Inference, Vol 7 · Serving at Scale, Field Guide — specs

Same hardware rules as Vol 4 (RTX 3060 through `agy-gpu`; students on Kaggle/Colab T4; anything not run
here is labelled and cited). The serving model for Vol 6-7: ONE small open, ungated, permissively licensed
model that fits the 3060 in fp16 with room for a KV cache (≈ 0.5-1.5 B parameters) plus, for quantization,
a ~3 B one in 4-bit if it fits. Record names, licences and exact revisions in `data/models.json` and use
them consistently. Volume explorers: **KV-cache calculator** (Ch 6.1), **prefill/decode timeline** (Ch 6.2).

---

## Ch 6.1 · Prefill, Decode and the KV Cache

Lab slug: `lab-6-1-kvcache`. Tabs: `ch-6-1`, `lab-6-1`, `review-6-1`.

**Question:** why does the first token take longer than the rest, and why does generation get slower and
hungrier for memory as the conversation grows?

**Must teach:** prefill (whole prompt, parallel, compute-bound) vs decode (one token per step, memory-bound;
callback Ch 0.1's 60 tokens/s estimate and Ch 4.1's roofline); recomputing attention every step is wasteful →
the KV cache; its size = 2 × layers × kv_heads × head_dim × bytes × tokens (worked for the chosen model and
for a 7 B / 70 B model from published configs); grouped-query attention reduces it; TTFT and TPOT defined.
**Lab:** generation loop by hand on the chosen model: without cache vs with cache — MEASURE time per token
vs position (CSV); TTFT vs prompt length; decode tokens/s vs the bandwidth ceiling (model bytes / 360 GB/s);
KV cache bytes measured (`torch.cuda.memory_allocated` deltas) vs the formula. Failure playgrounds:
(a) cache not updated → repeated or garbled tokens; (b) position ids wrong when using the cache → quality
drops (show); (c) out of memory at long context (compute where it breaks before running).
**Diagrams:** at a glance; prefill vs decode work shape; recompute vs cache; KV cache layout with shapes;
measured time-per-token chart; TTFT vs prompt length chart; lab what-you-will-build.
**Explorer `kv-cache.jsx`:** model config presets (chosen model, and published 7 B / 70 B configs) + context
length + batch + precision → KV cache GB vs GPU memory lines (12 GB, 16 GB T4, 80 GB).
**References:** lilian-weng-inference-optimization (core), pagedattention-vllm (optional).

## Ch 6.2 · Batching, Scheduling and PagedAttention

Lab slug: `lab-6-2-batching`. Tabs: `ch-6-2`, `lab-6-2`, `review-6-2`.

**Question:** one user gets ~N tokens/s; how does a server give hundreds of users tokens at once on the same GPU?
**Must teach:** batching decode steps amortises weight reads (throughput vs latency trade-off, worked with
the bandwidth model); static vs continuous (iteration-level) batching (Orca); KV cache fragmentation and
PagedAttention (blocks, page table, sharing); prefix caching; chunked prefill (Sarathi) briefly.
**Lab:** install vLLM on the VM in the book user's venv (record version); serve the chosen model; MEASURE
throughput (tokens/s) and per-request latency vs concurrency (1, 2, 4, 8, 16, 32, 64) with a small load
script → CSV; compare with the hand-written loop at batch 1 and batch N. Failure playgrounds: (a) setting
`gpu_memory_utilization` too high → startup OOM; (b) max_model_len too large for the KV cache → refused
requests (read the error); (c) one very long prompt stalling short ones (measure TTFT of short requests
with and without a long one).
**Diagrams:** at a glance; batching amortises weight reads; static vs continuous batching timelines;
PagedAttention blocks and page table; measured throughput/latency vs concurrency chart; lab what-you-will-build.
**Explorer `prefill-decode.jsx`:** a timeline of several requests arriving; toggle static vs continuous
batching; shows TTFT/TPOT per request (simulation with stated simple timing rules, labelled as a model).
**References:** orca (core), pagedattention-vllm (core), sarathi (optional), vllm-docs (core).

## Ch 6.3 · Quantization and Speculative Decoding

Lab slug: `lab-6-3-quant`. Tabs: `ch-6-3`, `lab-6-3`, `review-6-3`.

**Question:** decode is limited by bytes moved; can we move fewer bytes per token, or produce more than one
token per weight read?
**Must teach:** quantization basics (scale, zero point, int8, 4-bit; per-tensor vs per-group; worked example
on 8 numbers); weight-only vs weight+activation; outliers (LLM.int8()); GPTQ and AWQ in outline; measuring
quality (perplexity on a fixed text, a few task prompts); speculative decoding (draft model proposes k
tokens, target verifies in one pass; acceptance rate; output distribution unchanged) with the expected
speed-up formula worked.
**Lab:** quantize by hand (per-group int8/int4 of one weight matrix, error measured); load the chosen model
in fp16 vs 8-bit vs 4-bit with an available, documented method (bitsandbytes or a pre-quantized checkpoint
— record which); MEASURE memory, decode tokens/s and perplexity on a fixed held-out text → CSV; speculative
decoding with a small draft model of the same family if one exists (e.g. via `transformers` assisted
generation) — MEASURE acceptance rate and speed-up; if no compatible pair fits, explain and skip honestly.
Failure playgrounds: (a) per-tensor quantization with an outlier → large error (show); (b) comparing
perplexities computed with different tokenizers/texts; (c) speculative decoding with a mismatched
tokenizer/draft → no speed-up.
**Diagrams:** at a glance; float → int mapping with scale; per-group quantization; outlier problem;
measured memory/speed/perplexity chart; speculative decoding draft/verify timeline; lab what-you-will-build.
**References:** llm-int8 (optional), gptq (optional), awq (optional), speculative-decoding (core),
lilian-weng-inference-optimization (core).

---

# Vol 7 · Serving at Scale

## Ch 7.1 · Serving a Real Model

Lab slug: `lab-7-1-serve`. Tabs: `ch-7-1`, `lab-7-1`, `review-7-1`.
**Question:** what does it take to run a model as a service many people can call, and how do you know it is healthy?
**Must teach:** the OpenAI-compatible HTTP API shape (completion/chat endpoints, streaming tokens over SSE);
server configuration knobs (max concurrency, max model length, memory utilisation); load testing methodology
(open vs closed loop, warm-up, percentiles p50/p95/p99); the metrics that matter: TTFT, TPOT/ITL, throughput,
queue length, KV cache usage; health checks and graceful restarts. Multi-GPU serving (tensor parallel) explained
— "not run here".
**Lab:** vLLM serving the chosen model on the VM (bound to localhost only; tests run on the VM itself); a
load generator in Python (asyncio + httpx) measuring TTFT/ITL distributions at several request rates → CSV;
read vLLM's Prometheus `/metrics` and plot KV cache usage and queue length under load. Failure playgrounds:
(a) measuring with a closed loop and calling it throughput at a rate; (b) reporting the average and missing
the tail (show p99); (c) server saturates: latency explodes past a knee (find it).
**Diagrams:** at a glance; request lifecycle through the server; streaming timeline; load-test setup; measured
latency percentiles vs rate chart (the knee); metrics dashboard sketch from real numbers; lab what-you-will-build.
**References:** vllm-docs (core), orca (optional).

## Ch 7.2 · Capacity and Cost per Token

Lab slug: `lab-7-2-cost`. Tabs: `ch-7-2`, `lab-7-2`, `review-7-2`.
**Question:** how many users can one GPU serve, and what does a million tokens cost you to produce?
**Must teach:** from measured throughput at a latency target to capacity (users at a given request rate);
cost per million tokens = GPU cost per hour / tokens per hour (worked with the 3060's measured throughput and
an explicit assumption for hourly cost — e.g. electricity at the measured power draw, or a cloud GPU price
cited with a date); input vs output token costs (prefill vs decode); utilisation and idle cost; batching's
effect on cost; why providers price output higher. Use only measured numbers + clearly stated assumptions.
**Lab:** take Ch 7.1's measurements; MEASURE GPU power draw under load (`nvidia-smi --query-gpu=power.draw`)
→ energy per million tokens; compute capacity at p95 TTFT targets; a small cost calculator. Failure
playgrounds: (a) cost computed at peak throughput but served at low utilisation; (b) ignoring prefill tokens;
(c) mixing per-token and per-request metrics.
**Diagrams:** at a glance; throughput-latency trade-off with a target line; cost formula breakdown; measured
energy per token; capacity chart; lab what-you-will-build.
**References:** lilian-weng-inference-optimization (optional), distserve (optional).

## Ch 7.3 · Observability and Model Evals

Lab slug: `lab-7-3-evals`. Tabs: `ch-7-3`, `lab-7-3`, `review-7-3`.
**Question:** the server is up and fast; is the model any good, and will you notice when it gets worse?
**Must teach:** model-level evaluation only (app/agent evals are the agents book): perplexity on held-out text;
benchmark-style multiple-choice evaluation by log-likelihood of each answer; contamination (test data in
training data) and how to check for n-gram overlap; comparing two model variants fairly (same prompts,
same decoding, confidence intervals via bootstrap); regression checks after quantization or a new
version; dashboards/alerts for TTFT, error rate, KV usage (production observability).
**Lab:** a tiny eval harness: perplexity on a held-out TinyStories slice for the Vol 3 GPT and the chosen
model; a 50-100 item multiple-choice set you write yourself scored by log-likelihood; bootstrap confidence
interval; compare fp16 vs 4-bit from Ch 6.3 → CSV. Failure playgrounds: (a) evaluating on training data
(contamination) → inflated score; (b) a different prompt format between variants → fake difference;
(c) too few items → overlapping intervals called a win.
**Diagrams:** at a glance; eval harness flow; log-likelihood scoring of options; bootstrap interval picture;
measured comparison chart with intervals; lab what-you-will-build.
**References:** chinchilla (optional for perplexity context), lilian-weng-inference-optimization (optional).

---

# Field Guide (`book/field-guide/`, like Cloud Native from Zero's)

One card per concept the book teaches (~60 cards), 8 groups: Numbers & hardware · Neural nets · Training ·
Text · Transformer · GPU programming · Inference · Serving. Card template: **What and why** · **Diagram**
(one, reusing or simplifying a chapter diagram) · **Minimal example** (a few lines of code or a worked
number, from a lab) · **Key numbers** (with sources) · **How it fails** (3 × symptom / cause / fix, from the
labs' failure playgrounds) · **Related** (cards, chapter, lab). Build it LAST, from the finished chapters;
`volume.json` with `"kind": "guide"` like the sister book (`../cloud-native-from-zero/book/field-guide/volume.json`).
