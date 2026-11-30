# Diagram specs: Ch 6.1 and Lab 6.1

The illustrator draws only what is written here. Every number comes from `book/vol-6/ch-6-1.md`, `lab-6-1.md`, `data/models.json`, or
`data/lab-6-1-kvcache/*.csv` (executed on the RTX 3060, 2026-11-30, model Qwen2.5-1.5B-Instruct at revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, float16).
House style as `book/vol-4/diagrams/SPECS-ch-4-1.md` and `book/vol-1/diagrams/ch-1-3-*.jsx`: one `<svg viewBox="0 0 760 H">`, `var(--cds-*)` colours only,
series told apart by tone, marker, dash and direct labels (never colour alone), a plain-text `aria-label` / `<title>` stating each diagram's one point.
Chart diagrams read a `*.props.json` generated from the CSV by `data/make-props.py` (never typed by hand). Spec-sheet or formula values and measured values must be
visibly different (dashed vs solid, label "formula" vs "measured").

Fixed numbers: model weights 3,087,428,608 B (3.09 GB, float16); parameters 1,543,714,304; 28 layers; d_model 1,536; 12 query heads, 2 key-value heads, head size 128; vocabulary 151,936;
KV cache 28,672 B = 28 KiB per token (formula 2 x 28 x 2 x 128 x 2); same model with 12 key-value heads: 172,032 B per token (6 x); bandwidth used for ceilings 336.2 GB/s (Ch 4.1);
decode ceiling 9.18 ms = 108.9 tokens/s at batch 1; float16 ridge 80.3 FLOP/byte (Ch 4.1); prefill intensity 0.85 x P FLOP/byte (P = prompt tokens), above the ridge from P of about 95.

## ch-6-1-01 · Ch 6.1 at a glance (concept map)
Point: a request is a compute-bound prefill, then memory-bound decode steps that reread a cache which grows with every token.
Left to right along a timeline strip: box "Prompt (P tokens)" -> box **Prefill** (one parallel pass over P tokens; fills the cache; compute-bound; measured TTFT 607.49 ms at P = 4,096) -> box **Decode step** repeated (one token, reads all weights + the cache,
appends 28 KiB; memory-bound; ceiling 9.18 ms = 108.9 tokens/s; measured loop 20.0 ms, 50 tokens/s) -> "next token". A loop arrow from decode back to itself labelled "x (n - 1)".
Under the strip, a box "KV cache" (shape `[batch, kv_heads, tokens, head_dim]` per layer, K and V) with an arrow written by prefill and arrows read and appended by every decode step, and its formula
`2 x layers x kv_heads x head_dim x bytes x tokens` with "28,672 B per token for this model". Two small tags on the strip: "TTFT" spanning prefill, "TPOT" spanning one decode step.
Tags "part 1 ... part 8" pointing to the chapter sections.

## ch-6-1-02 · Prefill vs decode: the shape of the work
Point: prefill multiplies the weights by a tall matrix and reuses each weight P times; decode multiplies by one vector and uses each weight once.
Two columns with the same weight matrix drawn as a fixed grey square labelled `W [1536 x 1536]` (one layer's projection as the example).
Left, **Prefill**: input drawn as a tall tile `x [1, P, 1536]` with "P = 4,096 tokens" and an output tile of the same height; below, "each weight read once, used for P tokens",
"FLOP per byte = 0.85 x P", "above the float16 ridge (80.3) for P above about 95: compute-bound", measured "4,096 tokens: 607.49 ms, 6,743 tokens/s".
Right, **Decode**: input a single thin row `x [1, 1, 1536]`, output a single row; "each weight read once, used for 1 token", "about 1 FLOP per byte: memory-bound", "reads 3,087,428,608 B -> 9.18 ms at 336.2 GB/s -> at most 108.9 tokens/s".
Between the columns a small table of the dimensions only (no tensor values). Footer: "intensity and ridge: Ch 4.1".

## ch-6-1-03 · Recompute vs cache
Point: without a cache every step reprocesses all earlier tokens; with a cache each step processes one.
Two timelines stacked, steps 0 to 5 as columns, prompt of 4 tokens (schematic, say so). Top "no cache": step i draws a block of (4 + i) token cells, all filled; a running count under it "positions processed: 4, 5, 6, 7, 8, 9".
Bottom "with cache": step 0 draws a block of 4 token cells labelled "prefill", then each later step draws one filled cell plus a row of grey "cached K,V" cells it only reads; counts "4, 1, 1, 1, 1, 1".
Right panel with the measured totals: prompt 32, 512 new tokens: 147,200 positions without a cache, 543 with one ("271 x fewer"), but time 24.98 s vs 10.28 s ("2.4 x faster": decode steps have a floor of about 20 ms, ch-6-1-05).

## ch-6-1-04 · KV cache layout with shapes
Point: the cache is two tensors per layer, one new row appended per token, and its size is the product of five numbers.
Left: a stack of 28 thin layer slabs; one pulled out and shown as two tensors, "K [batch, kv_heads, tokens, head_dim] = [1, 2, T, 128]" and "V" same shape, a growing edge on the `tokens` axis with an arrow "one new row per decode step".
Middle: one attention step for a layer: new token's q [1, 12, 1, 128] (12 query heads) to the cache's 2 K/V heads, drawn as 6 query heads sharing each K/V head ("grouped-query attention: 12 query heads, 2 key-value heads, 6 per group").
Right: the formula `2 x L x H_kv x d_head x b x T x B` with each factor annotated with this model's value (2, 28, 2, 128, 2 bytes, T, B) and the product "28,672 B per token"; below it the counterfactual "12 key-value heads: 172,032 B per token (formula, 6 x)".
Below, a one-line example "T = 4,096, B = 1: 117,440,512 B = 112 MiB (measured = formula, `kv-bytes.csv`)". Note: "positions: each key was rotated by its own position before it was cached".

## ch-6-1-05 · CHART: time per generated token, with and without the cache
Reads `data/lab-6-1-kvcache/time-per-token.csv` (cols machine, mode, step, context_tokens, ms). x: context length when the token is produced, 32 to 543 (linear); y: ms per token, 0 to 90.
Two series: `no_cache` (solid, circles, every 8th point plus the last) and `cache` (dashed, squares, steps 1 and later; step 0, the prefill, is drawn as one separate hollow marker labelled "prefill step: 21.99 ms").
Annotations from the data: "cache: median 20.00 ms at every position"; "no cache: 20.69 ms at 33 tokens, 22.47 ms at 128, 32.30 ms at 129 (jump), 33.73 ms at 160, 52.36 at 288, 83.60 at 543"; vertical dashed line at 128 labelled "the two loops cost the same up to here (about 20 ms: Python issuing about 1,200 kernels, ch-6-1-07)";
at 543 a bracket "4.1 x". Footer: "total for 512 tokens: no cache 24.98 s, cache 10.28 s (2.4 x). RTX 3060, float16, median of 3 runs per step; Lab 6.1".

## ch-6-1-06 · CHART: time to first token against prompt length
Reads `data/lab-6-1-kvcache/ttft.csv` (cols prompt_tokens, ttft_ms, prefill_tokens_per_s, flop, compute_ms_at_measured_peak, weight_read_ms). Log-log: x prompt tokens 1 to 16,384, y ms 5 to 4,000.
Series: measured TTFT (solid, circles); "compute floor" (dashed line, FLOP / 26.57 TFLOP/s measured fp16 matmul speed, column `compute_ms_at_measured_peak`); "weight-read floor" a horizontal dashed line at 9.18 ms (column `weight_read_ms`).
Annotations: flat part "1 to 128 tokens: 20.72 to 22.80 ms (the same fixed cost as a decode step)"; "256 tokens: 41.61 ms"; "4,096 tokens: 607.49 ms = 30 decode steps of 20.00 ms; 75 % of the compute floor (458.3 ms)"; "16,384 tokens: 3,007 ms, 83 % of the compute floor".
A second small panel (right axis or inset): prefill tokens/s against prompt length (column `prefill_tokens_per_s`): 48 at 1, 5,614 at 128, peak 7,271 at 2,048, 5,448 at 16,384, with note "attention grows with the square of the length". Footer: "RTX 3060, float16; compute floor counts 2 x 1,310,340,608 x L plus causal attention; Lab 6.1".

## ch-6-1-07 · CHART: one decode step against the context length
Reads `data/lab-6-1-kvcache/decode-vs-context.csv` (cols context_tokens, kv_bytes, eager_ms, gpu_busy_ms, cpu_issue_ms, kernels_per_step, graph_ms, ceiling_ms) and `decode-kernels.csv`. x: context tokens 16 to 16,384 (log, with the cache size in MiB as a second tick row: 0.4, 3.5, 14, 28, 56, 112, 224, 448); y: ms per token 0 to 45.
Four series: "Python loop, wall time" (solid, circles; 19.76 ms at 16 ... 19.95 ms at 16,384, flat); "GPU busy (profiler)" (solid, squares; 11.71 -> 16.46); "CUDA graph replay" (dashed, triangles; 11.68 at 16, 13.59 at 1,024, 15.49 at 2,048, then drawn lighter for 4,096 to 16,384 with the note "static cache: a different attention kernel (fmha_cutlassF, 30.6 ms at 16,384 vs 1.8 ms for flash_fwd_splitkv); not the cost of the cache, see text");
"ceiling = (3,087,428,608 B + KV bytes) / 336.2 GB/s" (dashed grey line, 9.18 -> 10.58, label "formula").
Right inset, a stacked bar for the growth between 16 and 16,384 tokens (4.74 ms of GPU time): "torch.cat copy of the cache 2.87 ms (formula: read + write 470 MB = 2.79 ms)", "attention 1.80 ms (formula: read 470 MB = 1.40 ms)", "other 0.07 ms" (4.74 - 2.87 - 1.80 = 0.07). Label at the left of the chart: "1,198 kernels per step; Python needs 18 to 23 ms to issue them".
Footer: "RTX 3060, float16, median of 30 steps (wall), one profiled step (busy); Lab 6.1".

## ch-6-1-08 · CHART: where the 12 GB go
Reads `data/lab-6-1-kvcache/oom.csv` and `data/lab-4-1-roofline/specs.csv` (`vram_bytes` = 12,488,343,552). One horizontal bar split into: "weights 3,087,428,608 B (2.88 GiB)", "driver and context, by subtraction: 396,923,904 B (0.37 GiB)", "free after loading 9,003,991,040 B (8.39 GiB)".
Below, the free region redrawn as a ruler in sequences of 4,096 tokens (117,440,512 B = 112 MiB each): ticks at 1, 64 (7.0 GiB, "fits by arithmetic"), 69 and 74 (filled, "measured: fits"), 76.7 (dashed line "predicted maximum: 9,003,991,040 / 117,440,512"), 78 and 84 (hatched, "measured: OutOfMemoryError").
A second thin bar: "a prompt of L tokens scored at every position needs L x 303,872 B": ticks 16,384 (4.64 GiB, fits), 29,665 (predicted break), 32,768 (9.27 GiB, OutOfMemoryError). Footer: "RTX 3060 12 GB, float16; failure playground 7c, Lab 6.1".

## lab-6-1-01 · What you will build
Pipeline of five boxes left to right, each with a badge from Lab 6.1's run: 1 **Load and read the shape** (28 layers, 2 key-value heads, 3,087,428,608 B, 28,672 B per token) ·
2 **Loop A, no cache** (147,200 positions) and **Loop B, with cache** (543 positions), identical tokens ·
3 **Measure the loop** (time per token vs position; TTFT 1 to 16,384 tokens) · 4 **Measure the ceiling** (decode vs context: loop 20 ms, GPU busy 11.7 ms, graph 11.7 ms, ceiling 9.18 ms) · 5 **Measure the cache** (bytes measured = formula).
Under the pipeline a band with the three failure playgrounds: 7a "a copy of the cache is thrown away: 12 distinct tokens in 40", 7b "position ids restart at 0: 2 of 60 tokens match", 7c "OutOfMemoryError: 78 sequences of 4,096 tokens (74 fit), a score table at 32,768 tokens".
Footer: "Runs on: Kaggle / Colab T4 or any NVIDIA GPU with 8 GB or more; CPU runs the code with the 0.5 B sibling and small sizes".

## explorer: kv-cache.jsx · The KV cache of a model (spec only, not built)
Modelled on `book/vol-4/explorers/roofline.jsx` (same layout, class names `explorer-controls`, `explorer-control`, `explorer-inspector`, `explorer-metric`, `explorer-reset`, server-rendered then hydrated, `var(--cds-*)` colours). Presets and constants live in `kv-cache.props.json`, generated by `data/make-props.py` from `data/models.json` (never typed by hand).
**State:** preset (or custom: layers, query heads, key-value heads, head size), context length `T`, batch `B`, bytes per number `b`, and a "subtract the weights" checkbox.
**Maths:** KV bytes = 2 x layers x kv_heads x head_dim x b x T x B; per-token bytes = 2 x layers x kv_heads x head_dim x b; the same with kv_heads = query heads ("without grouped-query attention") shown as a ghost value and a ratio; weights bytes = parameters x 2 (16-bit) when the checkbox is on; the largest `B` that fits a given GPU memory = floor((memory - weights) / (per-token bytes x T)).
**Controls:** preset select; `T` slider on a log scale 128 to 1,048,576 with an `<output>` and quick buttons 4,096 / 8,192 / 32,768 / 131,072; `B` slider 1 to 256 (integer); `b` radio: 4 (float32), 2 (float16/bfloat16), 1 (8-bit), 0.5 (4-bit, "bytes per number only; quality not modelled"); checkbox "subtract the weights".
**Plot:** one horizontal bar chart: the KV cache in GB (decimal, 10^9 B) for the current settings as a coloured bar, with three vertical reference lines: "12 GB RTX 3060 (driver: 12,488,343,552 B)", "16 GB T4 (NVIDIA datasheet: 16 GB; not run here)", "80 GB A100/H100 80 GB (not run here)". A bar crossing a line turns hatched, and the readout names which GPUs it fits. When "subtract the weights" is on, the lines move left by the weights' size.
**Readout** (`aria-live="polite"`): "28,672 bytes per token. 4,096 tokens x 1 sequence = 0.12 GB. Without grouped-query attention: 6 x more. Largest batch on the 12 GB line, after the weights: 80." (numbers live, for the preset's own values; the lab measured 76.7 because the driver and context also take 0.37 GiB, which the explorer does not model, and says so in a caption).
**Presets (config values and parameter counts copied from the named files; each preset shows its source in a caption line under the plot):**
| Preset | Layers | Query / KV heads | Head size | Parameters | Source |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct (this book) | 28 | 12 / 2 | 128 | 1,543,714,304 | `Qwen/Qwen2.5-1.5B-Instruct` rev `989aa79`, `config.json`; the lab measures the cache of this model |
| Qwen2.5-0.5B-Instruct | 24 | 14 / 2 | 64 | 494,032,768 | `Qwen/Qwen2.5-0.5B-Instruct` rev `7ae5576`, `config.json` |
| Qwen2.5-7B-Instruct | 28 | 28 / 4 | 128 | 7,615,616,512 | `Qwen/Qwen2.5-7B-Instruct` rev `a09a354`, `config.json` |
| Llama 2 7B | 32 | 32 / 32 | 128 | 6,738,415,616 | `config.json` of the ungated mirror `NousResearch/Llama-2-7b-hf` rev `8efe6c9`; Meta's published configuration. Not run here |
| Llama 3 8B | 32 | 32 / 8 | 128 | 8,030,261,248 | mirror `NousResearch/Meta-Llama-3-8B` rev `315b200`. Not run here |
| Llama 2 70B | 80 | 64 / 8 | 128 | 68,976,648,192 | mirror `NousResearch/Llama-2-70b-hf` rev `d955dd8`. Not run here |
| Llama 3 70B | 80 | 64 / 8 | 128 | 70,553,706,496 | mirror `NousResearch/Meta-Llama-3-70B` rev `fdbf133`. Not run here |
Per-token bytes in 16 bits (for a self-check of the build): 28,672 · 12,288 · 57,344 · 524,288 · 131,072 · 327,680 · 327,680. Full revisions and URLs: `data/models.json`, key `published_configs_for_kv_cache_presets`.
**Things the reader should discover** (caption or nowhere, not extra UI): Llama 2 7B at 4,096 tokens is 2 GiB for one user and does not leave room on a 16 GB card at batch 8; Llama 3 8B has a quarter of its cache because of 8 key-value heads; a 70 B model's weights alone exceed every line on the chart but 80 GB.
**Accessibility and layout:** works at 360 px width; every control is a labelled native input; no information only in colour (hatching and text for "does not fit"); keyboard-operable sliders.
