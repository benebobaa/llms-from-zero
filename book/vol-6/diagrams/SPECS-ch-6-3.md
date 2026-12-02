# Diagram specs: Ch 6.3 and Lab 6.3

The illustrator draws only what is written here. Every number comes from `book/vol-6/ch-6-3.md`, `lab-6-3.md`, `data/models.json`, or
`data/lab-6-3-quant/*.csv` (executed on the RTX 3060, 2026-11-30; models Qwen2.5-1.5B-Instruct rev `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`
in float16, Qwen2.5-0.5B-Instruct rev `7ae557604adf67be50417f59c2c2f167def9a775` as the draft, Qwen2.5-7B-Instruct rev `a09a35458c702b33eeacc393d103063234e8bc28` in NF4;
bitsandbytes 0.50.2, PyTorch 2.15.0+cu132, transformers 5.24.1).
House style as `book/vol-6/diagrams/SPECS-ch-6-1.md` and `kit.jsx`: one `<svg viewBox="0 0 760 H">`, `var(--cds-*)` colours only,
series told apart by tone, marker, dash and direct labels (never colour alone), a plain-text `aria-label` / `<title>` stating each diagram's one point.
Chart diagrams read a `*.props.json` generated from the CSV by `data/make-props.py` (never typed by hand). Formula values and measured values must be
visibly different (dashed vs solid, label "formula" vs "measured"). Simulated quantization (fake-quantized weights, no memory or speed change) must be labelled "simulated".

Fixed numbers: serving model weights 3,087,429,632 B allocated (3,087,428,608 B of parameters); parameters 1,543,714,304, of which the embedding 233,373,696 (466,747,392 B in 16 bits, stays 16-bit in every format);
body weights 1,310,340,608; bandwidth for ceilings 336.2 GB/s (Ch 4.1); 16-bit decode ceiling 9.18 ms = 108.9 tokens/s (Ch 6.1);
bits per weight with a 16-bit scale per group g: `bits + 16 / g` (int4, g = 128: 4.125).

## ch-6-3-01 · Ch 6.3 at a glance (concept map)
Point: decode is bytes divided by bandwidth, so there are two levers: fewer bytes per token, or more tokens per read of the bytes.
Centre-left box "One decode step reads all the weights: 3.09 GB / 336.2 GB/s = 9.18 ms (Ch 6.1)". Two branches to the right.
Top branch **Quantization: fewer bytes per weight** with three small boxes: "scale + rounding (part 1)", "one scale or one per group (part 2)", "weights only vs weights + activations; outliers (part 4)"; below it the measured result strip: "4-bit: 1.21 GB instead of 3.09 GB; perplexity 11.855 vs 10.884; 7.75 ms vs 11.94 ms from a graph; hand loop 28.88 ms vs 20.50 ms (part 5, 6)".
Bottom branch **Speculative decoding: more tokens per read** with boxes: "draft k tokens, verify in one pass (part 7)", "acceptance rate alpha, tokens per round E (part 7)", "measured: alpha about 0.80, 1.03 to 1.05 x best average, eager 0.58 to 0.75 x (part 8)".
A band at the bottom shared by both: "Both pay off only while the step is memory-bound: quantization needs a kernel that reads the packed bytes; speculation needs a verification pass that costs one step."
Tags "part 1 ... part 8" pointing to the chapter sections.

## ch-6-3-02 · Float to integer mapping with a scale
Point: the scale sets the spacing of the integer grid; rounding to the nearest grid point is the error.
Horizontal number line of the eight weights from the chapter (0.12, -0.31, 0.05, 0.27, -0.08, 0.19, -0.22, 1.60) drawn as dots on a float axis from -0.5 to 1.7 (axis compressed schematically between 0.4 and 1.5; say so).
Under it a second axis with the int4 grid for one scale 0.2286: ticks for q = -7 ... 7 at positions q x 0.2286 (only q = -1, 0, 1, 2 ... 7 need labels), with the tick of q = 7 at 1.60.
Thin arrows from each dot to its nearest grid tick (rounded value written under the tick: 0.229, -0.229, 0.0, 0.229, -0.0, 0.229, -0.229, 1.6); the error of each as a short bar. Callouts: "scale = 1.60 / 7 = 0.2286", "q = round(w / s)", "w-hat = q x s", "largest error 0.109 (the weight 0.05 rounds to 0, the weight 0.27 to 0.229)".
Right panel: the int8 version of the same axis with scale 0.0126 (grid so fine it appears as a continuous ruler), "largest error 0.006, half a step". Bottom strip: asymmetric form "s = (max - min)/(2^bits - 1), zero point z = 2 for these numbers, scale 0.1273, largest error 0.063".

## ch-6-3-03 · Per-tensor, per-row and per-group scales
Point: more scales follow the data more closely, at a cost of 16 bits per scale.
Three small matrices drawn as grids of cells (same 4 x 8 schematic grid, say "schematic"), each with its scales drawn as coloured bands: left "per tensor: one scale for everything" (one band over the grid, an outlier cell marked with a star); middle "per row: one scale per row"; right "per group of g: one scale per g consecutive weights in a row" (bands of 4 cells, group g = 128 written as the real value).
Under each the cost line: "bits per weight = 4 + 16 / (number of weights per scale): 4.000 (one scale), 4.01 (per row of 1,536), 4.125 (g = 128), 4.5 (g = 32), 5.0 (g = 16)".
Below, the 8-number example redrawn: two groups of four with their scales 0.0443 and 0.2286 and the error row "mean error 0.051 (one scale) -> 0.019 (two groups)".

## ch-6-3-04 · CHART: the outlier problem
Reads `data/lab-6-3-quant/weight-scan.csv` (cols name, rows, cols, std, max_abs, max_over_std) and `quant-error.csv` (cols matrix, name, bits, group, weight_error_pct, output_error_pct, bits_per_weight, max_over_std).
Left panel: strip chart of `max_over_std` for all 196 linear matrices, one dot per matrix, x = matrix index in file order (or sorted ascending, label the choice), y = max |w| / std from 0 to 110. Horizontal dashed lines at the median 15.4 and at 30 (label "16 matrices above 30"). Highlight and label two dots: "typical: layers.22.self_attn.o_proj, 15.4" and "largest: layers.15.self_attn.q_proj, 102.8 (largest weight 3.06, std 0.030)"; also label min 5.2.
Right panel: grouped bars of `output_error_pct` for int4 with one scale / per row / group 128 / group 32 for the two highlighted matrices: typical 60.27 / 18.64 / 12.00 / 9.83 %; largest-ratio 97.42 / 24.09 / 14.60 / 10.73 %. A small bracket on the one-scale bars: "step bigger than almost every weight: 97 % of the output is lost".
Footer: "RTX 3060 machine for the file read; the error is arithmetic on the tensors, W x for 64 random Gaussian vectors; symmetric int4; Lab 6.3".

## ch-6-3-05 · CHART: perplexity of each scheme
Reads `data/lab-6-3-quant/scheme-perplexity.csv` (cols scheme, bits, group, ppl, ppl_vs_16bit_pct, tokens) and `formats.csv` (cols format, weight_bytes, ppl, ...).
Horizontal bars of perplexity, log x axis from 10 to 10^7, one bar per row, labelled with the value. Rows (simulated): 16-bit original 10.884; int8 per tensor 11.233; int8 group 128 10.889; int4 group 32 12.140; int4 group 128 13.052; int4 per row 19.605; int4 per tensor 8,590,864 (bar runs to the right edge, label "the model is broken"). A vertical dashed line at 151,936 labelled "guessing uniformly among the 151,936 tokens". Below a second block (measured, solid-outlined, different fill): 8-bit (LLM.int8) 10.962; 4-bit (NF4) 11.855; 7 B 4-bit (NF4) 8.756.
Percent labels from the CSV: +3.2, +0.05, +11.5, +19.9, +80.1 (vs 10.884); measured +0.7 (8-bit), +8.9 (NF4).
Footer: "WikiText-2 raw test, 64 windows of 1,024 tokens = 65,472 scored tokens; simulated rows round every linear weight and keep running in 16 bits; measured rows are bitsandbytes; Lab 6.3".

## ch-6-3-06 · CHART: activation outliers in one layer
Reads `data/lab-6-3-quant/activation-outliers.csv` (cols layer, channels, max_channel_absmax, median_channel_absmax, max_over_median, worst_channel) and `w8a8-error.csv` (cols method, output_error_pct, layer).
Left panel: dot plot on a log y axis (0.1 to 5,000), one dot per linear layer (196), x = layer index in network order, y = `max_over_median`. Label the top points: layers.1.mlp.down_proj 8,315 (largest channel 3,646 vs median channel 0.44), layers.2.mlp.down_proj 5,477, layers.26.mlp.down_proj 1,008; a dashed line at the median layer's 16.0 (layers.17.self_attn.k_proj).
Right panel: four horizontal bars for `layers.1.mlp.down_proj` (output error against the 16-bit answer, weights int8 per row throughout): "activations 16-bit 1.16 %", "int8 one scale per tensor 5.47 %", "int8 one scale per token 2.37 %", "LLM.int8 split (115 outlier channels in 16-bit) 0.59 %".
Footer: "512 tokens of WikiText-2; 16-bit serving model; Lab 6.3".

## ch-6-3-07 · CHART: memory, quality and speed of 16, 8 and 4 bits
Reads `data/lab-6-3-quant/formats.csv` (cols format, weight_bytes, ppl, eager_ms, graph_ms, ceiling_ms, tasks_correct, ...) and `decode-profile.csv` (cols format, kernels, gpu_busy_ms, python_issue_ms).
Three small-multiple panels over four categories (16-bit, 8-bit, 4-bit NF4, 7 B 4-bit NF4; the 7 B bar in a different tone and labelled "7.6 B parameters"):
(1) weights in GB: 3.09, 1.78, 1.21, 5.85, with a dashed horizontal line "12 GB card (12,488,343,552 B)" and a note "7 B in 16 bits: 15.2 GB, OutOfMemoryError".
(2) perplexity: 10.884, 10.962, 11.855, 8.756.
(3) ms per token as paired bars (hand loop solid, CUDA graph hatched) with the ceiling as a dashed tick: 16-bit 20.50 / 11.94 / 9.18; 8-bit 89.64 / (none: "graph capture failed") / 5.31; NF4 28.88 / 7.75 / 3.61; 7 B 30.39 / 22.79 / 14.17.
Under panel (3) a small table of the profiler: kernels per step 1,169 / 3,917 / 1,141; GPU busy 11.98 / 15.79 / 7.95 ms; Python issue 28.48 / 126.34 / 40.57 ms (measured with the profiler recording: about 1.4 times the unprofiled loop times 20.50 / 89.64 / 28.88 ms, and they move with the CPU load; say so in a footnote).
Footer: "RTX 3060, float16 compute, 32-token prompt, 96 tokens, median of 3 runs; ceiling = bytes read per token / 336.2 GB/s; Lab 6.3".

## ch-6-3-08 · CHART: one matrix-vector product, three implementations
Reads `data/lab-6-3-quant/dequant-microbench.csv` (cols method, stored_bytes, ms, effective_GBps, output_error_pct).
Left: three boxes showing the data path of each method: (a) 16-bit: "27.53 MB read -> multiply"; (b) own 4-bit: "7.10 MB read -> unpack -> write 27.5 MB 16-bit copy -> read it again -> multiply" (the extra arrows in a warning tone and hatched); (c) fused kernel: "7.74 MB read -> unpack in registers -> multiply".
Right: horizontal bars of time in microseconds on a log axis (10 to 2,000): 16-bit 85.7, own unpack-then-multiply 1,033.7 ("12 x slower"), bitsandbytes NF4 kernel 43.5 ("1.97 x faster than 16-bit, with 3.56 x fewer bytes"). Under each bar the stored bytes and the output error: 0 %, 12.22 %, 9.36 %.
Footer: "one [8960, 1536] matrix (model.layers.10.mlp.up_proj), vector of 1,536; median of 7 loops of 50 timed with CUDA events; Lab 6.3".

## ch-6-3-09 · One round of speculative decoding (timeline)
Point: k cheap draft steps, one verification pass, keep the longest agreeing prefix.
Two lanes over a time axis. Lane "draft (0.5 B)": four short boxes d1 d2 d3 d4 in sequence, each marked "one cheap step", each labelled with an example token (schematic; say so). Lane "target (1.5 B)": one tall wide box "one pass over [last, d1, d2, d3, d4]" starting after d4, with five output ticks (the target's own choice at each position).
Below, the comparison row: five token cells d1..d4 and the target's tokens; d1 and d2 match (green check plus text "match"), d3 does not (cross plus text "differs"); result row "emitted: d1, d2, and the target's token at d3 = 3 tokens from one pass; d4 is dropped".
A second small timeline underneath, plain decoding: three long boxes "one step" "one step" "one step" for the same three tokens, drawn to scale of the pass (draw the spec round shorter only if the draft is cheap: label "c = draft step / target step").
Right box with the formulas: `E = (1 - a^(k+1)) / (1 - a)`, `S = E t_target / (k t_draft + t_verify)`; worked: "a = 0.7, k = 4: E = 2.77; c = 0.3: S = 1.26".
Bottom note: "the caches forget the rejected drafts (both models)" with a small arrow.

## ch-6-3-10 · CHART: cost of one forward pass against the tokens in it
Reads `data/lab-6-3-quant/verify-cost.csv` (cols model, tokens_in_pass, ms).
Log x axis tokens in the pass 1 to 129 (points 1, 2, 3, 5, 9, 17, 33, 65, 129), linear y 0 to 50 ms. Two series: "16-bit target" (solid, circles): 12.49, 13.68, 13.75, 13.85, 13.96, 15.14, 15.63, 22.47, 35.47; "4-bit (NF4) target" (dashed, squares): 8.33, 11.10, 12.28, 15.53, 15.85, 16.22, 21.94, 30.90, 46.15.
Annotations: "16-bit: 9 tokens cost 1.12 x one token (memory-bound: the weights are read once)"; "4-bit: 5 tokens cost 1.86 x one token (the fused one-token kernel is not used for more than one token)"; a shaded region right of about 33 tokens "arithmetic starts to count"; a vertical marker at k + 1 = 5 "k = 4".
Footer: "context 200 tokens, CUDA graph replay, median of 30; RTX 3060; Lab 6.3".

## ch-6-3-11 · CHART: measured speed-up of speculative decoding against k
Reads `data/lab-6-3-quant/spec-decode.csv` (cols target, mode, prompt, k, alpha, accepted_share, tokens_per_round, predicted_tokens_per_round, rounds, plain_ms_per_token, spec_ms_per_token, speedup, predicted_speedup, identical_to_plain, first_difference) and `acceptance-by-position.csv`.
Main panel: x = k (1, 2, 3, 4, 6, 8), y = speed-up against plain decoding of the same target, 0.4 to 1.6, a horizontal line at 1.0 ("break-even"). Series (means over the six prompts, 1.5B 16-bit target): "graph replay, measured" solid circles 0.91, 1.03, 1.05, 1.05, 1.03, 0.93; "graph replay, formula" dashed 1.20, 1.25, 1.21, 1.17, 1.08, 0.95; "eager loop, measured" solid squares 0.68, 0.75, 0.74, 0.73, 0.67, 0.58; "eager loop, formula" dashed 0.98, 0.92, 0.84, 0.78, 0.69, 0.60; "4-bit target, graph, measured" (k = 2, 4 only) triangles 0.74, 0.70. Behind the graph series a light band for the spread over prompts at each k (min to max of `speedup`), e.g. at k = 3 from 0.96 (the story) to 1.24 (the Python function); mark the best single run: 1.535 x (Python function, k = 6, alpha 0.97).
Right small panel: alpha per prompt (mean over k, eager runs): Python function 0.96, long multiplication 0.87, explanation 0.77, list 0.77, translation 0.75, story 0.69, as horizontal bars.
Annotation box: "draft step / target step: c = 0.84 eager (17.66 / 20.93 ms), 0.48 graph (6.53 / 13.53 ms)"; "library generate(assistant_model=...): 0.68 x (5.28 s vs 3.60 s for 128 tokens; other executions differ with CPU load)"; "6 of 84 runs differ from plain decoding: one near-tie, logit gap 0.016".
Footer: "128 new tokens per run, 6 prompts, RTX 3060; Lab 6.3".

## lab-6-3-01 · What you will build
Pipeline of five boxes left to right, each with a badge from Lab 6.3's run: 1 **Quantize by hand** (scale, int8/int4, group sizes; 196 matrices scanned, max/std 5.2 to 102.8; int4 one scale 97 % error, groups of 128 14.6 %) ·
2 **Load 16 / 8 / 4 bits** (3.09 GB / 1.78 GB / 1.21 GB; perplexity 10.884 / 10.962 / 11.855; 7 B in 4 bits 5.85 GB, 8.756) ·
3 **Measure the step** (hand loop 20.50 / 89.64 / 28.88 ms; graph 11.94 / n.a. / 7.75 ms; one matrix: own unpack 12 x slower, fused kernel 1.97 x faster) ·
4 **Outliers in activations** (largest channel 3,646 vs median 0.44; LLM.int8 split 0.59 % error) ·
5 **Speculative decoding by hand** (0.5 B draft, 1.5 B target; alpha about 0.80; 1.05 x best average from graphs, 0.58 to 0.75 x eager; 78 of 84 runs identical to plain greedy).
Under the pipeline a band with the three failure playgrounds: 7a "one scale + one outlier: 98.9 % of weights become 0, 96 % output error", 7b "perplexity 23.7 or 16.2 for the same model: it depends on the window", 7c "GPT-2 as the draft: alpha 0.03, 0.46 x speed".
Footer: "Runs on: an NVIDIA GPU with 12 GB for everything (T4 16 GB without the 7 B cell); CPU runs the by-hand sections with the 0.5 B sibling".
