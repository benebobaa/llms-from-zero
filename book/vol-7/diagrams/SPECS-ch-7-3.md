# Diagram specs: Ch 7.3 and Lab 7.3

The illustrator draws only what is written here. Every number comes from `book/vol-7/ch-7-3.md`, `lab-7-3.md` or `data/lab-7-3-evals/*.csv`
(executed on the RTX 3060 of the `ai` VM, 2026-11-30; models Qwen2.5-1.5B-Instruct rev `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` in float16 and NF4,
Qwen2.5-0.5B-Instruct rev `7ae557604adf67be50417f59c2c2f167def9a775`, the Vol 3 GPT checkpoint of Lab 3.3 (step 8,000); PyTorch 2.15.0+cu132,
transformers 5.24.1, bitsandbytes 0.50.2) and from `data/lab-6-2-batching/*.csv` (vLLM 0.34.0, same card).
House style as `book/vol-6/diagrams/SPECS-ch-6-3.md` and `book/vol-6/diagrams/kit.jsx`: one `<svg viewBox="0 0 760 H">`, `var(--cds-*)` colours only, series told apart by
tone, marker, dash and direct labels (never colour alone), a plain-text `aria-label` / `<title>` stating each diagram's one point. Chart diagrams read a `*.props.json`
generated from the CSV by `data/make-props.py` (never typed by hand). Intervals are 95 % percentile-bootstrap intervals (10,000 resamples, seed 0): draw them as
horizontal or vertical whiskers with end caps and label what they are. Measured values solid; arithmetic or policy (thresholds) dashed and labelled "policy" or "arithmetic".

Fixed numbers: 70 questions = 40 facts (`F`) + 30 story openings (`S`); 2,188 held-out stories, 1,622,879 bytes; Qwen tokens 378,585 (4.29 bytes/token); Vol 3 GPT tokens 387,742 (4.18 bytes/token);
bootstrap: 10,000 resamples; chance on four options = 25 %.

## ch-7-3-01 · Ch 7.3 at a glance (concept map)
Point: a model's quality is measured on held-out data, with a fair comparison and an error bar; the server's health is measured separately; both feed one decision.
Left column "The model" with four boxes stacked, each tagged with its part: "held-out perplexity and bits per byte (part 1)", "multiple choice by log-likelihood (part 2)", "bootstrap intervals (part 3)", "paired comparison and regression check (part 4)"; a fifth box below, drawn with a dashed border, "contamination: was the test in the training data? (part 5)", with an arrow up into the first two boxes.
Right column "The server" with two boxes: "TTFT, TPOT, errors: what the user feels (part 6)" and "waiting requests, cache usage, preemptions: what warns you (part 6)".
Centre-right a diamond "ship or stop?" fed by both columns. Under it three outcomes in a row: "pass", "inconclusive: measure more", "regression: stop".
Measured strip along the bottom, one line each: "4-bit vs 16-bit: +0.0212 bits per byte [+0.0207, +0.0217]; 66 of 70 questions both, 0 differ"; "TTFT p95 1,769.6 ms at 64 users, 993.4 ms at 32; cache 17.2 % used at 64 users".
Tags "part 1 ... part 6" pointing to the chapter sections.

## ch-7-3-02 · The eval harness (flow)
Point: an evaluation is a fixed pipeline whose every stage can be wrong in a different way.
Left to right, five boxes joined by arrows: (1) "Held-out data" (sub-label: "validation stories, never trained on; 2,188 stories, 1,622,879 bytes") -> (2) "Prompt format" (sub-label "one format for every variant") -> (3) "Model variant" (sub-label "16-bit, 4-bit, new version") -> (4) "Scoring rule" (sub-label "NLL / bytes; or log-likelihood of each option") -> (5) "Number + interval" (sub-label "bootstrap, 10,000 resamples") -> a final box "Verdict" with three small tags "pass / inconclusive / regression" and the note "margin chosen before the run".
Under each of the first five boxes a red-toned "how it fails" line with an icon-free text label (use a distinct dashed outline, not colour alone): (1) "trained on it: inflated score (playground 10a)"; (2) "different format: fake difference (10b)"; (3) "different tokenizer: compare bits per byte, not per token"; (4) "length bias: sum vs per byte"; (5) "too few items: overlapping intervals (10c)".
A thin feedback arrow from "Verdict" back to "Model variant" labelled "next build".
Footer: "Lab 7.3 notebook: sections 2 to 5".

## ch-7-3-03 · Log-likelihood scoring of options
Point: one forward pass per option; the model's answer is the option with the best length-normalised sum of log-probabilities.
Top: a prompt box "Question: Which of these animals is not a mammal?\nAnswer:" (real item F19 text; its options are "a shark", "a whale", "a bat", "a dolphin").
Middle: four rows, one per option, each a short token strip (schematic: option tokens drawn as boxes, count not exact; label "schematic"): "prompt + ` a shark`", "prompt + ` a whale`", ... Under each token box a small log-probability number written as "log p" (placeholder symbol, no invented values). To the right of each row three computed columns headed "sum", "per token = sum / tokens", "per byte = sum / bytes".
Right: an arrow from the three columns into "argmax = the model's answer".
Bottom panel, a worked example from stated inputs (label "illustration, made-up log-probabilities"): "A: 2 tokens at -1.5 each, sum -3.0, mean -1.5. B: 6 tokens at -0.8 each, sum -4.8, mean -0.8. Sum picks A. Mean picks B."
Measured strip: "same model, same 70 questions: sum 53 right (75.7 %), per token 65 (92.9 %), per byte 66 (94.3 %)".

## ch-7-3-04 · The bootstrap picture
Point: redraw the sample from itself many times; the spread of the results is the error bar.
Left: a row of 70 small squares (the 70 results: 66 filled "right", 4 hollow "wrong"; real counts for Qwen2.5-1.5B fp16). Arrow labelled "draw 70 with replacement" to three resampled rows of 70 squares (schematic, with the counts of filled squares written beside them as "e.g. 68 / 64 / 67"; label these "illustrative resamples").
Right: a histogram of 10,000 resampled accuracies (schematic bell shape on an axis from 85 % to 100 %, skewed to the left because the accuracy is near the ceiling); two vertical dashed lines at the 2.5th and 97.5th percentiles labelled "88.6 %" and "98.6 %" and the point estimate "94.3 %". Caption in the plot: "the 95 % interval [88.6 %, 98.6 %]".
Bottom strip: "formula 1.96 x sqrt(p (1 - p) / n) = +-5.4 points; bootstrap: -5.7 / +4.3 points (lopsided near the ceiling)".

## ch-7-3-05 · CHART: accuracy of four models with 95 % intervals
Reads `data/lab-7-3-evals/mc-accuracy.csv` (cols model, format, block, normalisation, items, correct, accuracy, ci_lo, ci_hi); use rows with format = plain, normalisation = byte, block = all (and block = S for the Vol 3 GPT).
Horizontal dot-and-whisker chart, x axis accuracy 0 to 100 %, one row per model: "Vol 3 GPT (30 story questions)" 60.0 % [43.3, 76.7]; "Qwen2.5-0.5B-Instruct 16-bit" 84.3 % [75.7, 92.9]; "Qwen2.5-1.5B-Instruct 16-bit" 94.3 % [88.6, 98.6]; "Qwen2.5-1.5B-Instruct 4-bit NF4" 94.3 % [88.6, 98.6]. Dashed vertical line at 25 % "chance (four options)". The two Qwen-1.5B rows drawn with different markers (filled circle, hollow circle) because they overlap exactly; a note "16-bit and 4-bit: the same 66 of 70, no item differs".
Right margin: n labels "n = 30", "n = 70", "n = 70", "n = 70".
Footer: "70 questions written for the book; per-byte rule; bootstrap 10,000 resamples; RTX 3060; Lab 7.3".

## ch-7-3-06 · The regression check
Point: a rule fixed in advance turns an interval into one of three verdicts.
Top: two boxes "baseline build" and "candidate build" feeding "same items, same format, same decoding, paired by item (or by story)".
Middle: a horizontal axis for the difference "candidate - baseline" (bits per byte, lower is better; accuracy, higher is better; draw the bits-per-byte version), with the margin drawn as a shaded band from 0 to +0.01 ("margin m = 0.01 bits per byte, chosen before the run").
Three example intervals drawn as whiskers on three rows, each with its verdict at the right: row 1 entirely inside the band -> "pass: a loss larger than m is ruled out"; row 2 straddling the band's end -> "inconclusive: measure more"; row 3 entirely beyond the band -> "regression: stop".
Mark the measured case as a fourth, highlighted row: "4-bit vs 16-bit on 2,188 stories: +0.0212 [+0.0207, +0.0217] -> regression (margin 0.01)". Next to it a second highlighted row for questions: "0 of 70 items differ: interval width 0 (degenerate); upper end of the exact 95 % interval for items lost 5.1 % > 2 % margin -> inconclusive". The three generic rows are labelled "illustration".
Footer: "paired bootstrap over stories (or items); Lab 7.3 section 5".

## ch-7-3-07 · An n-gram overlap check
Point: look up every n-word window of the test item in a set of hashes of the training text.
Left: a test item sentence "Tom had a red ball. He threw it high into the sky. The ball came down and got stuck in a tree. Tom asked his dad to help him get it back." (real S item 1) with sliding 5-word windows drawn as brackets under the words (first three windows labelled).
Middle: a box "hash set of the training text: 20,000 TinyStories stories, 2,720,647 distinct 5-grams, 3,205,886 distinct 8-grams, 3,214,546 distinct 13-grams". Arrows from each window to the box labelled "hit / no hit".
Right: a small table "flagged items (at least one hit)": rows "your 40 facts: 0 / 0 / 0", "your 30 story items: 28 / 5 / 0", "30 passages copied from the corpus: 30 / 30 / 30", "same, every 10th word replaced: 30 / 30 / 0" with columns n = 5, 8, 13 (counts of items flagged out of the group size).
Bottom note: "can prove a leak, cannot prove its absence: a reworded copy escapes the longer windows".

## ch-7-3-08 · CHART: time to first token and cache use against users
Reads `data/lab-7-3-evals/serving-alerts.csv` (cols users, requests, ttft_p50_ms, ttft_p95_ms, share_ttft_over_1s, tpot_p95_ms, kv_used_at_most, fires_slo_1s, fires_5x_idle).
Left panel: lines of TTFT p50 (solid) and p95 (solid, different marker) against users 1, 2, 4, 8, 16, 32, 64 (log x). y axis ms 0 to 1,800. Dashed horizontal line at 1,000 ms labelled "policy: p95 under 1 s" and a second dashed line at 193.5 ms (5 x the idle p95 of 38.7 ms) labelled "policy: 5 x idle". Label the points: p95 38.7 at 1 user, 270.6 at 8, 993.4 at 32, 1,769.6 at 64; annotation at 32 users: "6.6 ms under the line; no alert", at 64: "20.8 % of requests over 1 s: alert fires".
Right panel: bars of cache used (arithmetic, hatched) per users: 0.3, 0.5, 1.1, 2.2, 4.3, 8.6, 17.2 % with a dashed line at 90 % "policy: memory alert" and the note "never reached: 64 users x 512 tokens = 32,768 of 190,464 tokens; the same cache holds 11.62 requests of 16,384 tokens".
Footer: "vLLM 0.34.0, 256 prompt + 256 output tokens per request, RTX 3060; Lab 6.2 files re-read by Lab 7.3 section 7".

## lab-7-3-01 · What you will build
Point: one harness, three models, five measurements.
Left, three model boxes stacked: "Vol 3 GPT (3.3 M weights)", "Qwen2.5-0.5B-Instruct 16-bit", "Qwen2.5-1.5B-Instruct 16-bit and 4-bit NF4".
Centre, a box "harness (notebooks/src/lab-7-3-evals.py)" containing five labelled compartments: "bits per byte on 2,188 held-out stories", "70 questions by log-likelihood", "bootstrap intervals + paired regression check", "n-gram contamination check", "alert thresholds from Lab 6.2".
Right, the files it writes in `data/lab-7-3-evals/`: `perplexity.csv`, `mc-accuracy.csv`, `mc-per-item.csv`, `compare-fp16-nf4.csv`, `contamination.csv`, `serving-alerts.csv`, `failure-*.csv`, `items.csv`.
Below, a dashed strip "failure playgrounds: 10a trained on the test, 10b different prompt format, 10c too few items".
Inputs drawn at the top: "TinyStories (Lab 3.3 split)", "Vol 3 checkpoint", "Lab 6.2 CSV files".
