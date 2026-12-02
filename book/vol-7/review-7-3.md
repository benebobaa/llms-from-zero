# Review 7.3 · Observability and Model Evals

Answer in writing, in your own words. Hints are below each question; answers are in the Instructor Companion, not here. Questions marked **(lab)** need your Lab 7.3 notebook.

## Questions

**1. Concept.** A colleague reports "model A has perplexity 6.8 and model B has perplexity 7.3 on our held-out stories, so A is better". Name the two things that must be true before that sentence means anything, and say what you would compute instead if the two models use different tokenizers.

> Hint: perplexity is `exp` of an average over *tokens*. What is a token for each model? What is the same for both models even when their tokens are not? See part 1 and playground 7b of Lab 6.3.

**2. Trace.** A question has two options. Option X is `" Paris"`, one token with log-probability `-2.0`. Option Y is `" the city of Paris"`, four tokens with log-probabilities `-0.9, -0.8, -0.7, -0.6`. Which option does each of the three rules choose: the sum of log-probabilities, the mean per token, the sum per byte (X has 6 bytes, Y has 18)? Which rule would you trust if the right answers are *not* systematically the shorter ones, and why?

> Hint: add up Y's four numbers first. The three rules need three different divisions; do them one at a time and write the three results next to each other.

**3. Concept.** Explain the bootstrap in four sentences: what is resampled, how many times, what is computed on each resample, and which two numbers form the interval. Then say why a *paired* bootstrap of the difference between two models answers a different (and better) question than two separate intervals.

> Hint: in a paired comparison, which items carry information, and which carry none? Look at the four counts (both right, both wrong, only one right) that your notebook prints.

**4. Read this diagram.** In the chart of measured accuracy with intervals, read the two intervals of the 0.5 B and the 1.5 B model in 16 bits. Do they overlap? Part 4 gives the paired counts for the same two models (8 questions only the 1.5 B gets right, 1 only the 0.5 B): does the paired view separate them? Then read the 1.5 B model in 16 bits and in 4 bits: both accuracies, both intervals, and the paired interval in `compare-fp16-nf4.csv`. For which pair do the intervals and the paired view give different answers, and which of the two is the better evidence there? For the other pair, the paired interval is `[0.0, 0.0]`: why is that not evidence that quantization is free?

> Hint: the width of an interval is set by the number of items; the width of a paired interval is set by the number of items *where the models disagree*. When no item disagrees, a paired interval of width 0 says only that the sample cannot show a difference. What did `accuracy_verdict` say, and what did bits per byte say?

**5. Debug (lab).** Your 4-bit model scores 17.5 points below the 16-bit model on the fact questions. Open `failure-format.csv`. Find the two cells of the table that were compared, say which line of the table shows that the weights are not the cause, and write the corrected comparison.

> Hint: a harness has weights *and* a prompt format. Which of the two differed between the cells that produced the 17.5 points? What do the three formats give for the *same* weights?

**6. Debug (lab).** A GPT trained on 2,000 stories scores well on questions built from those stories. List three numbers from `failure-train-eval.csv` and `contamination.csv` that show the score is inflated, and say what you would have to know about a model you did not train to run the same check.

> Hint: compare the model on stories it trained on and on unseen stories, on both measures (bits per byte and accuracy), and compare with the Vol 3 GPT, which trained on far more data in fewer passes. The overlap check needs a corpus: which one?

**7. Design.** You ship a new quantized build of the serving model every week. Write the regression check that runs on every build: which two measurements, which margins, which verdicts (pass, fail, inconclusive), and what happens in each case. Use your own paired intervals to say how many items the multiple-choice part needs for a margin of 2 points.

> Hint: the lab uses `accuracy_verdict` for the multiple-choice accuracy and `regression_verdict` for bits per byte. For the number of items, the arithmetic at the end of section 5 has two cases. If no item flips (`d = 0`, as for 16-bit against 4-bit here), the formula `n = 1.96² · d / h²` would give 0 items, so use `n = ln 0.025 ÷ ln (1 − m)`, which gives 183 items for `m = 0.02`. Use `n = 1.96² · d / h²` only when `d`, the share of items on which the two builds disagree, is above 0. Say what you do when the verdict is "inconclusive".

**8. Design (lab).** Using `serving-alerts.csv`, write the two alert rules you would put in front of the serving model of Lab 6.2 on this card (one on what the user feels, one that warns earlier), with thresholds, and defend the thresholds with numbers from the table. What does the table say about an alert like "TTFT p95 above five times the idle value"? Lab 6.2's test was a closed loop of at most 64 users: which of the chapter's leading alerts could have fired on it, and which would you only trust after an open-loop test like Ch 7.1's?

> Hint: at which numbers of users does each rule fire? What is the cost of an alert that fires at 8 users, and of one that fires only when most requests are already too slow? Check the chapter's note on what a closed loop with 64 users does to `vllm:num_requests_waiting` and to the cache before you pick the leading metric.

## Checkable lab outputs

Compare these with your notebook before you move on (the timings depend on your machine; the counts, accuracies and bits per byte do not):

- the rebuilt validation array has 573,450 tokens and the Vol 3 GPT's mean loss over its 2,240 windows is `2.0649` nats (Lab 3.3: `2.0653` in bfloat16)
- 2,188 of the 2,659 validation stories have at most 255 GPT-2 tokens, 1,622,879 bytes; the Vol 3 GPT has 387,742 tokens on them, Qwen 378,585
- bits per byte on those stories: Vol 3 GPT `0.7063` [0.7001, 0.7124], Qwen2.5-0.5B `0.6495`, serving model 16-bit `0.5725` [0.5685, 0.5764], NF4 `0.5937` [0.5897, 0.5976]; perplexity per token `7.760`, `6.888`, `5.480`, `5.837`
- the answer positions of the 70 questions are `[13, 18, 18, 21]`; the serving model scores `53`, `65` and `66` of 70 under the sum, per-token and per-byte rules
- accuracy (per byte): Vol 3 GPT `18/30`, 0.5 B `59/70`, 1.5 B 16-bit `66/70` [88.6 %, 98.6 %], NF4 `66/70`; items both right `66`, both wrong `4`, differing `0`
- 16-bit against NF4: accuracy verdict *inconclusive* (upper end of the exact 95 % interval for the net share of items lost `5.1 %`, margin 2 %; `183` items needed with no flips); bits per byte `+0.0212` [+0.0207, +0.0217], verdict *regression* against a margin of 0.01
- n-gram flags at 5, 8 and 13 words: your facts `0, 0, 0` of 40; your story items `28, 5, 0` of 30; 30 planted passages `30, 30, 30`; the same with every 10th word replaced `30, 30, 0`; the index holds `2,720,647`, `3,205,886` and `3,214,546` distinct 5-, 8- and 13-grams
- playground 10a: the overfit GPT `0.8566` bits per byte on its stories and `1.1336` on unseen ones, accuracy `63.0 %` against `46.7 %`; the Vol 3 GPT `0.6926` and `0.7079`, `76.7 %` and `76.3 %`; the overfit model's training stories are `100.0 %` covered by 8-grams of the index against `17.1 %` for unseen ones
- playground 10b: 16-bit on the 40 facts `92.5 %`, `95.0 %`, `77.5 %` for the plain, short and chat formats, NF4 `92.5 %`, `95.0 %`, `75.0 %`; 16-bit chat against NF4 plain `+15.0` points
- playground 10c: the 0.5 B model's interval overlaps the 1.5 B's in `97.3 %`, `94.3 %`, `94.7 %` of draws of 10, 20 and 40 questions; it ties or wins in `35.7 %`, `12.3 %`, `0.7 %`
- serving table: TTFT p95 `38.7` ms at 1 user, `270.6` at 8, `993.4` at 32, `1769.6` at 64 (`20.8 %` of requests over 1 s); the cache used is at most `17.2 %` at 64 users (`11.62` requests of 16,384 tokens fill it)
