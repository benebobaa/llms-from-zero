# Review 6.3 · Quantization and Speculative Decoding

Answer in writing, in your own words. Hints are below each question; answers are in the Instructor Companion, not here. Questions marked **(lab)** need your Lab 6.3 notebook.

## Questions

**1. Concept.** Explain why decode gets faster when the weights are stored in fewer bits, and why it does *not* get faster when the same weights are stored in 4 bits but expanded to 16 bits in memory before every multiplication. Use the ceiling formula of Ch 6.1.

> Hint: count the bytes read and the bytes written for one weight matrix in each case. Which of the three rows of the part 6 table matches which case?

**2. Trace.** Quantize the weights `0.40, −0.10, 0.05, −0.35` to symmetric int4 with one scale for all four, then with two groups of two. Give the scale(s), the integers, the dequantized values, the largest error and the mean error in each case. Which is better by each measure, and by how much?

> Hint: `s = max |w| ÷ 7`, `q = round(w ÷ s)`, `ŵ = q × s`. With groups, each group has its own maximum. Compare with the eight-number table in the chapter. Look at both columns: here one measure shows no difference and the other halves.

**3. Concept.** Define perplexity and explain, in two sentences each, why (a) a model's perplexity on a text it has probably seen in training does not tell you how good it is on new text, and (b) a 4-bit model's perplexity can be compared with a 16-bit model's only if three things are the same. Name them.

> Hint: perplexity is `exp` of an average over *tokens*. What could differ in the text, the way it is cut up, and the model's input? Look at failure playground 7b.

**4. Read this diagram.** In the chart of measured speed-up against `k`, find the range of `k` where the graph-replay curve is highest (`k` = 3 and 4 are equal to two decimals) and its height, and the height of the eager curve there. Read off where the formula's graph-mode curve peaks and its height. What do the two gaps (graph against formula, eager against graph) tell you about what the formula leaves out and about what limits the eager loop?

> Hint: compare the gaps with the cost ratio `c` of each mode in the chapter (0.84 eager, 0.48 graph). Which assumption of `S ≈ E ÷ (c·k + 1)` fails in each mode?

**5. Debug (lab).** Your 8-bit model produces the same perplexity as the 16-bit one to within 1 %, but your hand loop decodes at about a quarter of the speed. Use the profiler's three numbers (kernels launched, GPU busy time, Python issue time) to say what is wrong, what is *not* wrong, and why a CUDA graph cannot rescue this particular format.

> Hint: compare the 8-bit and 16-bit rows of `decode-profile.csv`. Which number grew most? What does a graph need that a layer which decides at run time which columns are outliers cannot give?

**6. Debug (lab).** In failure playground 7c the speculative run has no error and an acceptance rate of 0.03. Find the line that first crashed, explain what the "fix" did to the ids the draft saw, and predict the speed-up from the formula using `α = 0.03`, `k = 4` and the draft cost ratio of a GPT-2 step against a target step. Compare with the measured 0.46.

> Hint: `E = (1 − α^(k+1)) ÷ (1 − α)`; a round then costs `k` draft steps and one verification. The measured plain step and speculative step times are in `spec-failure.csv`.

**7. Design.** You must serve the 7 B model on the 12 GB card with room for the KV cache of 8 users at 2,048 tokens each. The 7 B model has 28 layers, 4 key-value heads and a head size of 128. Compute the cache in 16 bits, check it against the 4-bit weights of the lab, and say what you would change if the card had 8 GB instead.

> Hint: bytes per token are `2 × layers × kv_heads × head_dim × bytes` (Ch 6.1); the lab's `formats.csv` has the 4-bit weight bytes and the peak while scoring. Options for 8 GB include a shorter context, fewer users, an 8-bit cache and a smaller model.

**8. Design (lab).** A team wants to add speculative decoding to a service that already runs the 1.5 B model in 4 bits, to cut latency. Using your own tables (the cost of a one-pass over `n` tokens for the 4-bit model, the step costs and the speed-ups of the 4-bit target), advise them: what do you expect, why, and what is the cheapest experiment that would change your mind?

> Hint: look at `verify-cost.csv` for the 4-bit rows and at the NF4 rows of `spec-decode.csv`. Which assumption of the formula does a 4-bit verification pass break? What would the draft's cost ratio have to be, or the verification pass, for the speed-up to exceed 1?

## Checkable lab outputs

Compare these with your notebook before you move on (the timings depend on your GPU and CPU; the bytes, errors, perplexities, acceptance rates and token counts do not):

- the eight-number example: int4 with one scale has scale `0.2286`, integers `1, −1, 0, 1, 0, 1, −1, 7` and largest error `0.109`; with groups of 4 the scales are `0.0443` and `0.2286` and the largest error `0.080`
- the scan of the 196 linear weight matrices: `max/std` smallest `5.2`, median `15.4`, largest `102.8`
- int4 per-tensor on the largest-ratio matrix: output error about `97 %`; int4 with groups of 128: about `14.6 %`
- perplexity on 65,472 tokens of WikiText-2: 16-bit `10.884`, 8-bit `10.962`, NF4 `11.855`, 7 B NF4 `8.756`; fake int4 with groups of 128 `13.052`
- weights in memory: 16-bit `3,087,429,632` bytes, 8-bit `1,784,401,920`, NF4 `1,214,085,120`, 7 B NF4 `5,853,116,416`; the 7 B model in 16 bits raises `OutOfMemoryError`
- the fused 4-bit kernel is faster than the 16-bit matrix-vector product and your own unpack-then-multiply is much slower than both
- speculative sampling rule on the five-token example: largest gap from `p` about `0.0003`; acceptance chance `0.650`
- greedy speculative decoding of six prompts at `k = 4`, graph mode: `α` about `0.80` and `3.44` tokens per round; 6 of 84 runs differ from plain decoding, all at one near-tie with a logit gap of `0.016`
- the GPT-2 draft of 7c: acceptance rate about `0.03`, about `1.03` tokens per round, speed-up below 1
