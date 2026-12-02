# Review 5.2 · Scaling Laws

Answer in writing, in your own words. Hints are below each question; answers are in the Instructor Companion, not here. Questions marked **(lab)** need your Lab 5.2 notebook.

## Questions

**1. Concept.** Explain where the 6 in `C ≈ 6 · N · D` comes from, in three or four sentences, starting from one weight in a matrix product. Then say which two things the rule leaves out that mattered for our small GPT, and for which kind of model it is a good approximation.

> Hint: count the operations of a forward pass per weight per token, then the two products of the backward pass (the gradient for the input and the gradient for the weight). Then look at the lab's table of counted FLOPs against `6N`: what does the output layer cost, and how big is it next to the blocks when `V = 19,040`? (The counter itself charges attention `14 L d T`, not `12`, and ignores the causal mask: it counts what PyTorch reports, not the least work possible.)

**2. Trace.** A model has 2 billion non-embedding parameters and is trained on 40 billion tokens. Compute its training compute with `6 · N · D`, then its tokens per parameter. Is it above or below the Chinchilla ratio, and by what factor? Then repeat for a model with 20 times as many parameters trained with the same compute: how many tokens does it see, and is that more or fewer than the Chinchilla ratio would give?

> Hint: for the second part keep `C` fixed, so `D = C / (6N)`. Chinchilla's ratio is `D / N ≈ 20`; say clearly which of the two models is "overtrained" and which is "undertrained" by that measure.

**3. Trace.** A power law `L = a · N^(−α)` has `α = 0.08`. By what factor does the loss change when `N` doubles, and when `N` grows 100-fold? If a 50-million-parameter model has loss 3.00, predict the loss of a 500-million-parameter model, assuming the same law. Show the arithmetic in log space.

> Hint: `2^(−0.08)` and `100^(−0.08) = 10^(−0.16)`. In log space `log L` falls by `α · log(ratio)`; convert back with the exponential.

**4. Read this diagram.** In the chart of measured loss against `6 · N · D` (`ch-5-2-04`), find the held-back point and the line. Is the point above or below the line, by roughly how much, and what does that say about the sign of the prediction error? Name two reasons from the chapter why the true curve could bend away from a straight line at the large end, and say what the chart does not show about *why* the point is off. Also say which denominator the residual percentages use (the fitted line) and which one the prediction error uses (the measured loss).

> Hint: read the table under the chart; the line was fitted on five points only. Think about what is held fixed on the x-axis (`D`) and which term of `L = E + A/N^α + B/D^β` grows relatively more important when `N` rises and `D` does not.

**5. Design.** You have compute for one 10-billion-parameter-class run and a week to plan it. Describe the sweep you would run first: which sizes, which token budgets, what you fix (and why a fixed learning rate would be a confound), how many seeds, and how you would decide the forecast is good enough to start the big run. Say what you would do if the forecast and the first 2 % of the real run disagreed.

> Hint: use the lab as a template: a ladder of sizes, a separate run per budget with its own schedule, a learning-rate probe per size, a held-back size to test the forecast, and the seed gap as the noise floor. The early divergence of a real run from the forecast is information, not noise, once you know the noise.

**6. Debug (lab).** In failure playground 9a the fitted slope came out *positive* and the forecast was wrong by more than 50 %. Without looking at the code, say which single variable changed together with `N` and why the line "learned" that bigger is worse. Then give the rule that prevents it, and say how you would check an existing sweep for this problem using only its table of runs.

> Hint: look at the `fraction` column the cell prints. Which sizes got the short budget? A table of runs should list `N`, `D`, the learning rate and the seed for every row: what do you look for?

**7. Debug (lab).** In playground 9b the line misses even its own five training sizes, predicts a loss of about 1.34 for the held-back size and a negative loss at 100 times the largest. Explain why a straight line in linear space cannot represent a power law, why it extrapolates so badly, and which end of the data decides its slope. Write the two-line fix.

> Hint: sketch `L = a N^(−α)` on linear axes: it is steep at small `N` and flat at large `N`. A line through it has one slope for the whole range. The fix is `np.log` on both columns and `np.linalg.lstsq`, then `exp` on the prediction.

**8. Design.** A company will serve its model to a very large number of users. Argue, with the `6 · N · D` and `2 · N` per generated token arithmetic, why it might train a model of 8 billion parameters on 15 trillion tokens rather than the Chinchilla-optimal number of tokens. Then name one thing this argument costs them and one limit on how far it can go.

> Hint: training a token costs `6N`, generating a token costs `2N`; write the total as training plus serving and see which term grows with the number of users. For the limit think of the supply of text (Ch 5.2, "data is the constraint") and the shape of `E + A/N^α + B/D^β` when `D` is already large.

## Checkable lab outputs

Compare these with your notebook before you move on (times depend on your machine; losses should agree to a few hundredths, not to the last digit):

- model sizes: `(64, 2)` has `99,968` block weights and `1,335,040` in total; `(128, 4)` is Lab 3.3's model with `793,088` and `3,263,232`; `(320, 8)` has `9,863,680` and `16,039,040`; the weight count equals `V·d + T·d + L·(12d² + 13d) + 2d` for all six
- counted FLOPs per token against `6N`: `(64, 2)` `8,359,936` vs `599,808` (ratio `13.94`); `(320, 8)` `104,714,240` vs `59,182,080` (ratio `1.77`); the formula `6(N + V·d) + 12·L·d·T` is within about 1 % of the counter (the counter's content is `6(12·L·d² + V·d) + 14·L·d·T`)
- full budget `D = 24,576,000` tokens (1,500 steps of 64 windows of 256): validation losses `3.0293`, `2.5593`, `2.5118`, `2.2808`, `2.1577`, and `2.0727` for the held-back `(320, 8)`; the gap between the two seeds is at most `0.0133`
- fit on the five smaller sizes (log-log least squares, `N` = block weights): slope `−0.0836`, R² `0.961`; prediction `2.0136`, measured `2.0727`, error `−2.85 %`
- best learning rate per size from the probe at a quarter of the budget: `2e-3` for every size except `(96, 3)`, which picked `4e-3`
- grid: at equal tokens the biggest size wins each budget; in `5` of `6` matched-compute pairs the smaller model on more tokens has the lower loss (`4` of `6` when its loss is interpolated to the same compute; in `4` pairs it has up to 20 % more compute)
- 9a (confounded sweep): fitted slope `+0.0346`, forecast `3.1697` against `2.0727` measured (`+52.9 %`)
- 9b (linear space): predicts `1.340` for the held-back size and `−64.5` at 100 times the largest
- 9c (three smallest sizes only): errors `−2.26 %`, `−3.75 %`, `−6.45 %` at `2.8x`, `6.0x`, `12.4x` the largest fitted size (first seed, one learning rate for every size: `−0.05 %`, `−1.07 %`, `−3.63 %`)
- the quick setting (laptop CPU): five tiny sizes of `25,408` to `594,816` block weights on `1,024,000` tokens; the shape (negative slope, a forecast within a few percent) should match even though the losses (`4.35` to `3.71`) are much higher
