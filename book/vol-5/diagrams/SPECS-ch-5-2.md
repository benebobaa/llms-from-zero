# Diagram specs · Chapter 5.2 · Scaling Laws

The illustrator draws only what is written here. Every number below comes from `book/vol-5/ch-5-2.md`, from
Lab 5.2's executed run, or from `data/lab-5-2-scaling/*.csv` (the reference setting, RTX 3060, unless a file name
ends `-quick`). Colours are `var(--cds-*)` tokens only. House style: match `book/vol-1/diagrams/ch-1-1-*.jsx`
(fonts, stroke widths, arrowheads, caption position) and the chapter 5.3 diagrams. A plain-text `aria-label` /
`<title>` on every diagram states its one point. Honesty rule: anything measured is tagged "measured, RTX 3060,
TinyStories GPT"; anything from a paper is tagged "published (paper), not run here". Charts read the named CSV; no number
is typed in that is not in a CSV or in this file. Never colour alone: markers differ in shape as well as colour
(fitted points = filled circles, held-back point = hollow diamond, extrapolation = dashed line).

---

## ch-5-2-01 · Ch 5.2 at a glance (concept map)

Point: a compute budget is split between N and D; loss follows straight lines on log-log axes, and a small sweep forecasts a bigger run.

Left box **"A fixed compute budget C"**, with the sub-line "C ~ 6 N D FLOP". From it two arrows to two boxes in a column, "N: parameters (the model)" and "D: tokens (the data)", with the question between them "bigger model or more tokens?". Right of them, three connected boxes left to right:

1. **"Part 1: where the 6 comes from"** - "2 forward + 2 + 2 backward = 6 FLOP per weight per token".
2. **"Part 2: power laws"** - "L = a N^-alpha; straight on log-log axes; every x2 in N multiplies L by 2^-alpha".
3. **"Part 3: our sweep"** - "6 sizes, one D: fit 5, predict the 6th: error -2.85 %".

Below, two wide boxes: **"Part 4: Chinchilla"** - "grow N and D together; ~20 tokens per parameter (70 B on 1.4 T tokens)"; **"Part 5: limits"** - "predicts loss, not abilities; valid inside the tested range and recipe". A bottom strip "In production: small ladder of runs -> fit -> forecast the big run -> compare early loss with the forecast". A thin return arrow from "In production" to "A fixed compute budget C". No other numbers.

## ch-5-2-02 · Where the 6 comes from

Point: every weight does 2 FLOP in the forward pass and 4 in the backward pass, per token.

Draw one matrix product `y = W x` as a small grid (W as a 3x3 grid of cells, x as a column of 3, y as a column of 3), three times, left to right, one per phase:

1. **Forward**: arrows x -> y through W. Label "y = W x: each weight does 1 multiply + 1 add = 2 FLOP".
2. **Backward, gradient for the input**: arrows from dy back through W^T to dx. Label "dx = W^T dy: each weight again 1 multiply + 1 add = 2 FLOP".
3. **Backward, gradient for the weight**: a column dy times a row x^T producing a grid dW. Label "dW = dy x^T: 1 mul + 1 add (summed over tokens), 2 FLOP".

Under the three panels an equation bar: "2 + 2 + 2 = 6 FLOP per weight per token" and "C ~ 6 N D". A small box at the right, "Ch 1.2: backward ~ 2 x forward", pointing at panels 2 + 3 (a bracket labelled "4 = 2 x 2"). Below, a footnote: "FlopCounterMode in the lab is within 0.7-1.1 % of 6(N + V d) + 12 L d T, but it counts 14 L d T for attention and skips biases, so the match is partly luck. For our small models V d, the output layer, is most of the work (counted / 6N = 13.9 for the 100 k-parameter model, 1.77 for the 9.9 M one; from flop-check.csv)".

## ch-5-2-03 · A power law is a straight line on log-log axes (concept)

Point: the same curve is a bend on linear axes and a straight line with slope -alpha on log-log axes.

Two panels side by side, same curve `L = a N^-alpha` (use alpha = 0.08 for the picture; mark it "illustrative, alpha = 0.08, not measured").

Left panel, axes "N" and "L" linear: a steep fall that flattens. Annotation: "the gains get smaller: x2 in N is a 5 % drop in L" (2^-0.08 = 0.946, label "5.4 %").
Right panel, axes "log N" and "log L" (tick labels at powers of 10 on the N axis): a straight descending line. A slope triangle marked "slope = -alpha". Annotation: "x2 in N multiplies L by 2^-alpha; x10 multiplies it by 10^-alpha". Below both panels the one-line equation chain: "L = a N^-alpha  <=>  log L = log a - alpha log N". Add one dotted extra segment past the right end of the line labelled "extrapolation: trust it only as far as your sweep (and recipe) reaches".

## ch-5-2-04 · Measured: loss against 6ND, the fit and the prediction

Point: five measured sizes lie close to a straight line; the held-back size is 2.9 % above the line the five predicted.

A scatter on log-log axes, data from `sweep.csv` (columns `flops_6nd` on the x axis, `val_loss` on the y axis). x axis label "training compute, 6 N D (FLOP), N = non-embedding parameters, D = 24,576,000 tokens for every point"; a secondary x axis along the top with "N, non-embedding parameters" using `n_blocks` (99,968 ... 9,863,680). y axis "validation loss (nats per token)". Draw:
- five filled circles (the rows with `is_test = 0`), each labelled with its size "(d, L)": (64, 2), (96, 3), (128, 4), (192, 5), (256, 6);
- the least-squares line through those five (slope -0.0836 in N, equivalently in 6ND because D is fixed; intercept from `prediction.csv`: predicted loss 2.0136 at N = 9,863,680), solid over the fitted range and dashed beyond to the held-back x;
- one hollow diamond for the held-back size (320, 8), at val_loss 2.0727; a short vertical bar between it and the line, labelled "prediction 2.0136, measured 2.0727, error -2.85 % (-0.059 nats)";
- a small error band at each point: half the gap between the two seeds (`seed_gap`/2: 0.0060, 0.0035, 0.0066, 0.0034, 0.0001, 0.0022); "max gap between 2 seeds 0.013";
- a text box top right: "fit: L = a N^-alpha, alpha = 0.084, R^2 = 0.96 (log space)". Footnote: "measured, RTX 3060, bf16 autocast, mean of 2 seeds; the (96, 3) point sits 4.2 % below the line (its learning rate was 4e-3, the others 2e-3)". Optional faint ghost curve from `failure-extrapolation.csv`: not drawn.

## ch-5-2-05 · Chinchilla: tokens per parameter of published models (cited numbers only)

Point: the compute-optimal ratio is about 20 tokens per parameter; GPT-3 and Gopher were far below it, and modern small models are far above it.

A horizontal log-scale bar chart (axis "training tokens per parameter", log from 1 to 10,000), one bar per model, sorted by value, with the parameters and tokens written in the label. All from the papers or the chapter text, tag "published, not run here":

| Model | Parameters | Tokens | Tokens per parameter |
| --- | --- | --- | --- |
| Gopher | 280 B | 300 B | 1.07 |
| GPT-3 | 175 B | 300 B | 1.71 |
| Chinchilla | 70 B | 1.4 T | 20 |
| LLaMA 7B | 7 B | 1 T | 143 |
| Llama 3 8B | 8 B | over 15 T | over 1,875 |

A vertical dashed line at 20 labelled "Chinchilla's ratio (~20)". Next to the Chinchilla bar a note "same compute as Gopher (~6 N D = 5.9e23 vs 5.0e23 FLOP, by the 6ND rule)". At the right a small box "why go past 20?": "training: 6 N per token; serving: 2 N per token, paid per request". Footnote: "the ratio is a summary of fits made at 70 M-16 B parameters; extrapolated beyond that".

## ch-5-2-06 · What the lab's grid says: loss against counted FLOPs, six sizes, three budgets

Point: at the same compute the smaller model on more tokens usually wins; the efficient frontier is made of several sizes.

A scatter on log-log axes, data from `grid.csv` (x = `flops_counted`, y = `val_loss`). Six series, one per model size (colour AND marker shape per size, legend with `(d, L)`), each with three points at fraction 0.25, 0.5, 1.0 joined by a thin line (so each series reads as "same model, more tokens"). Mark the cells with `on_frontier = 1` with a ring, and join them with a stepped line "efficient frontier (no cell has a lower loss with less compute)". Annotate two matched-compute pairs from `matched-compute.csv` with a double-headed bracket on the x axis (within 20 %) and an arrow to the winner: "(128, 4) on 24.6 M tokens, loss 2.5185, beats (192, 5) on 12.3 M tokens, loss 2.6876" and the counter-example "(64, 2) on 24.6 M tokens, loss 3.0233, loses to (96, 3) on 12.3 M tokens, loss 2.9480 (too many tokens for 100 k block weights: 245.8 per parameter)". Text box: "5 of 6 matched-compute pairs: the smaller model on more tokens wins". Footnote: "x counts the FLOPs PyTorch's FlopCounterMode reports (not 6 N D; causal mask ignored); one seed (1337); learning rate tuned on the quarter budget only; 28.3 M training tokens in all, so D stays below 1 pass; plus a line: in 4 of the 6 pairs the smaller model has up to 20 % more FLOP; interpolated to equal FLOP it wins 4 of 6; this does NOT reproduce Chinchilla's 20 tokens per parameter".

## lab-5-2-01 · What you will build

Point: a ladder of six model sizes trained on the same data becomes one fitted line and one tested prediction.

A left-to-right pipeline: box "TinyStories, 28.3 M training tokens, V = 19,040 (Lab 3.3's pipeline)" -> box "six GPT sizes (d, L): (64, 2) (96, 3) (128, 4) (192, 5) (256, 6) | held back (320, 8)" -> box "train each: 1,500 steps x 64 x 256 = 24.6 M tokens, 2 seeds, learning rate from a probe" -> box "table: N, D, 6ND, val loss (sweep.csv)". From the table two branches: top "fit log L = b + m log N on the 5 smaller (np.linalg.lstsq)" -> "predict the 6th: 2.0136"; bottom "train the 6th" -> "measured 2.0727". Both meet in a diamond "error -2.85 %". Below the pipeline a strip "also: FLOP count vs 6ND | token-budget grid (3 budgets x 6 sizes) | 3 failure playgrounds: confounded sweep, linear-space fit, extrapolating too far". A small side note "quick setting: 5 tiny sizes, laptop CPU".
