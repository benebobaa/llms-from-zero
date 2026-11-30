# Diagram specs · Chapter 1.3 · Layers and PyTorch

The illustrator draws only what is written here. Every number below comes from `book/vol-1/ch-1-3.md`,
from Lab 1.3's executed run, or from `data/lab-1-3-layers/*.csv`. Colours are `var(--cds-*)` tokens only.
House style: match `ch-1-1-*.jsx` (same fonts, stroke widths, arrowheads, caption position). Point
markers everywhere: **class 1 = filled circle, class 0 = hollow square** (as in `neuron.jsx`), never
colour alone. A plain-text `aria-label` / `<title>` on every diagram states its one point.

Fixed data used by several diagrams:

- `XOR_LIKE` points (x1, x2, class): (2,2,1) (2,8,0) (8,2,0) (8,8,1) (1,1,1) (1,9,0) (9,1,0) (9,9,1).
- Hand-set 2-2-1 network: `W1 = [[-1, 1], [1, -1]]` (column 1 = hidden 1, column 2 = hidden 2), `b1 = [-3, -3]`,
  `W2 = [[-2], [-2]]`, `b2 = [3]`. So `z1 = -x1 + x2 - 3`, `z2 = x1 - x2 - 3`, `z_out = -2 h1 - 2 h2 + 3`.

---

## ch-1-3-01 · Ch 1.3 at a glance (concept map)

Point: one neuron draws one line; layers plus a nonlinearity draw regions; PyTorch makes it fast and automatic.

Left to right, five boxes joined by arrows, each with a one-line label and a "part N" tag:

1. **One neuron = one straight line** (`w1·x1 + w2·x2 + b = 0`; Lab 1.1: loss stuck at `0.6931` on `XOR_LIKE`) — tag "problem".
2. **Hidden layer + ReLU = several lines combined** (2 lines, 2 hidden neurons, 1 output; 8/8 correct, loss `0.0367`) — tag "part 1".
3. **Why the activation is essential** (two linear layers collapse to one: `W_eff = W1·W2`; loss stays `0.6931`) — tag "part 2". Draw a small crossed-out arrow "linear → linear = linear" beside it.
4. **A layer is a matrix multiply** (`Z = X W + b`, `[batch, inputs] @ [inputs, hidden]`; params `(inputs + 1) · hidden`) and **activation slopes** (sigmoid max 0.25, tanh 1.00, ReLU 1) — tags "part 3", "part 4".
5. **PyTorch: tensors, autograd, `nn.Module`, five-line loop** (Ch 1.2's `Value` becomes `torch.tensor(..., requires_grad=True)`) — tag "part 5".

Below the row, a thin band "In production": `d_model → 4·d_model → d_model` inside every transformer layer (Vol 3).
A dashed back-arrow from box 5 to Ch 1.2 labelled "same `.backward()`, same 'gradients add'". No other numbers.

## ch-1-3-02 · Two hidden lines carve out the XOR-like corners

Point: two lines slice off the two class-0 corners and leave the diagonal band for class 1.

One square plot, x1 horizontal, x2 vertical, both axes 0 to 10, ticks at 0, 2, 4, 6, 8, 10, axis labels `x1` and `x2`.

- Plot the eight points with the two markers above, each with a small `(x1, x2)` label.
- Draw **line 1**: `x2 - x1 = 3` (from (0,3) to (7,10)), labelled "hidden 1: z1 = -x1 + x2 - 3 = 0". Shade the half-plane `z1 > 0` (upper-left of the line) lightly and write "h1 fires" in it; it contains (1,9) and (2,8).
- Draw **line 2**: `x1 - x2 = 3` (from (3,0) to (10,7)), labelled "hidden 2: z2 = x1 - x2 - 3 = 0". Shade `z2 > 0` (lower-right) lightly and write "h2 fires"; it contains (8,2) and (9,1).
- The unshaded diagonal band between the lines is labelled "class 1 region: h1 = h2 = 0, z_out = +3". It contains (1,1), (2,2), (8,8), (9,9).
- The two shaded corners are labelled "class 0: z_out = -3 or -7". No other numbers.

## ch-1-3-03 · The 2-2-1 network with hand-set weights, worked on (2, 8)

Point: every number in the forward pass of one point, edge by edge.

Draw the network left to right: input column (`x1`, `x2`), hidden column (`h1`, `h2`), output column (`p`). All edges labelled with their weights; each hidden and output node shows its bias.

| Edge / node | Value |
| --- | --- |
| x1 → h1 | -1 |
| x2 → h1 | +1 |
| x1 → h2 | +1 |
| x2 → h2 | -1 |
| bias of h1, h2 | -3, -3 |
| h1 → out, h2 → out | -2, -2 |
| bias of out | +3 |

Below each node, a second line in a different style (the "worked on (2, 8)" trace), left to right:

- inputs `x1 = 2`, `x2 = 8`
- `z1 = (-1)(2) + (1)(8) - 3 = +3`, `h1 = ReLU(3) = 3`
- `z2 = (1)(2) + (-1)(8) - 3 = -9`, `h2 = ReLU(-9) = 0`
- `z_out = (-2)(3) + (-2)(0) + 3 = -3`, `p = σ(-3) = 0.0474`, "predict 0, true label 0: correct"

Draw the h2 node and its outgoing edge faded (value 0, no signal passes). Show the shape strip above the diagram: `[1, 2] → [1, 2] → [1, 1]` (one point) with a note "all 8 points at once: `[8, 2] → [8, 2] → [8, 1]`".

## ch-1-3-04 · Two linear layers collapse into one; ReLU stops the collapse

Point: without a nonlinearity, depth multiplies out to a single layer.

Two stacked rows.

**Top row, "no activation":** `x [1,2]` → `W1, b1` → `h` → `W2, b2` → `z_out`, with a bracket underneath joining them into one box "`W_eff = W1·W2`, `b_eff = b1·W2 + b2`" and an equals sign to a single `x → z_out` arrow. Under it, the worked example from the chapter:

- `W1 = [[2, 0], [-1, 3]]`, `b1 = [1, -2]`, `W2 = [[1], [2]]`, `b2 = [0.5]`
- `W_eff = [[2], [5]]`, `b_eff = -2.5`
- for `x = [3, 1]`: two layers give `h = [6, 1]`, `z_out = 8.5`; the collapsed neuron gives `3(2) + 1(5) - 2.5 = 8.5`

Add a second, smaller line for the hand-set XOR weights without ReLU: `W_eff = [0, 0]`, `b_eff = 15`, "the network outputs 15 for every point"; and "Lab 1.3 8a: loss stuck at 0.6931".

**Bottom row, "with ReLU":** same chain with a small hinge icon (a ReLU curve: flat at 0 for z < 0, then a line of slope 1) between the two layers, and the bracket crossed out with the text "cannot be rewritten as `x` times one matrix". Show the one-dimensional picture: a straight line on the left (no ReLU) and a bent line with one crease at 0 on the right (ReLU).

## ch-1-3-05 · A layer as a matrix multiply, with tensor shapes

Point: one matmul runs every neuron on every example at once; track the shapes.

Two aligned panels, each a left-to-right chain of boxes whose widths are proportional to the dimension labels and whose arrows carry the operation.

**Panel A, XOR (batch of all 8 points):**
`X [8, 2]` → `@ W [2, 2]` → `X@W [8, 2]` → `+ b [2]` (broadcast over rows, drawn as the bias row repeated down) → `ReLU → H [8, 2]` → `@ W2 [2, 1]` → `+ b2 [1]` → `logits [8, 1]`.
Footnote: "`nn.Linear` stores `weight` as `[out, in]`: `fc1.weight [2, 2]`, `fc2.weight [1, 2]`; it computes `x @ weight.T + bias`."

**Panel B, one GPT-2 small MLP block (symbolic batch):**
`X [batch, seq, 768]` → `@ W [768, 3072]` → `[batch, seq, 3072]` → `GELU` → `@ W [3072, 768]` → `[batch, seq, 768]`.
Under the two matmul arrows, parameter counts: `(768 + 1) × 3072 = 2,362,368` and `(3072 + 1) × 768 = 2,360,064`; total `4,722,432`.
Under panel A: parameter counts `(2 + 1) × 2 = 6`, `(2 + 1) × 1 = 3`, total `9`.
Highlight the shared inner dimension at every `@` (2 with 2; 768 with 768; 3072 with 3072) in the accent colour.

Also draw the parameter-count table as a strip at the bottom with these four rows:

| Network | Layer 1 | Layer 2 | Total |
| --- | --- | --- | --- |
| `2 → 2 → 1` (XOR) | 6 | 3 | 9 |
| `2 → 32 → 1` (spirals) | 96 | 33 | 129 |
| `512 → 2048 → 512` (benchmark) | 1,050,624 | 1,049,088 | 2,099,712 |
| `768 → 3072 → 768` (GPT-2 small MLP) | 2,362,368 | 2,360,064 | 4,722,432 |

## ch-1-3-06 · Sigmoid, tanh and ReLU side by side with their slopes

Point: sigmoid and tanh flatten (their slope vanishes) at large |z|; ReLU keeps slope 1 on the right but is exactly 0 on the left.

A 2 × 3 grid of small plots, one column per activation (sigmoid, tanh, ReLU), z axis from -6 to +6 in every plot. Top row: `f(z)`. Bottom row: `f'(z)`, drawn as a curve (a step for ReLU, with the value at 0 marked "0 by convention"). Curves are drawn from the formulas `1/(1+e^-z)`, `tanh z`, `max(0, z)`, so no data file is needed.

- Sigmoid: range `(0, 1)`; slope peaks at `0.25` at `z = 0`; mark the peak with a dot and the label "max slope 0.25".
- tanh: range `(-1, 1)`; slope peaks at `1.00` at `z = 0`; label "max slope 1.00".
- ReLU: range `[0, ∞)`; slope `0` for `z < 0`, `1` for `z > 0`; label "slope 1 for all z > 0, 0 for z < 0".

Mark the five z values `-4, -2, 0, +2, +4` on every slope plot with dots and print this table under the grid (all four-digit values as in the chapter):

| `z` | `σ'(z)` | `tanh'(z)` | `ReLU'(z)` |
| --- | --- | --- | --- |
| -4 | 0.0177 | 0.0013 | 0 |
| -2 | 0.1050 | 0.0707 | 0 |
| 0 | 0.2500 | 1.0000 | 0 (convention) |
| +2 | 0.1050 | 0.0707 | 1 |
| +4 | 0.0177 | 0.0013 | 1 |

A small callout under the sigmoid column: "10 layers at best slope: 0.25^10 = 1 / 1,048,576". Shade the regions `|z| ≥ 4` on the sigmoid and tanh slope plots and label them "saturated". Shade `z < 0` on the ReLU slope plot and label it "dead if every example lands here".

## ch-1-3-07 · Hidden width versus accuracy and loss on the spirals

Point: more hidden units give more bends, so accuracy rises and loss falls with width.

Reads `data/lab-1-3-layers/hidden-size.csv` (columns `hidden,params,accuracy,loss`; the five rows are real run output). Do not retype the numbers: read the CSV at build time.

Two panels sharing the x axis (hidden units on a log base-2 axis with ticks at 1, 2, 4, 8, 32):

- Left: **train accuracy** (percent, y from 45 to 105, a dashed reference line at 50 % labelled "chance"). The CSV holds fractions (0.59, 0.76, 0.9625, 0.9875, 1.0); print them as `59.0 %`, `76.0 %`, `96.2 %`, `98.8 %`, `100.0 %`, the same strings as the chapter's table.
- Right: **final loss** (y linear from 0 to 0.6, a dashed reference line at `log 2 = 0.6931` is off-scale so draw an arrow at the top "coin flip = 0.6931"). Points labelled `0.5829`, `0.4106`, `0.0855`, `0.0246`, `0.0005`.

Beneath each x tick print the parameter count from the CSV (`5, 9, 17, 33, 129`) on a second tick line labelled "parameters". Annotate the first point "one straight cut" and the last "traces both arms". Caption note in small text: "Adam, lr 0.03, 2000 steps, seed 5, 400 points; train accuracy only."

## explorer: mlp.jsx · A 2-2-1 network on the eight XOR-like points

Modelled on `book/vol-1/explorers/neuron.jsx` (same layout, class names `explorer-controls`, `explorer-control`, `explorer-inspector`, `explorer-metric`, `explorer-reset`, same SVG viewBox and padding, same `var(--cds-*)` colours; server-rendered then hydrated). Data and start values live in `mlp.props.json`.

**State (9 numbers + 2 booleans + 1 selection).** Hidden unit 1: `w11`, `w21`, `b1`. Hidden unit 2: `w12`, `w22`, `b2`. Output unit: `v1`, `v2`, `c`. Start (and reset) at the hand-set weights:

| Unit | weight on `x1` / `h1` | weight on `x2` / `h2` | bias |
| --- | --- | --- | --- |
| hidden 1 | `w11 = -1` | `w21 = +1` | `b1 = -3` |
| hidden 2 | `w12 = +1` | `w22 = -1` | `b2 = -3` |
| output | `v1 = -2` | `v2 = -2` | `c = +3` |

Booleans `showLine1`, `showLine2`, both start `true`.

**Maths (evaluate exactly as the lab does).** For a point `(x1, x2)`: `z1 = w11·x1 + w21·x2 + b1`, `h1 = max(0, z1)`, `z2 = w12·x1 + w22·x2 + b2`, `h2 = max(0, z2)`, `z_out = v1·h1 + v2·h2 + c`, `p = sigmoid(z_out)`, predict class 1 iff `z_out > 0`. (Same convention as `neuron.jsx`: `p > 0.5` is class 1.)

**Plot.** Square plot of the input plane, x1 horizontal and x2 vertical, both 0 to 10, ticks every 2, axis labels `x1`, `x2`.

- **Shaded output regions.** Shade the part of the square where the network predicts class 1 with `var(--cds-chart-reference-tint)` and the class-0 part with `var(--cds-bg-primary)`, and draw the output boundary `z_out = 0` as a solid line (it is bent, with creases where it crosses the hidden lines). Compute it exactly, no pixel grid: split the square into the up to four cells given by the signs of `z1` and `z2` (clip with `clipHalfPlane` from `neuron.jsx`, once per hidden line, in both senses); inside each cell `z_out` is a linear function of `(x1, x2)`, so clip each cell again with `z_out > 0` (class 1) and `z_out <= 0` (class 0). Handle degenerate cases (all weights zero, a line missing the square, a vertical or horizontal line) without dividing by zero.
- **Hidden lines.** When `showLine1` is on, draw `w11·x1 + w21·x2 + b1 = 0` clipped to the square as a dashed line, labelled "h1" at its end, with a small perpendicular tick pointing toward the side where `h1 > 0`. Same for `showLine2` with label "h2". Use two distinct categorical colours, matched to the two slider groups' headings. Lines that miss the square are simply not drawn and the toggle shows "(off-screen)".
- **Points.** The eight points: class 1 (passed) is a filled circle, class 0 (failed) a hollow square, as in `neuron.jsx`. A wrongly classified point gets an extra outer ring in the error colour so a miss is visible without colour alone. Points are clickable and keyboard-focusable (`role="button"`, `aria-pressed`); the selected point gets a halo and feeds the inspector.
- **Legend:** filled circle "class 1 (passed)", hollow square "class 0 (failed)", tinted swatch "predicted class 1".

**Readout.** `correct: k/8` in an `aria-live="polite"` metric (`k` is the number of points whose prediction equals the label). At the hand-set weights it shows `correct: 8/8`. Also show the mean binary cross-entropy `loss` next to it; at the hand-set weights it is `0.0367` (the value Lab 1.3 prints). Compute the loss in the stable form `max(z,0) - z·y + log(1 + e^-|z|)`.

**Controls.**

- Nine range sliders in three labelled groups, in this order: **Hidden unit 1** (`w11`, `w21`, `b1`), **Hidden unit 2** (`w12`, `w22`, `b2`), **Output unit** (`v1`, `v2`, `c`). Each slider has a label, an `<output>` showing the value to one decimal, `type="range"`, step `0.1`, weights from `-6` to `6`, biases (`b1`, `b2`, `c`) from `-15` to `15`. All start values above lie inside these ranges.
- Two toggles (checkboxes): "Show hidden line 1", "Show hidden line 2".
- A heading click or focus on a group highlights that unit's line (thicker stroke) so the reader can see which line a slider moves; the output group highlights the output boundary.
- A **Reset** button restoring the nine hand-set values, both toggles on, and the initial selected point.

**Inspector** (for the selected point, same box as `neuron.jsx`'s inspector): a select to pick one of the eight points, and a live line-by-line trace in the chapter's notation: `z1 = (w11)(x1) + (w21)(x2) + b1 = …`, `h1 = ReLU(z1) = …`, the same for hidden 2, `z_out = (v1)(h1) + (v2)(h2) + c = …`, `p = σ(z_out) = …`, "predict k (actual: y, correct/wrong)". For the initial selection use `(2, 8)`, so the first thing the reader sees reproduces the chapter's trace (`z1 = +3`, `h1 = 3`, `z2 = -9`, `h2 = 0`, `z_out = -3`, `p = 0.047`, predict 0).

**Things the reader should discover** (put in the caption or nowhere, not as extra UI): set `h2` weights to zero and the right-hand corner points go wrong; drag `b1` and `b2` toward 0 and the middle band closes; set both output weights positive and the network predicts class 1 almost everywhere.

**Accessibility and layout.** Works at 360 px width (viewBox scaling, as `neuron.jsx`); every control is a labelled native input; the plot has an `aria-label` naming the count of correct points; no information only in colour.

## lab-1-3-01 · What you will build

Point: the lab is four short experiments that start from the Ch 1.1 failure and end in four deliberate breakages.

A left-to-right pipeline of five stage boxes, each with a title, one line of what the reader does, and a small result badge printed from Lab 1.3's run (numbers below are real output lines):

1. **Hand-set 2-2-1** — "set `W1, b1, W2, b2`; run all 8 points as `[8,2] @ [2,2]`" — badge "8/8 correct, loss 0.0367".
2. **PyTorch MLP** — "`nn.Linear` + five-line loop, SGD `lr = 0.1`, `seed = 1`" — badge "loss 0.7375 → 0.0082 in 2000 steps".
3. **Spirals** — "400 points, `2 → H → 1`, `H = 1 … 32`, Adam" — badge "59.0 % → 100.0 %" and a tiny sparkline of the five accuracies from `hidden-size.csv`.
4. **CPU vs GPU** — "time one training step, tiny vs big" — badge "tiny: GPU slower; big: GPU faster" with the two ratios M1 `mps` "0.642 ms vs 0.077 ms" and "3.062 ms vs 5.918 ms".
5. **Failure playground** — four small cards stacked, each icon + one-line symptom: 8a "loss stuck at 0.6931 (no activation)", 8b "gradient norm 0.94 → 5.14 (no zero_grad)", 8c "16/16 hidden units dead (lr 2.0)", 8d "shape error 8x2 vs 3x4".

Arrow from stage 1 back to "Lab 1.1 failure playground 7c: loss stuck at 0.6931 on XOR_LIKE" at the left, so the reader sees the lab starts where Lab 1.1 stopped. A footer line: "Runs on: CPU, `mps` or `cuda`; Kaggle / Colab: PyTorch preinstalled." No other numbers.
