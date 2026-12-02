# Diagram specs: Ch 2.2 (Embeddings) and Lab 2.2

All numbers come from `book/vol-2/ch-2-2.md`, `lab-2-2.md` and the CSVs in `data/lab-2-2-embeddings/` (produced by
`notebooks/lab-2-2-embeddings.ipynb`; provenance in `data/README.md`). Charts read props JSON generated from those CSVs by
`data/make-props.py` (to be extended by the illustrator, one `ch-2-2-NN.props.json` per chart). House style: one
`<svg viewBox="0 0 760 H">`, `var(--cds-*)` colours only, series told apart by tone, marker, dash and direct labels; one accent
colour for the highlighted row / series throughout, neutral grey for context. Token labels keep their leading space inside quotes.

## ch-2-2-01 At a glance
Left-to-right concept map. `token ID (an index: 2576 = " girl")` → arrow `"lookup a row"` → `embedding table E [V, d]` → `vector [d]`
→ `layers (Ch 1.3)` → `logits [V]` → `softmax and loss (Ch 2.3)`. Under the table box, a bracket `"learned like any weight: only the
rows read in a step get a gradient"`. Two small notes hanging off the vector: `"similar tokens → close vectors (cosine, PCA map)"`
and `"one row per token, whatever the context (Vol 3 adds context)"`. A dashed arrow from the loss back to the table labelled
`"backprop"`.

## ch-2-2-02 One-hot times the table equals a row lookup
Worked example, shapes shown. Left: the one-hot row vector `onehot(dog) = [0, 1, 0, 0]` (shape `[4]`, the `1` in the accent
colour, labelled cat, dog, car, sun above the entries). Centre: the table `E` (shape `[4, 3]`) with exactly these rows:
cat `0.5 −1.0 2.0` · dog `0.6 −0.8 1.8` · car `−1.5 2.0 0.1` · sun `1.2 0.3 −2.0`. The `dog` row is outlined in the accent colour,
the other three are greyed (they are multiplied by 0). Right: the result `[0.6, −0.8, 1.8]` (shape `[3]`), identical to the dog row.
Under the product an arrow `"= row 2 of E: no multiplication needed, just a read"`. Footer: `"nn.Embedding(V, d) does the read;
the one-hot vector is never built"`. Side note: `"one-hot distance between any two words: √2 = 1.4142; cosine 0"`.

## ch-2-2-03 The embedding table as a grid
A tall grid with `d` columns and `V` rows, row labels a few tokens with their IDs (`0 "!"`, … `2576 " girl"`, … `2933 " boy"`, …,
`50,256 <|endoftext|>`; mark the rows with `…` between). Row `2576 " girl"` highlighted in the accent colour with its `d` cells shown as
small coloured squares (diverging tone for positive / negative, no numbers). Axis labels: `"V rows: one per token"`, `"d columns: numbers per token"`.
Two size callouts on the right (stacked):
- `"Lab 2.2: V = 8,343, d = 32 → 266,976 weights"`
- `"GPT-2 small: V = 50,257, d = 768 → 38,597,376 weights ≈ 38.6 M (31 % of 124 M)"`.
Footer: `"a step with 539 distinct tokens changes only 539 of 8,343 rows"` with 539 rows shown in the accent tone as thin stripes
among the greyed rest (schematic stripes, no exact positions).

## ch-2-2-04 The tiny model with tensor shapes
A vertical flow (top to bottom), one box per step with its shape on the right, exactly:
`token ids [B, k] = [512, 3]` → `embedding rows [B, k, d] = [512, 3, 32]` (annotate `"E is [8343, 32]"`) → `flatten [B, k·d] = [512, 96]`
→ `Linear + tanh [B, H] = [512, 128]` → `Linear (logits) [B, V] = [512, 8343]` → `cross-entropy against the true next token [B]`.
Next to the first three boxes a small example: three token boxes `" Once"`, `" upon"`, `" a"` (labelled as illustration) each pointing
to a row of the table, then concatenated into one wide vector. Right margin: a backward dashed arrow from the loss to the
embedding rows, labelled `"gradient reaches only the rows that were read"`. Parameter count strip along the bottom:
`table 266,976 · first Linear 12,416 · output Linear 1,076,247 · total 1,355,639`.

## ch-2-2-05 Cosine similarity worked on the table
Two panels. Left: a 2-D sketch of unit directions (schematic angles, no axis numbers) with arrows `cat`, `dog` (about 5° from cat) and
`car` (pointing roughly the other way), cosine values written on the arcs: `cat–dog +0.9962`, `cat–car −0.4448`. Right: the arithmetic,
two rows exactly as in the chapter table:
- `cat · dog = 0.5·0.6 + (−1.0)(−0.8) + 2.0·1.8 = 0.3 + 0.8 + 3.6 = 4.7`, `|cat| = 2.2913`, `|dog| = 2.0591`, `cos = 4.7 / (2.2913 × 2.0591) = +0.9962`.
- `cat · car = 0.5(−1.5) + (−1.0)(2.0) + 2.0·0.1 = −0.75 − 2.0 + 0.2 = −2.55`, `|car| = 2.5020`, `cos = −2.55 / (2.2913 × 2.5020) = −0.4448`.
Footer strip: `a = [3, 4]`, `b = [6, 8]`: `a · b = 50` but `cos = 1.000`; `c = [4, −3]`: `a · c = 0`, `cos = 0`; caption `"the dot product grows with length, the cosine does not"`.
Scale bar: `+1 same direction · 0 right angle · −1 opposite`.

## ch-2-2-06 CHART: PCA map of the 200 most frequent tokens (reads `pca-learned.csv`)
Scatter, x = `pc1`, y = `pc2` (axis ranges from the data: −0.97 … +1.80 and −1.02 … +1.19), 200 grey points. Label with direct text
the 40 to 60 most informative points so labels do not overlap; always label the seven first names (rows `" Lily"`, `" Tim"`, `" Tom"`,
`" Ben"`, `" Max"`, `" Jack"`, `" Sam"`, the cluster at about pc1 −0.14 … +0.05, pc2 +0.58 … +0.70, drawn in the accent colour and
circled), plus `" he"`, `" she"`, `" He"`, `" She"`, `" they"`, `" I"`, `" we"`, `"."`, `","`, `" the"`, `" and"`. Axis titles:
`"PC1 (9.0 % of the variation)"`, `"PC2 (7.8 %)"`. Caption inside the figure: `"two of 32 directions keep 16.8 % of the spread
(a random table keeps 11.1 %): a shadow, not the full picture"`. Do not invent cluster outlines other than the name cluster.

## ch-2-2-07 CHART: loss while the tiny model learns (reads `loss-curves.csv`)
Line chart, x = step (0 … 2000), y = loss (3 … 9.5). Series (rows of `loss-curves.csv` where `run` is):
- `learned_d32` validation (solid, accent colour) and `learned_d32` training (dashed, same hue; the first row is `nan`, start at step 100).
- `frozen_random` validation (solid, grey; this is playground 14a, label `"table frozen at random"`).
- `d1` validation (dotted, grey; label `"d = 1"`).
Two horizontal reference lines: `"log V = 9.0292 (knows nothing)"` and `"5.9310 unigram: no context, only token frequency"`. End labels at
step 2000: `3.7812` (learned validation), `3.4193` (learned training), `4.6270` (frozen), `4.9386` (d = 1). Callout at step 100: `"already
below the unigram line: 5.4360"`. Footer: `"validation = stories the model never saw"`.

## ch-2-2-08 CHART: validation loss against d (reads `d-sweep.csv`)
Log2-spaced x-axis, `d` = 1, 2, 4, 8, 16, 32, 64, y = loss (3.2 … 5.2). Two lines, markers on every `d`: `val_loss` (solid, accent) and
`train_loss` (dashed, grey), values exactly from the CSV (val: 4.9386, 4.5653, 4.2795, 4.0220, 3.8684, 3.7812, 3.7311; train: 4.8163,
4.4106, 4.0639, 3.7528, 3.5528, 3.4193, 3.3206). A secondary row of small text under the x-axis giving the table weights:
8,343 · 16,686 · 33,372 · 66,744 · 133,488 · 266,976 · 533,952. Two annotations: `"d = 1 → 2: −0.37"` and `"d = 32 → 64: doubles the table, −0.05"`,
and a bracket at `d = 64` showing the gap between the two plotted lines, `0.41` (the footnote says validation is the first 10,000 windows and train the mean of the last 100 batches; `gap-check.csv` gives about 0.17 on the same footing). Horizontal reference line `"5.9310 unigram"` only if the y-range is
extended to include it (otherwise omit).

## lab-2-2-01 What you will build
A left-to-right pipeline of five boxes, each with the output it prints: `1 lookup = matrix product` (`max abs difference 0.0`) →
`2 TinyStories 4 MB → GPT-2 tokens → V = 8,343` (`865,078 train tokens`, `unigram loss 5.9310`) → `3 train: embedding + MLP`
(`val 9.0234 → 3.7812`, `539 of 8,343 rows change per step`) → `4 look: neighbours, PCA map, analogies 4 of 8`
→ `5 measure and break: d sweep, frozen table (4.6270), d = 1 (4.9386), dot vs cosine`. Below, a strip with the three
failure playgrounds `14a frozen table`, `14b d = 1`, `14c dot product`, each as a small red-outlined tag. Footer: `"CPU, about 10 minutes"`.
