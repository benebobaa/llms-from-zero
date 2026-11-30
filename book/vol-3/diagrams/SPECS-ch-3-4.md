# Diagram specs: Ch 3.4 (What Did the Model Learn?) and Lab 3.4

All numbers come from `book/vol-3/ch-3-4.md`, `lab-3-4.md` and the CSVs and JSON in `data/lab-3-4-inside/` (produced by
`notebooks/lab-3-4-inside.ipynb`; provenance in `data/README.md`). Charts read props JSON generated from those files by
`data/make-props.py` (to be extended by the illustrator, one `ch-3-4-NN.props.json` per chart). House style as in `SPECS-ch-3-3.md`: one
`<svg viewBox="0 0 760 H">`, `var(--cds-*)` colours only, series told apart by tone, marker, dash and direct labels; one accent colour for the
highlighted element throughout, neutral grey for context. Head names are written `L1H2` (layer 1, head 2, both counted from 0). The model is
the Ch 3.3 reference model: 4 layers, 4 heads, `d = 128`, `T = 256`, `V = 19,040`. Every number is measured on that one model; no diagram may suggest
a result for a larger model.

## ch-3-4-01 At a glance
A hub with the trained model `TinyGPT (Ch 3.3): 4 layers x 4 heads, d = 128, 3,263,232 weights, validation loss 2.0653` in the centre and four
instrument boxes around it, each with a question, the number that answers it and a small warning tag in the accent-free grey:
1. `attention patterns` - question `"where does each head look?"` - number `"5 of 16 heads have previous-token score > 0.2"` - warning `"one story is an anecdote"`.
2. `repeated random tokens` - `"does it copy [A][B] ... [A] -> [B]?"` - `"second copy 12.156 vs first copy 12.598"` - warning `"needs a control: fresh second half 12.270 vs 12.570"`.
3. `linear probes` - `"which layer holds a property?"` - `"inside a quote: 0.753 at the embedding -> 0.969 after block 4"` - warning `"shuffled labels 0.5; probes can fit anything"`.
4. `logit lens` - `"what would the model predict if it stopped here?"` - `"lens loss 6.793 after block 1 -> 2.039 after block 4"` - warning `"a reading, not an explanation"`.
In the centre, below the model box, a fifth smaller box with the accent colour: `ablation: remove a head, measure the loss (L0H2: +0.940)` with a line to each
instrument labelled `"the intervention that tests the story"`. Footer: `"every number: this one model"`.

## ch-3-4-02 Attention of four heads on the same story
Reads `data/lab-3-4-inside/attention-fixed-story.json` (`tokens`: 80 strings, `heads["L1H2"]` etc.: row `t` holds the `t + 1` weights of position `t`).
Four lower-triangular heatmaps side by side (2 x 2 grid), same colour scale 0 to 1 (neutral to accent), query position down, key position across,
the empty upper triangle left blank. Panel titles with the head's measured scores (JSON key `scores_over_256_windows`):
`L1H2  previous-token 0.397 | entropy 0.293` (a bright diagonal one step below the main one);
`L1H0  name score 1.48 | previous-token 0.031` (a bright vertical stripe at key position 12, the token ` Lily`);
`L0H2  entropy 0.971` (nearly uniform, pale);
`L3H1  previous-token 0.101 | natural-text induction score 0.075` (diffuse, a few spots).
Axis ticks every 10 positions; a thin strip with the story's first words under the x axis (`<eot> Once upon a time , there was a little girl named Lily .`)
and a marker on the key position 12 labelled `" Lily"` in the second panel. Callout on the `L1H0` panel: `"from the full stop at position 13: 0.90 of the weight on Lily"`.
Caption note under the figure (small): `"one story; the lab measures every head on 256 windows"`.

## ch-3-4-03 The induction circuit (two steps)
The text `... Tim kicked the ball . Later , Tim ...` as a row of token boxes with positions underneath; the second `Tim` and the target `kicked` in the accent colour.
Layer 1 (early layer) drawn as a band under the tokens: a `previous-token head` with short arrows, each pointing one token to the left, and under every token a
small note box: `"before me: Tim"` under `kicked`, `"before me: kicked"` under `the`, and so on (only the note under `kicked` is highlighted).
Layer 2 (later layer) as a band above: the `induction head` at the second `Tim`: a query arrow labelled `"find the position whose note says: before me was Tim"`,
a long curved attention arrow from the second `Tim` back to `kicked`, and a copy arrow from `kicked` up to the output box `predict: kicked`.
Side legend with two steps numbered 1 and 2 and a third line `"3. copy the token at that position"`. Footer in grey:
`"in this model the effect is weak: Ch 3.4 part 2, measured"`. No numbers other than the example.

## ch-3-4-04 CHART: loss per position on 64 random tokens written twice (reads `induction-loss-by-position.csv`)
Line chart, x = `position` (0 to 126), y = `mean_loss` (about 11 to 14; start the axis at 10 and say so), one line per `copy`: `first` (positions 0-62) in grey,
`second` (positions 64-126) in the accent colour, the `boundary` position 63 omitted (mark it with a small gap and the note `"position 63 predicts the first token of the repeat: not counted"`).
A faint band at each point for `std_across_sequences` is NOT drawn (the std of about 2 would swamp the chart); instead write `"per-position std about 2"` in the footer.
Horizontal reference line at `log V = 9.854`, dashed, labelled. Horizontal means as thin lines: first copy `12.598`, second copy `12.156`. A bracket between the two
lines labelled `"drop 0.442 (control with a fresh second half: 0.301)"`. A small inset table from `induction-variants.csv`: rows `uniform`, `uniform control`, `frequency`, `frequency control`,
`natural`, `natural control`, columns `first half`, `second half`, `drop (+- se)` exactly as in the chapter table. Axis titles `"position of the current token"`, `"loss (nats)"`.
Title: `"The second copy is only a little cheaper"`.

## ch-3-4-05 CHART: what each head does to the loss when removed, next to how striking its pattern is (reads `heads.csv`)
Two aligned panels sharing the y axis (16 heads, sorted by `val_delta_zero` descending, labels `L0H2`, `L1H3`, ...).
Left panel: horizontal bars of `val_delta_zero` (the rise in validation loss when the head is zeroed; baseline `2.0392`), the bar for `L0H2` (`+0.940`) in the accent colour, the others grey,
with a second marker (open circle) at `val_delta_mean` for each head. Right panel: for the same rows a dot at `1 - entropy_ratio` ("sharpness", 0 = flat, 1 = sharp) with the value written
for the three heads the chapter names: `L0H2 0.029`, `L1H0 0.325`, `L1H2 0.707`. Annotations: `"flattest head, biggest effect"` on `L0H2`; `"largest name score (1.48x), +0.066"` on `L1H0`;
`"sharpest, previous-token, +0.147"` on `L1H2`. Footer: `"rank correlations of pattern score with damage: previous-token +0.25, name -0.05, induction -0.22, sharpness +0.32 (16 heads)"`.
Title: `"Where a head looks does not rank the heads"`.

## ch-3-4-06 CHART: probe accuracy by layer (reads `probe-by-layer.csv`)
Two small line charts side by side (one per `property`: `inside a quote`, `next token is a name`), x = the five places (`embedding`, `after block 1` ... `after block 4`),
y = accuracy 0.4 to 1.0. Per chart three lines: `test_acc` in the accent colour with error bars of `test_acc_std` (5 story splits); `shuffled_labels_test_acc` in grey, dashed, near 0.5;
`token_only_test_acc` as a horizontal dotted line (`0.726` and `0.792`) labelled `"token only"`. A thin horizontal line at 0.5 labelled `"chance"`. Label the first and last points of the accent line with values:
`0.753 ... 0.969` and `0.801 ... 0.874`. Subtitle: `"balanced sets, split by story; a linear probe on the residual stream"`.

## ch-3-4-07 The logit lens on one sentence (table-diagram, reads `logit-lens-sentences.json`, sentence 0)
A grid: columns = the five places (`embedding`, `after block 1`, `after block 2`, `after block 3`, `after block 4`), rows = positions 8 to 13 of the sentence
`Once upon a time, there was a little girl named Lily.` with the input token written at the left of each row (`a`, `little`, `girl`, `named`, `Lily`, `.`).
Cells hold the top-1 token of the lens: row `a`: ` a`, ` ninety`, ` savior`, ` little`, ` little`; row `little`: ` little`, `uh`, ` Wings`, ` girl`, ` girl`;
row `girl`: ` girl`, `ie`, ` named`, ` named`, ` named`; row `named`: ` named`, ` named`, ` named`, ` Lily`, ` Lily`; row `Lily`: ` Lily`, `my`, `y`, `.`, `.`; row `.`: `.`, ` The`, ` They`, ` She`, ` She`.
Colour a cell with the accent colour when its token is the true next token of that row's position (the sentence continues ` little` after ` a`, ` girl` after ` little`, ` named` after ` girl`, ` Lily` after ` named`, `.` after ` Lily`; the last row's true next token is outside the sentence, so no cell is accented there) and grey otherwise. The embedding column is drawn pale with the note `"top-1 = the input token in 90.2 % of positions"`.
Underneath the grid, a strip aligned with the columns with `lens loss` per place: `33.184`, `6.793`, `6.390`, `4.489`, `2.039`, and `top-1 = true next`: `0.0 %`, `12.4 %`, `22.5 %`, `35.6 %`, `52.7 %` (from `logit-lens-by-layer.csv`).
Footer: `"after block 4 the lens IS the model"`.

## lab-3-4-01 What you will build
Left to right: `Lab 3.3 checkpoint (13 MB) + 2,659 validation stories` -> a box `run(): the forward pass written out block by block` with three outputs drawn as arrows:
`attention weights [B, 4, T, T] per layer`, `residual stream after each block [B, T, 128]`, `head outputs [B, 4, T, 32] (ablate here)` -> four instrument boxes
`3 attention patterns -> attention-fixed-story.json, heads.csv`, `4 induction test + ablation -> induction-*.csv`, `5 probes -> probe-by-layer.csv`, `6 logit lens -> logit-lens-*.csv/json`.
Under the instruments a dashed row of three small boxes `9a probe on random labels`, `9b one head, one story`, `9c attention is not explanation`, each tied to its instrument. Footer: `"CPU only; about 280 s on an M1"`.
