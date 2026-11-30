# Diagram specs · Chapter 5.3 · Many GPUs

The illustrator draws only what is written here. Every number below comes from `book/vol-5/ch-5-3.md`,
from Lab 5.3's executed run, or from `data/lab-5-3-parallel/*.csv`. Colours are `var(--cds-*)` tokens only.
House style: match `book/vol-1/diagrams/ch-1-1-*.jsx` (fonts, stroke widths, arrowheads, caption position). A
plain-text `aria-label` / `<title>` on every diagram states its one point. Honesty rule: anything measured is
drawn as "CPU processes on an Apple M1 (gloo), not GPUs"; anything from a datasheet or paper is tagged "published,
not run here". Never colour alone: workers are drawn as labelled boxes "worker 0 ... worker N-1", and the four kinds
of state (weights, gradients, optimizer state, activations) always have both a colour and a text label.

Fixed colour roles (reuse in every diagram of this chapter): weights = one token, gradients = a second,
optimizer state = a third, communication arrows = a fourth (dashed when they are collectives).

---

## ch-5-3-01 · Ch 5.3 at a glance (concept map)

Point: four things can be cut (batch, state, layers' matrices, stack of layers); each cut needs its own communication.

Centre box on the left: **"One model does not fit / is too slow"** with two sub-lines: "memory: 16 B/param x 7 B = 112 GB" and
"time: 6 N D = 4.2 x 10^22 FLOP for 7 B params, 1 T tokens". From it four arrows to four boxes in a column, each with a
tag "part N", the thing that is cut, and what travels:

1. **Cut the batch: data parallelism (DDP)** - "all-reduce gradients, once per step" - tag "part 1-2".
2. **Cut the state: ZeRO / FSDP** - "all-gather weights, reduce-scatter gradients" - tag "part 3". Small note: "7 B on 8 GPUs: 112 -> 38.5 -> 26.25 -> 14 GB".
3. **Cut each layer: tensor parallelism** - "all-reduce inside every layer" - tag "part 4".
4. **Cut the stack: pipeline parallelism** - "activations between stages; bubble (p-1)/(m+p-1)" - tag "part 5".

Right of the column, a vertical band "the wires" (tag "part 6") with three rows, fastest to slowest: "NVLink (inside a server)",
"PCIe", "InfiniBand / Ethernet (between servers)", and the note "published, not run here". Thin arrows from "tensor" to
"NVLink", from "pipeline" and "data/ZeRO" to "InfiniBand". Bottom strip: "In production: 3D parallelism = tensor x pipeline x data;
checkpoint and restart". No other numbers.

## ch-5-3-02 · Data parallelism: one model, N slices, one all-reduce

Point: every worker computes a gradient on its own slice, and an all-reduce makes all of them hold the average.

Top: a batch bar of 64 examples (label "global batch B = 64") cut into 2 slices of 32 (use the lab's 2-process run; a faint
note "4 processes: 4 x 16"). Below it, two boxes "worker 0" and "worker 1", each containing the same small stack
"weights (identical copy)" -> "forward + backward on 32 examples" -> "gradient g_0" / "gradient g_1" (tensor shape label
"[params] = [2,372,618]" on each). Between the two gradient boxes a dashed double arrow labelled "all-reduce (average)".
Below it both workers show "average gradient g = (g_0 + g_1) / 2" -> "optimizer step -> identical new weights".
Right side callout from the lab: "float32: largest gradient difference vs one process on all 64 examples: 5.59e-09 (2 procs), 7.45e-09 (4 procs);
float64: 1.04e-17". A red-bordered note at the bottom: "memory per worker is NOT reduced: still 16 bytes/parameter".

## ch-5-3-03 · Ring all-reduce, four workers (the worked example)

Point: reduce-scatter then all-gather, each in N-1 = 3 steps, and each worker sends 6 chunks = 1.5 S.

Four workers drawn on a circle (worker 0 top, clockwise 1, 2, 3), arrows around the circle going clockwise (each worker sends to
its right neighbour). Beside each worker a vector of 4 chunks drawn as 4 small cells, chunk index 0-3 above the cells. Draw the
data as a table of seven snapshot panels laid out in two rows (or a stepper), exactly the lab's table:

| Panel | Worker 0 | Worker 1 | Worker 2 | Worker 3 |
| --- | --- | --- | --- | --- |
| start | [1, 2, 3, 4] | [5, 6, 7, 8] | [9, 10, 11, 12] | [13, 14, 15, 16] |
| reduce-scatter 1 | [1, 2, 3, 20] | [6, 6, 7, 8] | [9, 16, 11, 12] | [13, 14, 26, 16] |
| reduce-scatter 2 | [1, 2, 29, 20] | [6, 6, 7, 28] | [15, 16, 11, 12] | [13, 30, 26, 16] |
| reduce-scatter 3 | [1, 32, 29, 20] | [6, 6, 36, 28] | [15, 16, 11, 40] | [28, 30, 26, 16] |
| all-gather 1 | [28, 32, 29, 20] | [6, 32, 36, 28] | [15, 16, 36, 40] | [28, 30, 26, 40] |
| all-gather 2 | [28, 32, 29, 40] | [28, 32, 36, 28] | [15, 32, 36, 40] | [28, 30, 36, 40] |
| all-gather 3 | [28, 32, 36, 40] | [28, 32, 36, 40] | [28, 32, 36, 40] | [28, 32, 36, 40] |

In each panel highlight the four cells that were just received (hollow outline), and in the reduce-scatter panels mark the cell
that was *added to* (label "+"), in the all-gather panels the cell that was *overwritten* (label "="). Final caption strip:
"each worker sent 3 + 3 = 6 chunks of size S/4 = 1.5 S = 2(N-1)/N * S". A small side table: N = 2, 4, 8, 64, 1024 ->
1.0000, 1.5000, 1.7500, 1.9688, 1.9980 ("per-worker traffic in units of S", from `ring-cost.csv`). A second small note:
"naive: one worker receives 3 vectors and sends 3 = 6 S".

## ch-5-3-04 · ZeRO stages: memory per GPU, 7 B parameters on 8 GPUs

Point: each stage removes one kind of state from every GPU's memory but the last one, and the bars fall from 112 to 14 GB.

Four horizontal (or vertical) stacked bars, one per row, same scale (GB per GPU, axis 0 to 120), data from `zero-memory.csv`
(case "7 B on 8 GPUs"). Stack segments (weights 2 B/param = 14 GB, gradients 2 B/param = 14 GB, optimizer state 12 B/param = 84 GB
in the plain case) with their text labels:

| Bar | Weights | Gradients | Optimizer state | Total (GB per GPU) |
| --- | --- | --- | --- | --- |
| plain data parallel | 14 | 14 | 84 | 112 |
| ZeRO-1 | 14 | 14 | 10.5 (= 84/8) | 38.5 |
| ZeRO-2 | 14 | 1.75 (= 14/8) | 10.5 | 26.25 |
| ZeRO-3 | 1.75 (= 14/8) | 1.75 | 10.5 | 14 |

Left of each bar its bytes-per-parameter formula: "(2+2+12)", "(2+2+12/8) = 5.5", "(2+14/8) = 3.75", "(16/8) = 2". Two vertical reference lines
on the axis: "12 GB (RTX 3060)" and "80 GB (data-centre GPU)". A footnote: "weights + gradients + optimizer state only; activations not
included". A small inset "paper check: 7.5 B on 64 GPUs: 120 / 31.4 / 16.6 / 1.9 GB (ZeRO paper, Fig. 1); our formulas give 120 / 31.41 / 16.64 / 1.88".

## ch-5-3-05 · Tensor parallelism: columns of A, rows of B

Point: a column split then a row split lets each worker work alone until one all-reduce adds the partial results.

Left to right with matrix shapes drawn to scale. `X` `[batch, seq, d]` (replicated on both workers, drawn once and copied).
Worker 0 and worker 1 in two lanes. Lane r: `A_r` `[d, h/2]` (the left / right half-columns of `A`, shaded) -> `GELU(X A_r)` = `H_r` `[batch, seq, h/2]` (labelled
"no communication") -> `B_r` `[h/2, d]` (the upper / lower half-rows of `B`, shaded) -> `Y_r = H_r B_r` `[batch, seq, d]` (labelled "partial sum"). Both
`Y_r` feed a dashed box "all-reduce (+)" -> `Y` `[batch, seq, d]` on both workers. In the backward direction a dashed arrow
under the picture labelled "backward: all-reduce of the gradient of X" at the input. Legend: "forward 1 all-reduce, backward 1 all-reduce
per MLP". Lab numbers in a corner box (d = 64, h = 256, input [4, 8, 64], 2 ways): "all-reduce = 8,192 bytes; params per worker 16,576 of 33,088;
largest difference from the unsplit layer: output 1.19e-06, input gradient 1.40e-09; without the backward all-reduce the input gradient is off by 1.89e-03".

## ch-5-3-06 · Pipeline schedule and the bubble

Point: with p stages and m micro-batches, (p-1)/(m+p-1) of every worker's time is idle.

A grid, rows = stage 0..3 (workers), columns = time slots 1..7. Cells contain the micro-batch digit 0-3 as in the chapter:

```text
stage 0: 0 1 2 3 . . .
stage 1: . 0 1 2 3 . .
stage 2: . . 0 1 2 3 .
stage 3: . . . 0 1 2 3
```

Busy cells filled (colour by micro-batch AND the digit), idle cells (`.`) hatched and labelled "bubble" (12 of 28 cells). Right of the grid:
"p = 4, m = 4: 3/7 = 0.4286". Below, a mini bar chart or table from `pipeline-bubble.csv` for p = 4: m = 1 -> 0.7500, 4 -> 0.4286, 8 -> 0.2727, 16 -> 0.1579,
32 -> 0.0857, 64 -> 0.0448; plus one point "p = 8, m = 32 -> 0.1795". A note: "forward pass only; the backward pass is the same triangle reversed".
Arrows between stages labelled "activations [micro-batch, seq, d] sent point to point".

## ch-5-3-07 · Measured on CPU processes: step time and all-reduce share (chart)

Point: with a fixed global batch the compute per worker shrinks, the all-reduce does not, so its share grows. Labelled clearly "CPU processes on an
Apple M1 (gloo), not GPUs".

Reads `data/lab-5-3-parallel/scaling.csv`. Use the fastest repeat (smallest `step_ms`) of each configuration, as the lab prints. Left panel: stacked bars for the
`strong` scenario (global batch 256), x = 1, 2, 4 processes, y = ms per step, segments compute / wait / all-reduce / optimizer (columns `compute_ms`,
`wait_ms`, `allreduce_ms`, `opt_ms`), the all-reduce share printed above each bar (`allreduce_share_of_step`). Right panel: samples per second (`samples_per_s`) against processes for `weak`
(per-process batch 64), `strong` and `strong-ddp`, with a dashed "ideal" line for weak scaling (N times the 1-process value). Footer: machine load average per run is in the CSV
(`machine_load_avg_1min`); numbers show the pattern, not GPU performance. Numbers: exactly the CSV, none typed by hand.

## lab-5-3-01 · What you will build

Point: the lab is six experiments on CPU processes, each answering one question.

A horizontal row of six small panels connected by arrows, each with a name and one number from the executed run:
1. **Ring by hand** (4 workers, pure Python) - "6 chunks sent = 1.5 S".
2. **DDP vs one process** - "gradient diff 5.59e-09 (float32, 2 procs)".
3. **Step time, 1/2/4 processes** - "CPU processes, gloo" (read the chart ch-5-3-07).
4. **ZeRO-1 and FSDP** - "Adam state 18.98 MB -> per rank"; "FSDP: 1,186,309 of 2,372,618 params per rank (2 procs)".
5. **Tensor-parallel MLP** (2 processes) - "output diff 1.19e-06".
6. **Pipeline bubble** (schedule count) - "3/7 = 0.4286".
Underneath, a band "Failure playground: different seeds / unsharded data / collective on some ranks only". Footer: "gloo, CPU, an Apple M1 laptop - no GPU needed".
