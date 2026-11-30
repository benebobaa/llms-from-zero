# Diagram specs: Ch 1.2 and Lab 1.2

All numbers come from `book/vol-1/ch-1-2.md` and `lab-1-2.md`. Only ch-1-2-06 draws measured data; it reads
`ch-1-2-06.props.json`, generated from `data/lab-1-2-backprop/step-time.csv` by `data/make-props.py`.
House style: one `<svg viewBox="0 0 760 H">`, `var(--cds-*)` colours only, series told apart by tone, marker, dash and direct labels.

## ch-1-2-01 At a glance
Centre box "Backpropagation" (sub: all gradients, one pass; checked by nudging) joined to four boxes:
The derivative (a local slope: rise over run) · The chain rule (multiply slopes along a path) ·
A computational graph (forward once, then backward once) · Gradients add (a value used twice: += each branch).

## ch-1-2-02 Rise over run
A smooth convex curve f(x) with points at x and x + h. Large-h secant (solid grey), smaller-h secant (dashed light grey,
rotated toward the tangent), tangent at x (thick black). Dashed right triangle: run = h, rise = f(x + h) − f(x).
Key at right: large h (slope = rise / run, too steep), smaller h (the secant rotates), h → 0 (tangent, slope = df/dx).
Shape only, no numbers.

## ch-1-2-03 Chain rule along a path
Example u = 2x + 1, y = u², x = 3. Forward row: x = 3 → u = 7 (2(3) + 1) → y = 49 (7²).
Backward row (right to left): dy/dy = 1; × 14 (dy/du = 2u = 2(7)) gives dy/du = 14 × 1 = 14;
× 2 (du/dx = 2) gives dy/dx = 2 × 14 = 28 (emphasised). Footer: check by expanding, 4x² + 4x + 1, derivative 8x + 4 = 28;
each node needs only the upstream gradient and its local slope; long path dL/dx = dL/dc · dc/db · db/da · da/dx.

## ch-1-2-04 Worked student graph
Nodes x1, w1, x2, w2, b, p1, p2, s, z, p, lp, L with edges x1,w1 → p1; x2,w2 → p2; p1,p2 → s; s,b → z; z → p → lp → L.
Forward value above, gradient below, exactly the chapter table (six decimals):
x1 6.000000 / −0.120007 · w1 1.100000 / −0.654581 · x2 7.500000 / −0.087277 · w2 0.800000 / −0.818226 ·
b −10.500000 / −0.109097 · p1 6.600000 / −0.109097 · p2 6.000000 / −0.109097 · s 12.600000 / −0.109097 ·
z 2.100000 / −0.109097 · p 0.890903 / −1.122456 · lp −0.115520 / −1.000000 · L 0.115520 / +1.000000.
Parameters (w1, w2, b) have a heavier tinted frame. A legend panel explains node reading and the three rules
(+ copies, × swaps inputs, dL/dz = p − 1). Direction cues: forward left to right, backward right to left.

## ch-1-2-05 Gradients add
Diamond a = x + 1, b = 3a, out = a · b at x = 2. Values: x = 2, a = 3, b = 9, out = 27.
Wires carry backward "pills": out → b: 3 (a); out → a: 9 (b); b → a: 3 × 3 = 9; a → x: 18 × 1.
Gradients: out 1, b 3, a = 9 + 9 = 18 (emphasised), x 18. Callouts: y = x · x at x = 3 gives 3 + 3 = 6;
two habits (`+=` not `=`; visit a only after out and b have both sent, reverse topological order).

## ch-1-2-06 CHART: step time vs n
Log-log, x: number of inputs n (2, 8, 32, 128, 512), y: ms per step (0.1 to 1000). Two series from the CSV:
numerical gradient (dashed, mid grey, square markers) and backprop Value (solid black, circle markers).
Shaded crossover band between the two n values where numerical stops being faster (computed from the data:
n = 32 … 128). Direct labels with the last values, "7.51× faster" bracket at n = 512, note at n = 2 (speed-up 0.14×,
Python object overhead). Footnote from props: "Apple M1, Python 3.12, 64 examples per step; Lab 1.2".

## lab-1-2-01 What you will build
Pipeline: 1 Value (scalar autograd engine, + * / ** exp log σ, backward()) → 2 Gradient check (backprop vs nudging,
relative error < 1e-9) → 3 Retrain (20 students, lr 0.1, same weights as Lab 1.1) → 4 Benchmark (n = 2 … 512 inputs,
nudging vs backprop, step-time.csv). Dashed arrow from Value "break it three ways" into a band with playgrounds
8a forgotten reset (gradients pile up each step), 8b = instead of += (x · x gives 3, not 6), 8c wrong visit order (x hears 9, not 18).
