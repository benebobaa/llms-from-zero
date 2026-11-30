# Diagram specs: Ch 4.1 and Lab 4.1

The illustrator draws only what is written here. Every number comes from `book/vol-4/ch-4-1.md`, `lab-4-1.md`, or
`data/lab-4-1-roofline/*.csv` (executed on the RTX 3060, 2026-11-30). House style as `book/vol-1/diagrams/ch-1-3-*.jsx`:
one `<svg viewBox="0 0 760 H">`, `var(--cds-*)` colours only, series told apart by tone, marker, dash and direct labels (never colour alone),
a plain-text `aria-label` / `<title>` stating each diagram's one point. Chart diagrams read a `*.props.json` generated from the CSV
by `data/make-props.py` (never typed by hand). Spec-sheet values and measured values must be visibly different (dashed vs solid,
label "spec" vs "measured").

Fixed numbers (from `specs.csv` unless noted): 28 SMs; 128 FP32 lanes per SM; 3,584 lanes; warp 32; 1,536 threads per SM (48 warps);
43,008 threads per chip; 65,536 registers per SM (256 KB); shared memory per SM up to 102,400 B (100 KB) of 128 KB L1/shared;
L2 2,359,296 B = 2.25 MiB; VRAM 12 GB GDDR6, 192-bit bus, 7,501 MHz, 360 GB/s spec; boost clock 1.777 GHz; peak fp32 12,737.5 GFLOP/s (12.7 TFLOP/s);
measured: best bandwidth 336.2 GB/s (93.4 %), best float32 matmul 9,477.7 GFLOP/s, best float16 matmul 26,992.7 GFLOP/s.

## ch-4-1-01 · Ch 4.1 at a glance (concept map)
Point: speed is set by one of three limits; intensity tells which.
Centre box "How fast can this GPU code run?" joined to three boxes: **Compute** (FLOP/s: 3,584 lanes, 12.7 TFLOP/s spec) ·
**Memory** (bytes/s: 360 GB/s spec, 336 GB/s measured) · **Overhead** (a few microseconds to start any kernel: 5.7 µs measured).
Below, a formula strip: `intensity = FLOP / bytes` and `attainable = min(P, I x B)`, and a small roofline sketch (shape only, no numbers).
Tags "part 1 ... part 7" pointing to the chapter sections.

## ch-4-1-02 · CPU vs GPU organisation
Point: a CPU spends silicon on a few strong cores and caches, a GPU on many simple lanes.
Two chip floorplans side by side, same outer size. Left "CPU, latency-optimised": few large core blocks (draw 4, labelled "a few strong cores"),
each with a visible "control / branch prediction" strip, a big shared cache block and a memory-controller strip. Right "GPU, throughput-optimised":
a 7 x 4 grid of 28 small SM blocks (label "28 SMs, 3,584 lanes"), a thin strip "control" per SM, a small L2 block in the middle, memory controllers at the edge.
Caption row under each: CPU "one task, finished soon (latency)"; GPU "many tasks per second (throughput)".
Footer table from Lab 0.1: 4096 x 4096 float32 matmul, PC CPU (10 cores in a VM) 483 GFLOP/s vs RTX 3060 7,634 GFLOP/s. Floorplans are schematic (say so in small text).

## ch-4-1-03 · SM, warp, thread
Point: 28 SMs, each running 48 warps of 32 threads on 4 sub-partitions of 32 lanes.
Three nested views left to right. (1) the chip: grid of 28 SM squares, one highlighted. (2) one SM: four sub-partition boxes, each "32 FP32 lanes" with a
warp-scheduler strip; a bar "registers 65,536 (256 KB)"; a bar "L1 / shared memory 128 KB (up to 100 KB as shared)". Label "up to 1,536 threads = 48 warps resident".
(3) one warp: 32 small squares in a row labelled "thread 0 ... 31", one arrow above them "same instruction" and below "different data".
Callout row: "28 x 1,536 = 43,008 threads in flight for 3,584 lanes: while one warp waits for memory, the SM runs another." Small side panel "divergence:
an if/else splits a warp into two passes" with two mini-warps, half the lanes greyed in each pass.

## ch-4-1-04 · Memory hierarchy (RTX 3060)
Point: memory gets bigger and slower away from the cores; sizes come from the driver, bandwidths are measured or computed.
A pyramid or stacked bars, top to bottom, each row: name · size · bandwidth · provenance tag:
Registers · 256 KB per SM · "as fast as the lanes" · driver. Shared memory / L1 · 128 KB per SM (up to 100 KB shared) · ≈ 6.4 TB/s theoretical (128 B/clock/SM x 28 x 1.777 GHz, computed) · driver + design.
L2 cache · 2.25 MiB (2,359,296 B) · ≥ 570.5 GB/s measured (copy of 2 MiB, lab) · driver + measured.
Global memory (GDDR6) · 12 GB · 360 GB/s spec, 336.2 GB/s measured · driver + measured. Below, dashed box "HBM (data-centre GPUs), not run here: Ch 0.1 quotes H100 80 GB at 3.35 TB/s".
A side note "CPU memory over PCIe: not measured here". Tags use three styles: "driver", "measured", "computed", never colour alone.

## ch-4-1-05 · CHART: achieved bandwidth vs tensor size
Reads `data/lab-4-1-roofline/bandwidth.csv` (cols machine, op, n_elements, bytes_moved, ms, gbs). Log x: bytes moved (32 KiB to 3 GiB), linear y: GB/s (0 to 600).
Two series: copy (solid, circles) and add (dashed, squares). Horizontal dashed line at 360 GB/s "spec sheet", solid line at 336.2 "best measured (add, 3 GiB)". Vertical dashed line where the working set
(tensors in the op: 2 for copy, 3 for add, each n x 4 B) passes the L2 size 2.25 MiB, label "L2 = 2.25 MiB". Annotations from the data: "launch floor: 3.76 µs for 32 KiB and 32 times more" at the low points;
"in L2: 570.5 GB/s (2 MiB copy)"; "93.4 % of spec" at the plateau. Footnote: "RTX 3060, median of 7 timed loops, CUDA events; Lab 4.1".

## ch-4-1-06 · Worked intensities
Point: elementwise operations sit far left of the ridge; only matmul moves right as n grows.
A horizontal log axis "FLOP per byte" from 0.05 to 2000 with a vertical dashed line at the spec ridge 35.4 labelled "ridge 35.4 (12,737 / 360)" and a shaded left band "memory-bound", right band "compute-bound".
Marks with a small calculation each (value, then FLOP/bytes): vector add 0.083 (1 / 12) · scale 0.125 (1 / 8) · gelu chain unfused 0.417 (10 / 24) · gelu chain fused 1.25 (10 / 8) ·
softmax 5 ops 0.156 (5 / 32) · softmax fused 0.625 (5 / 8) · upper bound for any elementwise op 3.75 (30 / 8) as a hollow marker · matmul float32 n = 64: 10.7, 128: 21.3, 256: 42.7, 1024: 170.7, 4096: 682.7 (n / 6, a connected series).
Note: "FLOP counts of gelu and softmax: each add, multiply, exp, erf, max counts 1 (a convention)". Note: "matmul assumes each matrix crosses the bus once (best case)".

## ch-4-1-07 · CHART: the measured roofline
Reads `roofline-points.csv` and `specs.csv`. Log-log: x intensity 0.05 to 3000 FLOP/byte, y achieved GFLOP/s 10 to 40,000.
Roofs: dashed grey "spec": slope 360 GB/s up to 12,737.5 GFLOP/s (ridge 35.4). Solid black "measured": slope 336.2 GB/s up to 26,992.7 GFLOP/s (best float16 matmul; label "measured ceiling, not a spec"), and a thin solid line at 9,477.7 for best float32 matmul.
Points by group with distinct markers: matmul float32 (filled circles, n = 64 ... 8,192, label n at 64, 256, 4096, 8192), matmul float16 (hollow circles), weights x batch float16 (triangles, b = 1 ... 512, label b at 1, 64, 512), vector add 2^28 (square),
gelu chain unfused and fused (diamonds, joined by an arrow "fusion moves right along the roof"), softmax 5 ops and compiled (diamonds). Direct labels for: vector add "100 % of roof", fused chain "99 %", matmul float32 n = 4096 "58 % of spec peak", float16 n = 8192 "100 %".
Ridge markers: x = 35.4 (spec, fp32), 28.2 (measured fp32), 80.3 (measured fp16) as small ticks on the axis. Shaded left of each ridge not required.

## ch-4-1-08 · Fusion before / after
Point: three kernels move 24 bytes per element, one fused kernel 8, and the time follows the bytes.
Top: three kernel boxes in a row (multiply, add, GELU), each with an arrow down to a bar "memory" and back (read 4 B, write 4 B), a total "24 B per element". Bottom: one box "fused: multiply, add, GELU" with one read and one write, "8 B per element".
Right panel, measured on 2^26 floats from `fusion.csv`: bars "three kernels 4.848 ms" and "fused 1.616 ms", label "3.00 x = 24 / 8", both with "332.2 GB/s (counting ideal bytes)". A second small panel "when fusion loses": at 65,536 floats unfused 0.02287 ms vs compiled 0.04118 ms ("0.56 x: fixed per-call overhead"). Softmax strip: 5 ops 1.645 ms, compiled 0.405 ms, `torch.softmax` 0.427 ms (4.06 x = 32 / 8) (use the values in `fusion.csv`).

## ch-4-1-09 · CHART: weights times a batch
Reads `skinny.csv`. x: batch b (1, 2, 4 ... 512, log), left y: time per multiply in ms (0 to 3) for float16 (solid) and float32 (dashed); a second line (right axis or small panel) GFLOP/s.
Annotations from the data: float16 "0.3975 ms at b = 1: 337.7 GB/s, 338 GFLOP/s"; "0.4589 ms at b = 64 (15 % more for 64 x the work)"; vertical dashed line at b ≈ 80 "float16 ridge 80.3 FLOP/byte";
"0.7358 ms at b = 128", "2.867 ms at b = 512". Caption note: "8,192 x 8,192 weights (128 MiB in float16); one read of the weights serves b vectors".

## lab-4-1-01 · What you will build
Pipeline of five boxes left to right, each with a badge from Lab 4.1's run: 1 **Spec sheet** (read from the driver; ridge 35.4) · 2 **Bandwidth** (copy / add, 4 K to 256 M elements; 336.2 GB/s = 93.4 %) ·
3 **Matmul** (float32 / float16, n = 64 ... 8,192; 7,416.0 and 26,192.0 GFLOP/s at n = 4096) · 4 **Launch and fusion** (5.73 µs per tiny op; fused chain 3.00 x) · 5 **Roofline** (every point on one chart). A side branch from box 2 to box 4: "weights x batch: where does the time start to grow?".
Under the pipeline a band with the three failure playgrounds: 7a "a speed above the chip's peak (no synchronize)", 7b "exp, tanh, erf all take 1.614 ms", 7c "first call 154 ms, second 0.107 ms". Footer: "Runs on: Kaggle / Colab T4 or any NVIDIA GPU; CPU runs the code with small sizes".

## explorer: roofline.jsx · The roofline of a chip
Modelled on `book/vol-1/explorers/neuron.jsx` (same layout, class names `explorer-controls`, `explorer-control`, `explorer-inspector`, `explorer-metric`, `explorer-reset`, server-rendered then hydrated, `var(--cds-*)` colours). Presets live in `roofline.props.json`.
**State:** peak compute `P` (GFLOP/s), bandwidth `B` (GB/s), intensity `I` (FLOP/byte), plus a preset selection and a "precision" label.
**Maths:** attainable = min(P, I x B); ridge = P / B; limit = "memory" if I x B < P else "compute"; fraction of the compute roof = attainable / P.
**Plot:** log-log, x intensity 0.01 to 10,000, y GFLOP/s 1 to 2,000,000 (auto-extend for the H100 preset); the two roofs as lines with the ridge marked; a draggable point on the x axis at I, its attainable value marked on the roof with a drop line; shaded "memory-bound" left of the ridge, "compute-bound" right.
**Readout** (`aria-live="polite"`): "Intensity 0.083 FLOP/byte: memory-bound. Attainable 28.0 GFLOP/s = 0.2 % of the compute roof. Ridge 35.4." (numbers live). A second readout "time for 1 GFLOP and its bytes" is not required.
**Quick-set buttons** for I: "vector add 0.083", "gelu chain fused 1.25", "softmax fused 0.625", "decode, batch 1, float16: 1", "matmul n = 4096 float32: 682.7" (values from the chapter table).
**Presets (spec values only from the named sources):**
| Preset | P (GFLOP/s) | B (GB/s) | Source |
| --- | --- | --- | --- |
| RTX 3060 fp32, spec | 12,737.5 | 360 | `specs.csv`, Lab 4.1 (computed from the driver's SM count, 128 lanes, 1.777 GHz; bus 192 bit x 15 GT/s) |
| RTX 3060 fp32, measured | 9,477.7 | 336.2 | `matmul.csv` (n = 8,192) and `bandwidth.csv` (add, 3 GiB), Lab 4.1 |
| RTX 3060 fp16, measured | 26,992.7 | 336.2 | `matmul.csv` (n = 8,192, tensor cores) and `bandwidth.csv`, Lab 4.1 |
| T4 fp32, spec | 8,100 | 320 | NVIDIA T4 datasheet (nvidia.com/en-us/data-center/tesla-t4: "FP32 8.1 TFLOPS", "320+ GB/s"). Not run here; label "spec, not measured" |
| T4 fp16, spec | 65,000 | 320 | same page ("65 FP16 TFLOPS" mixed precision). Not run here |
| H100 SXM fp32, spec | 67,000 | 3,350 | NVIDIA H100 page (nvidia.com/en-us/data-center/h100: "FP32 67 teraFLOPS", "3.35TB/s"). Not run here |
| H100 SXM fp16 tensor, spec (dense) | 989,500 | 3,350 | same page lists 1,979 TFLOPS "with sparsity"; the dense figure used here is half of it, 989.5 TFLOPS (a derived value: say so in the label) |
Each preset shows its source in a caption line under the plot. **Things the reader should discover** (caption or nowhere, not extra UI): on every preset the vector add sits far left of the ridge; the H100's ridge is further right than the 3060's fp32 ridge, so more operations are memory-bound there; switching the 3060 from fp32 to fp16 moves the ridge from 28.2 to 80.3.
**Accessibility and layout:** works at 360 px width; every control is a labelled native input (range sliders on a log scale with an `<output>`); no information only in colour; keyboard-operable point.
