# Review 4.1 · Why GPUs: Compute, Memory and the Roofline

Answer in writing, in your own words. Hints are below each question; answers are in the Instructor Companion, not here. Questions marked **(lab)** need your Lab 4.1 notebook.

## Questions

**1. Concept.** A colleague says "our GPU has 3,584 cores and a CPU has 10, so the GPU should run every Python function 358 times faster". Give two reasons, one from the design of the lanes and one from the workload, why this is wrong. Then say what the surplus of resident threads (the 3060 holds up to 43,008 for 3,584 lanes) is for.

> Hint: think about latency against throughput, about what one lane can do compared with one CPU core, and about what a warp does while its memory read is in flight.

**2. Trace.** A GPU lists 20 TFLOP/s of float32 compute and 500 GB/s of memory bandwidth. (a) What is its ridge point? (b) A kernel computes `z = x * y + 1` on float32 vectors: count the FLOP and the bytes per element, and find its intensity. (c) What is the fastest this kernel can possibly run, in GFLOP/s, and which roof sets that limit? (d) For which square matrix size `n` does a float32 multiply, moving each matrix once, reach the ridge?

> Hint: the ridge is peak compute divided by bandwidth. For (b), `x * y + 1` is two operations per element and three arrays cross the bus (read `x`, read `y`, write `z`). For (d), use intensity `n / 6` for float32.

**3. Read this diagram.** In the roofline chart (diagram 4.1-07), find the points for the vector add and for the float16 matrix multiply at `n = 8,192`. Which roof limits each? How far is each from its roof? Then pick the float32 multiply at `n = 256`: it is right of the ridge, yet far below the roof. List two reasons the roofline cannot see.

> Hint: the roofline is an upper bound, not a prediction. Ask how big a 256 × 256 multiply is next to the launch floor of Part 5 and next to the 28 SMs of the chip. Also ask how each of the two roofs was built: if a roof is defined by the very point you are checking, what does "how far from the roof" tell you?

**4. Concept.** `y = gelu(x * 2 + 1)` written as three operations is 3.00 times slower than the fused version on a large tensor, and both run at the same GB/s. Explain why the speed-up is 3 and not some other number, and why the *bandwidth* did not change. Why does the same fusion lose at 65,536 elements?

> Hint: count the bytes per element for three kernels and for one. Then compare what a launch costs with how long 65,536 floats take to read at 336 GB/s.

**5. Debug (lab).** In failure playground 7a, person 1 reports a speed above the chip's peak and person 2's code raises an error. For each: what did the timer measure, and what one-line change fixes it? Why is the error the better outcome?

> Hint: where does `bench()` call `synchronize` or `end.synchronize()`, and what does a launch return to Python?

**6. Debug (lab).** In playground 7b, exp, tanh and erf each take the same time as `x + 1`. (a) Compute the intensity of each with the FLOP count you think each costs. (b) Compare it with the ridge. (c) Name one change that *would* make a step like this faster, and say what it does to the bytes.

> Hint: use the upper bound from the chapter, 30 FLOP on 8 bytes. A change that speeds up a memory-bound kernel must change how many bytes it moves, or how many kernels move them.

**7. Design.** You must serve a 3-billion-parameter model on this GPU. Estimate its best-case tokens per second at batch 1 in float16, from the *measured* bandwidth and from the spec-sheet bandwidth. Then say what happens to the time per step when you serve 64 users at once, using your measurement in notebook section 3c, and what would change if the weights were stored in 4 bits.

> Hint: bytes of weights read per token divided by bandwidth gives seconds per token. The batch-64 step in Lab 4.1 moves the same weights once for 64 vectors; check the flat part of your time-against-`b` curve and the batch where the ridge says it must end. Note that a real model step also reads the KV cache and runs other layers, so the single-matrix curve is an upper bound on how flat a whole-model step will look.

**8. Design (lab).** A teammate benchmarks a new kernel by timing its first call once on a 10,000-element tensor and concludes "it is 50 times slower than PyTorch's". List four things wrong with the measurement and write the corrected recipe in five steps.

> Hint: playgrounds 7a to 7c and part 3 of the lab. Think about warm-up, repetitions, synchronisation, the size of the tensor against the L2 cache, and the launch floor.

## Checkable lab outputs

Compare these with your notebook before you move on (the book's RTX 3060 values; yours will differ, so check the relations):

- best sustained copy or add bandwidth: `≈ 336 GB/s`, about 93 % of the 360 GB/s spec; a copy small enough to fit the 2.25 MiB L2 is limited by the launch floor, not by memory, and its "GB/s" can read above the spec figure (`570.5 GB/s` at 2 MiB moved is just 2 MiB ÷ 3.68 µs)
- spec ridge `35.4 FLOP/byte`; measured float32 ridge `28.2`, float16 ridge `80.3`
- matmul `n = 4096`: `≈ 7,400 GFLOP/s` float32 and `≈ 26,200 GFLOP/s` float16
- fusion of `gelu(x * 2 + 1)` on 67,108,864 floats: `3.00 ×` faster, and for the five-operation softmax `≈ 4.06 ×`
- one tiny operation: a few microseconds (`5.73 µs` back to back in the book's final run), and the same time for 1,000 elements
- weights times batch (8,192 × 8,192, float16): `0.3975 ms` at `b = 1`, `0.4589 ms` at `b = 64`, `0.7358 ms` at `b = 128`
- a fresh process spends far longer on its first small matmul than on the second, and longer still on a first compiled call (the book's run printed both, not saved: compare only the relation); break-even = compile time ÷ saving per call, and the book's saving of `0.205 ms` per call (`2^22` elements, `0.308` against `0.103 ms`) means about `4,900` calls per second of compile time
