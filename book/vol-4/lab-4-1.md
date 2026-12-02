# Lab 4.1 · Measure Your GPU and Draw its Roofline

**Goal:** measure your GPU's memory bandwidth, matrix-multiply speed, launch cost and the gain from fusing an elementwise chain, put every measurement on one roofline, and break the measurements three ways.

**Time:** about 2.5 hours. **Runs on:** a free Kaggle or Colab GPU (T4) or any NVIDIA GPU. Without a GPU every cell still runs on CPU or the Apple GPU with smaller sizes, but the roofline is a GPU story: use a GPU for the real lab.

**Versions tested:** the book's numbers come from the `ai` machine: NVIDIA GeForce RTX 3060 12 GB (compute capability 8.6, driver 580.178.04), Python 3.12.3, PyTorch 2.15.0+cu132 (CUDA runtime 13.2), Triton 3.9.0, Nsight Compute 2025.3.1, Linux, executed headless on 2026-11-30. The CPU path (GPU-only cells skipped) was also executed on an Apple M1 laptop, Python 3.12.10, PyTorch 2.15.0. Also run end to end on Google Colab (Tesla T4, PyTorch 2.14.1+cu130) on 2026-11-30: every cell ran, and the best matmuls reached 3,904.5 GFLOP/s in float32 (48.0 % of the T4's 8,140.8 GFLOP/s spec) and 22,503.8 GFLOP/s in float16. The chapter's numbers stay the 3060's; yours will differ, and the difference is part of the exercise.

{{diagram lab-4-1-01.jsx | What you will build}}

{{notebook notebooks/lab-4-1-roofline.ipynb | Lab 4.1 · Measure your GPU and draw its roofline}}

## Steps

The notebook walks through each step with code you run and change. In outline:

1. **Predict first.** Write down the arithmetic intensity of a vector add, the ridge point of your GPU, the bandwidth you expect for a 1 GiB copy, the matrix size where a multiply stops being memory-bound, the speed-up of fusing three operations into one, and the launch time of one tiny operation.
2. **Read the spec sheet from the driver.** SM count, lanes per SM, memory bus and clock, L2 size, shared memory; compute peak FLOP/s and bandwidth, then the ridge point. Work out the worked-intensity table by hand.
3. **Build a timer you can trust.** `bench()`: warm up, size the loop to last at least 30 ms, time it with CUDA events, repeat seven times, take the median.
4. **Measure** (each step saves a CSV in `data/lab-4-1-roofline/`):
   - **a.** copy and add on tensors from 4 K to 256 M elements: achieved GB/s;
   - **b.** matrix multiply, float32 and float16, `n` from 64 to 8,192: GFLOP/s, plus which kernel cuBLAS picks;
   - **c.** weights times a batch of vectors, `b` from 1 to 512: where does the time per step start to grow?
   - **d.** the cost of launching one tiny operation, three ways;
   - **e.** `gelu(x * 2 + 1)` and a five-operation softmax, unfused against `torch.compile`d.
5. **Place every measurement on one roofline** and check that no point is above its roof.
6. **Optional: ask the profiler.** `ncu` on four kernels reports the bytes that really crossed the memory bus.

## Checkpoint

On the book's RTX 3060 your run prints these lines (your numbers will differ; the *relations* below should hold on a recent NVIDIA GPU, with the small-batch exception in the last-but-one bullet):

```text
copy 2^28 elements: 333.1 GB/s (92.5 % of spec 360)
add  2^28 elements: 336.2 GB/s (93.4 % of spec)
matmul float32 n=4096: 7,416.0 GFLOP/s
matmul float16 n=4096: 26,192.0 GFLOP/s
launch python_issue_per_op: 5.80 us
launch back_to_back_per_op: 5.73 us
launch roundtrip_with_sync: 13.20 us
launch one_op_on_1000_elements: 5.68 us
points above their roof (> 105 %): none
```

and, from the fusion step on 67,108,864 floats, the unfused chain at 4.848 ms against 1.616 ms fused (3.00 ×). You are done with the measuring part when:

- the best copy or add bandwidth is a large fraction of the spec-sheet figure and never above it for tensors much larger than the L2 cache (small tensors can read above it: their time is the launch floor, so the GB/s column only reflects the size);
- float32 matmul at a large `n` reaches a good share of the spec peak and float16 is several times faster still;
- the fused chain is faster than the unfused one by about the ratio of bytes moved (24 ÷ 8 = 3) once the tensor is large;
- a launch costs microseconds, not nanoseconds, and one operation on 1,000 elements costs the same as one on 1 element;
- the weights-times-batch time stays almost flat for small `b` (on the book's 3060 in `float16` from `b = 1`; in `float32` and on the Colab T4 the step from `b = 1` to `b = 2` is already visible, so start the flat part at `b = 2`), and you can say at which `b` it starts to grow and why;
- no point on your roofline lies above its roof.

**Printed by the book's GPU run but not saved to a file.** The notebook prints these values, but no file under `data/` holds them, so they could not be re-checked and the chapter no longer leans on them. Compare your run with the relation, not the digits: the first `512 × 512` multiply in a fresh process took `154 ms` against `0.107 ms` for the second; the first call of the compiled chain took `1.42 s` (with the saved `0.205 ms` saving per call, about `6,900` calls to break even); in playground 7b, `exp`, `tanh` and `erf` on `2^26` floats took `1.614 ms` each (`332.6` to `332.7 GB/s`); `nvidia-smi` showed an SM clock of `1,935 MHz` right after the matmul sweep.

## Explore

The notebook's Explore table has seven knobs: tensor size (where does the bandwidth curve bend, and what does that size say about a cache?), dtype (float16 add: GB/s and elements per second), matmul size (why can an odd size run slower than a power of two?), TF32 (what do you gain and what do you give up?), the batch size in the weights-times-batch step at two matrix sizes (does the knee move?), the length of the elementwise chain (fused and unfused), and fusion at tiny sizes (does it still help?). For each, write one sentence: *what changed, and why*. Several answers connect forward: the batch knee is the heart of Vol 6, and the fusion result is the opening of Ch 4.3.

## Failure playground

| | Break | Symptom you will see | What you learn |
| --- | --- | --- | --- |
| 7a | time a GPU matmul with a plain stopwatch, then with events whose result is read too early | a speed far above the chip's peak, and a `RuntimeError` from `elapsed_time` | what an asynchronous launch costs the clock; where `synchronize` must go |
| 7b | replace `tanh` with "cheaper maths" to speed up an elementwise kernel | five operations with very different FLOP counts take the same time | a memory-bound kernel is limited by bytes: compute the intensity and compare it with the ridge |
| 7c | time the first call of a matmul and of a compiled function | a first call far slower than the second | warm-up, compilation, and the break-even number of calls |

Diagnose each one in writing before you fix it: the symptom, the cause, the evidence that convinced you, the fix. Review 4.1 has hints.
