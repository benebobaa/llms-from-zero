# Lab 5.1 · Training Memory, Mixed Precision, Accumulation and Checkpointing

**Goal:** measure where GPU memory goes during GPT training (weights, gradients, AdamW state, activations), compare `fp32`, `bf16` autocast, gradient accumulation, and activation checkpointing on both peak VRAM and step time, find the largest batch that fits for each, verify gradient accumulation numerically, and diagnose three real training failures.

**Time:** about 2.5 hours. **Runs on:** an NVIDIA GPU (free Kaggle or Colab T4, or any RTX/data-centre GPU; the book's measurements come from an RTX 3060 12 GB). The `bf16` speed-up needs Ampere or newer; a T4 has no native `bf16`, so there the speed relations below will not hold (not run here), and the `fp32` `B = 64` step of playground 7c (about `12.8 GB` by the chapter's formula) fits on its 15 GB, so raise `B` until it fails. Without a CUDA GPU, every cell still runs on CPU or Apple `mps` using a smaller GPT config (`d = 128`, 4 layers) and skips the CUDA VRAM sweeps cleanly so you can run the memory estimator, precision experiments, accumulation equivalence check, and failure playgrounds on any laptop.

**Versions tested:** the book's GPU numbers come from the `ai` machine: NVIDIA GeForce RTX 3060 12 GB (`11.63 GiB` reported to CUDA, compute capability `8.6`, driver `580.178.04`), Python `3.12.3`, PyTorch `2.15.0+cu132` (CUDA `13.2`), matplotlib `3.11.2`, Linux `x86_64`, executed headless on 2026-11-30. The non-CUDA path (CPU and `mps`, CUDA-only VRAM sweeps skipped) was also executed headless on an Apple M1 laptop, macOS `arm64`, Python `3.12.10`, PyTorch `2.15.0`, matplotlib `3.11.2` on 2026-11-30. Not run here: T4 (no native `bf16`; use `fp16` + `GradScaler`) and Hopper/Ada FP8.

{{diagram lab-5-1-01.jsx | What you will build}}

{{notebook notebooks/lab-5-1-memory.ipynb | Lab 5.1 · Training memory, mixed precision, accumulation and checkpointing}}

## Steps

The notebook walks through each step with code you run and modify. In outline:

1. **Predict first.** Write down your estimates for the static memory bill of a 29.7 M-parameter GPT under AdamW, whether activations dominate at `B = 16, T = 512`, how `bf16` autocast affects static vs activation memory and step time, how close `4 × 4` accumulated gradients will be to `B = 16`, and how much activation checkpointing slows a step.
2. **Build by hand: GPT, memory estimator, and 16-bit arithmetic.** Define `SmallGPT` (`d_model = 512`, `8` layers, `8` heads, `vocab_size = 8,192`, tied `lm_head`, `29,676,544` parameters), implement `estimate_memory_bytes(...)`, query `torch.finfo` for `fp32`/`bf16`/`fp16`, and watch pure 16-bit weights stall at `1.000000` across 1,000 updates of `−10⁻⁴` without `fp32` master weights.
3. **Measure on the GPU** (each sweep saves a CSV under `data/lab-5-1-memory/`):
   - **a. Static memory breakdown (`components.csv`):** read `torch.cuda.memory_allocated()` after loading weights, after `.backward()`, and after `AdamW.step()`, and compare against `4 + 4 + 8 = 16 B/param`.
   - **b. Activation growth vs `T` (`activation-growth.csv`):** sweep `T = 128, 256, 512, 1,024` at `B = 4` for eager `fp32`, SDPA `fp32`, and SDPA `bf16`, and compare against the analytical estimate.
   - **c. Six training configurations (`configs.csv`):** measure static memory, activations, peak VRAM, step time (CUDA events, median of 7 steps after 2 warm-up steps), and tokens/s at fixed effective batch `B_eff = 16, T = 512`.
   - **d. Largest batch on 12 GB (`max-batch.csv`):** binary search for the exact largest micro-batch `B` that runs without OOM for `fp32`, `bf16`, `fp32 + ckpt`, and `bf16 + ckpt`.
   - **e. Accumulation equivalence (`accum-equiv.csv`):** compare `B = 16` in one pass against `4 × 4` accumulated micro-batches in `fp32` and `bf16`.
4. **Plot** peak VRAM vs step time across configurations, and activation growth (linear SDPA vs quadratic eager).

## Checkpoint

On the book's RTX 3060 12 GB, your run prints these lines (exact peak MB and times vary across GPUs and PyTorch versions; the relations should hold on any Ampere-or-newer NVIDIA GPU):

```text
Static memory breakdown for SmallGPT (N = 29,676,544):
  weights_fp32        formula 118.71 MB  |  measured 119.75 MB  (4.035 B/param)
  gradients_fp32      formula 118.71 MB  |  measured 120.80 MB  (4.071 B/param)
  adamw_states_fp32   formula 237.41 MB  |  measured 242.66 MB  (8.177 B/param)
  total_static        formula 474.82 MB  |  measured 483.21 MB  (16.283 B/param)
```

```text
config               | micro acc |  static      act     peak |      ms     tok/s
----------------------------------------------------------------------------------
fp32                 |    16   1 |   488.6   3134.1   3622.6 |  290.24  28,224.8
fp32 + ckpt          |    16   1 |   481.2   1119.7   1601.0 |  348.83  23,484.3
bf16                 |    16   1 |   491.7   1980.6   2472.4 |  107.19  76,428.5
bf16 + accum (4x4)   |     4   4 |   485.4    573.3   1058.8 |  123.46  66,351.9
bf16 + ckpt          |    16   1 |   481.2    850.2   1331.5 |  127.68  64,159.1
bf16 + accum + ckpt  |     4   4 |   483.9    250.6    734.5 |  147.48  55,545.1
```

```text
config         | max B OOM B |   peak MB    res MB |  ms/step      tok/s
--------------------------------------------------------------------------
fp32           |    54    55 |   11355.4   12088.0 |   902.36   30,639.7
bf16           |    82    83 |   10915.4   12205.4 |   493.85   85,013.6
fp32 + ckpt    |   140   141 |   11222.1   11624.5 |  2893.59   24,772.0
bf16 + ckpt    |   185   186 |   11525.2   12301.9 |  1317.45   71,896.4
```

```text
Accumulation check (fp32): loss_big=9.110210, loss_accum=9.110211, max_abs_diff=9.499e-08, rel_diff=1.260e-06
Accumulation check (bf16): loss_big=9.110168, loss_accum=9.110168, max_abs_diff=7.706e-04, rel_diff=1.025e-02
```

You are done with the build and measurement part when:

- your measured static breakdown matches `4 + 4 + 8 = 16 B/param` within a few percent;
- pure `bf16` and `fp16` weights stall at `1.000000` in the master-weights test while `fp32` reaches `0.899983`;
- `bf16` autocast is both faster and lower-memory than `fp32` (on Ampere or newer), and eager attention grows faster than SDPA as `T` doubles to `1,024`;
- `bf16 + accum (4×4)` matches `B = 16` gradients to `~10⁻⁷` in `fp32` while slashing activation memory;
- activation checkpointing trades roughly +20 % step time for a large drop in activation memory and a >3× larger maximum batch size (`fp32` → `bf16 + ckpt`).

## Explore

The notebook's Explore table has five knobs: swapping `AdamW` for `SGD` (with and without momentum), raising `vocab_size` from `8,192` to GPT-2's `50,257`, selective checkpointing of only half the blocks, sweeping `accum_steps` from `1` to `16` at fixed `B_eff = 16`, and doubling `T` to `1,024` while halving `B` to `8` (same tokens per step) under SDPA vs eager attention. For each, write one sentence on *what changed and why*.

## Failure playground

| | Break | Symptom you will see | What you learn |
| --- | --- | --- | --- |
| 7a | run `fp16` autocast at low loss (`0.02379`) without `GradScaler` | zero errors, no `NaN`, yet `27.31 %` of block gradients (`6,887,840` of `25.2 M`) silently underflow to exact `0.0` (while `bf16` has `0.00 %`) | why `fp16`'s 5-bit exponent needs dynamic loss scaling, how underflow in the backward pass can compound, and why `bf16` avoids it |
| 7b | accumulate `K = 8` micro-batches without dividing `loss` by `8` | gradient norm is `8.00×` larger (`41.940` vs `5.243`), and SGD training becomes unstable (loss spikes to `9.7652` at step 8, ends at `3.8597` at step 25) instead of matching full-batch (`4.9442 → 0.7682`) | why `loss / K` preserves the mean gradient, why AdamW hides this bug, and why clipping at `1.0` hides it too in this toy while the logged norm stays `8×` too high |
| 7c | run `fp32` at `B = 64, T = 512` on a 12 GB GPU | `torch.OutOfMemoryError: Tried to allocate 1024.00 MiB` (`10.40 GiB` allocated, `246.47 MiB` reserved-unallocated) | how to read PyTorch's allocator message, distinguish fragmentation from real OOM, and work out which of the `[B, T, V]` tensors of the step most likely did not fit |

Diagnose each one in writing before you fix it: the symptom, the cause, the evidence that convinced you, and the fix. Review 5.1 has hints.
