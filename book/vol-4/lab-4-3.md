# Lab 4.3 · Triton and FlashAttention

**Goal:** write a fused row-wise softmax kernel in Triton and measure its memory bandwidth against unfused PyTorch and `torch.softmax`; build online softmax and tiled attention by hand in plain PyTorch to verify exactness; run a minimal Triton FlashAttention forward kernel; measure time and peak VRAM of naive attention versus PyTorch's FlashAttention backend (`scaled_dot_product_attention`) until naive runs out of memory; and break the code three ways.

**Time:** about 2.5 hours. **Runs on:** an NVIDIA GPU with Triton (the book's numbers come from an Ampere RTX 3060; a T4 was not tried, and which GPUs Triton supports was not checked here, so a T4 or Kaggle GPU may need changes). Without a CUDA GPU, the online-softmax, tiled-attention, analytical IO, and precision cells still run cleanly on CPU while Triton and CUDA benchmark cells skip with a note; use a GPU for the real lab.

**Versions tested:** the book's numbers come from the `ai` machine: NVIDIA GeForce RTX 3060 12 GB (compute capability 8.6, driver 580.178.04), Python 3.12.3, PyTorch 2.15.0+cu132 (CUDA runtime 13.2), Triton 3.9.0, matplotlib 3.11.2, Linux, executed headless on 2026-11-30. The CPU fallback path (GPU/Triton cells skipped) was also executed on an Apple Silicon laptop (macOS arm64), Python 3.12.10, PyTorch 2.15.0, matplotlib 3.11.2. Not run here: a T4 for this lab (Lab 4.1 was run on one). A T4 is Turing `sm_75`; PyTorch's selection code requires `sm_80` or newer for the FlashAttention backend, so there SDPA would use the memory-efficient attention backend (not run); your times will differ, and checking which backend runs is part of the exercise.

{{diagram lab-4-3-01.jsx | What you will build}}

{{notebook notebooks/lab-4-3-triton.ipynb | Lab 4.3 · Triton and FlashAttention}}

## Steps

The notebook walks through each step with code you run and modify. In outline:

1. **Predict first.** Write down your predictions for the fused softmax speed-up, the online-softmax rescaling factor, the GiB size of one `[4, 12, T, T]` attention matrix at `T = 4,096` and `8,192`, whether FlashAttention cuts FLOPs or bytes, and whether `torch.equal` passes in float16.
2. **Triton fused softmax.** Write the 16-line `@triton.jit` row-wise softmax kernel, check it against `torch.softmax` on both power-of-two (`4,096 × 4,096`) and non-power-of-two (`1,024 × 3,000`) matrices, and benchmark naive 5-op PyTorch, `torch.softmax`, and Triton across six widths (`512` to `8,192`) → `data/lab-4-3-triton/softmax.csv`.
3. **By hand: online softmax and tiled attention.** Trace every intermediate number on `[2.0, 1.0]` + `[4.0, 0.0]` with `v = [10, 20, 30, 40]`, then build `online_softmax_1d` and `tiled_flash_attention_ref` in plain PyTorch and verify exactness against naive attention in float32 (runs on CPU and GPU).
4. **Minimal Triton FlashAttention forward kernel (optional).** Turn the tiled PyTorch loop into a ~70-line Triton forward kernel using `tl.dot`, online `(m_i, l_i, acc)` rescaling, and causal block skipping; check it against PyTorch SDPA and float32 ground truth.
5. **Measure attention scaling (`T = 512 … 16,384`).** Print the analytical IO table (`data/lab-4-3-triton/io-model.csv`), verify that `SDPBackend.FLASH_ATTENTION` runs on your GPU, then time and measure peak VRAM (`torch.cuda.max_memory_allocated`) for naive attention, PyTorch SDPA, and our Triton kernel until naive hits OOM → `data/lab-4-3-triton/attention-bench.csv`, plus two side-by-side plots.

## Checkpoint

On the book's RTX 3060 your run prints these lines (your GPU's times will differ; the *relations* below should hold on a recent NVIDIA GPU):

```text
4096 | naive 1.6449 ms (81.6 GB/s eff) | torch 0.4276 ms (313.9 GB/s) | triton 0.4045 ms (331.8 GB/s, 4.07 x)
8192 | naive 3.2336 ms (83.0 GB/s eff) | torch 0.8114 ms (330.8 GB/s) | triton 0.8076 ms (332.4 GB/s, 4.00 x)
o_online = 27.489343, |o_online - o_full| = 0.00e+00
T= 4096 | naive       64.0502 ms | peak 3192.2 MiB (extra 3120.1 MiB) |  1.61 TFLOP/s
T= 4096 | sdpa_flash   4.3772 ms | peak   96.9 MiB (extra   24.8 MiB) | 23.55 TFLOP/s
T= 4096 | triton_flash 4.4506 ms | peak   96.1 MiB (extra   24.0 MiB) | 23.16 TFLOP/s
T= 8192 | naive       OOM
T= 8192 | sdpa_flash  16.9569 ms | peak  193.6 MiB (extra   49.5 MiB) | 24.32 TFLOP/s
T=16384 | sdpa_flash  66.8584 ms | peak  387.1 MiB (extra   99.0 MiB) | 24.67 TFLOP/s
```

The fused-softmax error lines and the Triton-against-SDPA error line are not in the block above: the book's GPU printouts of those were not saved, so no values are quoted. Expect the softmax differences against `torch.softmax` near `float32` rounding, and the Triton FlashAttention difference against SDPA near `float16` rounding. For the tiled PyTorch attention (`2×4×256×64`, `float32`), a CPU rerun gives `max abs diff = 3.28e-07` non-causal and `5.36e-07` causal (`data/lab-4-3-triton/reruns/accuracy_cpu-output.txt`).

You are done with the measuring part when:

- your Triton fused softmax matches `torch.softmax` to `~1e-7` or better (including on non-power-of-two widths) and runs roughly 4 × faster than the 5-op baseline, near your GPU's measured bandwidth ceiling;
- your online softmax and tiled PyTorch attention match full attention to `~1e-6` in float32 (exact to float rounding);
- your attention benchmark shows naive peak VRAM growing as `T²` until it hits OOM, while SDPA FlashAttention and the Triton kernel grow linearly in `T` and push achieved TFLOP/s dramatically higher.

**Printed by the book's GPU run but not saved to a file.** The notebook prints these values; no file under `data/` holds them, so they could not be re-checked and the chapter no longer quotes them. Compare your run with the relation, not the digits: the largest differences between Triton and `torch.softmax` were `2.79e-09` (`4,096 × 4,096`) and `1.86e-09` (`1,024 × 3,000`), against `3.73e-09` for the 5-op naive softmax; the tiled PyTorch attention differed from naive by `4.77e-07` (non-causal); Triton FlashAttention against SDPA by `4.88e-04`; in playground 8c, `322,421 / 524,288` elements differed (up to `1.95e-03`), with `max |sdpa - fp32| = 9.76e-04` (mean `2.62e-05`) against `max |naive - fp32| = 1.73e-03` (mean `4.69e-05`). The CPU reruns saved under `data/lab-4-3-triton/reruns/` are the checked numbers.

## Explore

The notebook's Explore table has six knobs: softmax row width (`n_cols` up to `65,536`: where does loading a full row into SRAM hit a limit?), `num_warps` in `softmax_kernel` (`2, 4, 8, 16`), chunk size `block_c` in `tiled_flash_attention_ref` (`16, 32, 64, 128`), `is_causal` (`False` vs `True`: why does causal speed up FlashAttention by nearly 2 × while barely moving naive?), `dtype` in SDPA (`float32` vs `float16` vs `bfloat16`: which backend runs for float32, and what happens to peak VRAM?), and Triton FlashAttention tile sizes (`block_m`, `block_n`). For each knob, write one sentence: *what changed, and why*.

## Failure playground

| | Break | Symptom you will see | What you learn |
| --- | --- | --- | --- |
| 8a | remove the `exp(m_old - m_new)` rescaling factor from online softmax | no crash, no `NaN`, yet `l` is almost twice too large (`2.386` vs `1.203`) and output `o` is off by `7.34`; the effective weights still sum to 1, so a sum-to-1 check passes | why every earlier chunk must be rescaled when the running max rises |
| 8b | run `naive_attention` on `B = 4, H = 12, T = 8,192, d = 64` (only `144 MiB` of inputs) | `CUDA out of memory. Tried to allocate 6.00 GiB` — while SDPA finishes the exact same tensors in `193.6 MiB` | how `O(T²)` intermediates blow up VRAM long before inputs do |
| 8c | assert `torch.equal(naive_fp16, sdpa_fp16)` in a unit test | `False` (a CPU rerun: `326,137 / 524,288` elements differ up to `1.95e-03`; the GPU count was not saved), yet `sdpa_fp16` is *closer* to float32 than `naive_fp16` (mean error about 1.75 times smaller in the CPU rerun) | floating-point non-associativity, fp32 on-chip accumulation, and testing with `torch.allclose` |

Diagnose each failure in writing before fixing it: symptom, root cause, evidence that convinced you, and fix. Review 4.3 has hints.
