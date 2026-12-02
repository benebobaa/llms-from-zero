# Review 5.1 · The Training Loop at Scale: Memory, Precision, Accumulation

Answer in writing, in your own words. Hints are below each question; answers are in the Instructor Companion, not here. Questions marked **(lab)** need your Lab 5.1 notebook.

## Questions

**1. Concept.** A teammate says "a 7-billion-parameter model is only 14 GB in `bfloat16`, so it will easily train on a 24 GB GPU once we turn on mixed precision". Explain why that is wrong by listing every persistent tensor stored per parameter under AdamW mixed precision, its size in bytes per parameter, and the resulting static memory total in GB (`1 GB = 10⁹ bytes`). Does switching from PyTorch `autocast` (`4 + 4 + 8`) to the ZeRO layout (`2 + 2 + 4 + 8`) lower that static total?

> Hint: count weights, gradients, `fp32` master copy, and both AdamW moments (`m` and `v`). Then compare `16 × 7 × 10⁹` against 24 GB—even before activations.

**2. Trace.** Consider a Transformer with `N = 124,439,808` parameters (GPT-2 small: `L = 12`, `d = 768`, `H = 12`, `V = 50,257`) trained in `bf16` autocast with AdamW at `B = 8`, `T = 1,024`, using SDPA (no eager attention matrix). (a) Compute the exact static memory bill in GB (`1 GB = 10⁹ bytes`). (b) Estimate the Transformer block activations using `19 · L · B · T · d · b_act` without checkpointing, and `(L + 19) · B · T · d · b_act` with per-block checkpointing. (c) Add the uncheckpointed logits and logit gradients (`B · T · V · 10` bytes in `bf16` autocast). Which component is largest *after* turning on checkpointing?

> Hint: `b_act = 2` bytes for `bf16`. Compare your logits number with Ch 2.3's table (`8 × 1,024 × 50,257`).

**3. Read this diagram.** Look at the measured activation-growth chart (diagram `ch-5-1-03`) and the measured configuration chart (`ch-5-1-07`). (a) In `ch-5-1-03`, why does the eager `fp32` curve bend sharply upward between `T = 512` and `T = 1,024` while SDPA `fp32` stays nearly straight? Compute the size of the extra tensor saved by eager attention at `B = 4, H = 8, L = 8, T = 1,024`. (b) In `ch-5-1-07`, compare `bf16 + accum (4×4)` against `bf16 + ckpt`: which uses less VRAM, which runs faster, and why did `bf16 + accum + ckpt` still beat plain `fp32` on speed?

> Hint: for (a), compute `L × B × H × T² × 4` bytes and compare with `2,588.23 − 1,504.02 MB`. For (b), think about why `bf16` Tensor Cores gave a `2.71×` head start over `fp32`.

**4. Concept.** Explain in two separate paragraphs: (a) why pure `bfloat16` training without `fp32` master weights stalls when learning rates are small, citing the spacing (`eps`) of `bfloat16` at `1.0`; and (b) why `float16` needs dynamic loss scaling (`GradScaler`) while `bfloat16` does not.

> Hint: check `torch.finfo(torch.bfloat16).eps` (`2⁻⁷`) and compare `−10⁻⁴` to half a ULP at `1.0`. For (b), compare the smallest positive normal and subnormal of `float16` (`2⁻¹⁴`, `2⁻²⁴`) against `bfloat16` (`1.175 × 10⁻³⁸`).

**5. Debug (lab).** In failure playground 7a, at loss `0.02379`, `18.09 %` of the `fp32` reference gradients have `|g| < 2⁻²⁴`, yet unscaled `fp16` autocast produces **`27.31 %`** exact-zero gradients. Propose a reason why the zero fraction in `fp16` is *higher* than `18.09 %`, and say how you would test it. Show the code change using `torch.amp.GradScaler` that brings the zero-gradient fraction back to `0.00 %`, and explain what `GradScaler` does if its scale factor `S` is temporarily too large.

> Hint: small values can be lost in two places: intermediate *activation* gradients flowing backward through 8 layers in `fp16`, and the `fp16` result of the matrix multiply that forms each weight gradient before it is cast to `fp32`.

**6. Debug (lab).** In failure playground 7b, forgetting `/ 8` raised the step-0 gradient norm from `5.243` to `41.940` and made SGD unstable. (a) Prove algebraically why dividing each micro-batch loss by `K` makes the accumulated gradient equal to the full-batch gradient. (b) In your notebook, replace `SGD` with `AdamW` (with and without `clip_grad_norm_(..., 1.0)` and `weight_decay = 0.1`): explain why AdamW masks the bug, whether clipping changes the losses or only the printed norm, and whether weight decay changes anything.

> Hint: look at `m / (√v + ε)` when every gradient is multiplied by a constant `K`, then look at `‖g‖₂` against a fixed `max_norm = 1.0`.

**7. Debug (lab).** Failure playground 7c crashed on the RTX 3060 with: `CUDA out of memory. Tried to allocate 1024.00 MiB ... 10.40 GiB is allocated by PyTorch, and 246.47 MiB is reserved by PyTorch but unallocated.` (a) Is this fragmentation or genuine exhaustion? Quote the numbers from the error and compare them with the request, and use the maximum batch from Lab 5.1. (b) Show that a `[B, T, V]` tensor in `SmallGPT` (`B = 64, T = 512, d = 512, L = 8, V = 8,192, fp32`) is **1,024.00 MiB**, name the other tensors of the step with that size, and argue which of them most likely failed. (c) Give two fixes that keep the effective batch size at `64` and the model unchanged, and estimate the new peak VRAM for each.

> Hint: multiply `64 × 512 × 8,192 × 4` and divide by `1024²`. Add free and reserved-unallocated memory and compare with `1,024 MiB`; then count how many `1 GiB` tensors must be alive.

**8. Design.** You are given a single 80 GB GPU to train a 1.3 B-parameter Transformer (`L = 24, d = 2,048`) at sequence length `T = 4,096` with a target global batch size of `512` sequences (`2.1 M` tokens/step). Write the ordered checklist of the techniques from this chapter you turn on first, second, third, and fourth, stating for each one what it saves and what it costs. Then explain what changes when your team scales the model from `1.3 B` to `13 B` parameters on that same 80 GB GPU.

> Hint: separate free wins (faster + less memory) from compute trades and from the static `16N` wall (`16 × 13 × 10⁹`).

## Checkable lab outputs

Compare these with your notebook before you move on (RTX 3060 12 GB values; exact peak MB and timings differ on other GPUs, while the ratios and precision checks must match):

- `SmallGPT` (`d = 512, L = 8, H = 8, V = 8,192, T = 512`): `29,676,544` parameters; measured static state `483.21 MB` (`16.283 B/param`) vs `474.82 MB` (`16.000 B/param`) formula
- master-weights stall test (`w = 1.0`, 1,000 steps of `−10⁻⁴`): pure `bf16` = `1.000000`, pure `fp16` = `1.000000`, `fp32` master = `0.899983`
- activation growth at `B = 4, T = 1,024`: eager `fp32` `2,588.23 MB` vs SDPA `fp32` `1,504.02 MB` vs SDPA `bf16` `959.81 MB`
- `B_eff = 16, T = 512`: `fp32` `3,622.6 MB` (`290.24 ms`) → `bf16` `2,472.4 MB` (`107.19 ms`, `2.71×` faster) → `bf16 + accum (4×4)` `1,058.8 MB` (`123.46 ms`) → `bf16 + ckpt` `1,331.5 MB` (`127.68 ms`) → `bf16 + accum + ckpt` `734.5 MB` (`147.48 ms`)
- largest batch on 12 GB (`T = 512`): `fp32` `54`, `bf16` `82`, `fp32 + ckpt` `140`, `bf16 + ckpt` `185`
- accumulation equivalence (`B = 16` vs `4 × 4`, `T = 128`): `max_abs_diff = 9.499 × 10⁻⁸` (`fp32`) and `7.706 × 10⁻⁴` (`bf16`)
- playground 7a (`loss = 0.02379`): `27.31 %` exact-zero block grads in unscaled `fp16`, `0.00 %` in `bf16`
- playground 7b (`K = 8`, SGD `lr = 0.08`): `full_batch_16` and `accum_8_scaled` both reach `0.7682` at step 25 (`|g| = 5.243` at step 0); `accum_8_UNSCALED` starts at `|g| = 41.940`, spikes (`9.7652` at step 8, `7.6253` at step 10) and ends at `3.8597` (the per-step trace is a CPU rerun)
