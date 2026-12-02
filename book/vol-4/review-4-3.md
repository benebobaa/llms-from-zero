# Review 4.3 · Triton and FlashAttention

Answer in writing, in your own words. Hints are below each question; answers are in the Instructor Companion, not here. Questions marked **(lab)** need your Lab 4.3 notebook.

## Questions

**1. Concept.** Explain how programming a GPU kernel in Triton differs from writing one in CUDA (Ch 4.2). In Lab 4.3's 16-line `softmax_kernel`, why must `BLOCK_SIZE` be a power of two (what does `tl.arange` require?), and why does `tl.load` fill masked-out lanes with `-float("inf")` instead of `0.0`?

> Hint: compare `tl.program_id(0)` + `tl.arange` against CUDA's `threadIdx` and `__shared__`. Then test what `max` and `exp` would do to padded zeros if every real score in a row were negative.

**2. Trace.** Run online softmax by hand on the four scores `x = [1.0, 3.0, 5.0, 3.0]` with scalar values `v = [2.0, 4.0, 10.0, 6.0]`, split into two chunks `[1.0, 3.0]` and `[5.0, 3.0]`. Compute `(m_1, l_1, õ_1)` after chunk 1, the rescaling factor `α`, `(m_2, l_2, õ_2)` after chunk 2, and the final output `o`. Verify your answer against direct full-row softmax.

> Hint: after chunk 1, `m_1 = 3.0` and `e^(1−3) = e^(−2) ≈ 0.1353`. When chunk 2 raises the max to `m_2 = 5.0`, `α = e^(3 − 5) = e^(−2)`. Multiply both `l_1` and `õ_1` by `α` before adding chunk 2's terms.

**3. Trace.** Take a model with `B = 2` sequences, `H = 16` heads, `d = 64` per head, and context length `T = 8,192` in `float16` (2 bytes per element). (a) How many MiB do `Q, K, V, O` occupy together? (b) How many GiB is *one* `[B, H, T, T]` attention score matrix? (c) Using the bare-minimum 3-kernel standard attention formula (`4 T d + 4 T²` elements per head), how many GiB cross VRAM in one forward pass? (d) Compare that with FlashAttention using `B_r = 128` (`2 T d + (2 d / B_r) T²` elements per head, non-causal, and roughly half that for causal).

> Hint: compute per head first (`T × d × 2 B` and `T² × 2 B`), then multiply by `B × H = 32`. Remember `1 GiB = 1,024 MiB = 2^{30}` bytes.

**4. Read this diagram.** Look at the measured time and peak-VRAM charts (diagrams `ch-4-3-05` and `ch-4-3-06`). (a) Between `T = 2,048` and `T = 4,096`, both naive attention and SDPA FlashAttention take roughly `4 ×` longer when `T` doubles (`4.7 ×` and `3.7 ×` in the data) — yet SDPA is 14.6 × faster at `T = 4,096`. Why do *both* curves scale as `T²` in time while sitting more than an order of magnitude apart? (b) Why does naive's peak-VRAM curve bend steeply upward and stop before `T = 8,192`, while SDPA's peak-VRAM curve stays a straight line all the way to `T = 16,384`?

> Hint: compare total FLOPs (`O(T²)`) against which roof each kernel hits (1.61 TFLOP/s memory-bound vs 23.55 TFLOP/s compute-bound). For (b), ask which tensors live in VRAM at the same time in each implementation.

**5. Concept.** A teammate says "FlashAttention must be doing fewer matrix-multiply FLOPs than standard attention, otherwise it could not run 15 times faster." Explain why this is false (and what FlashAttention actually does with FLOPs in both the forward pass and the backward pass), using Ch 4.1's roofline and the RTX 3060 TFLOP/s numbers from this chapter (which count only the useful causal FLOP).

> Hint: compare `1.61 TFLOP/s` (naive) and `23.55 TFLOP/s` (SDPA FlashAttention) at `T = 4,096` against the RTX 3060's `26.99 TFLOP/s` float16 ceiling and `80.3 FLOP/byte` ridge point. Also recall how the backward pass avoids saving `P`.

**6. Debug (lab).** In failure playground 8a, removing `α = exp(m_old − m_new)` gave `l = 2.386` (instead of `1.203`) and `o = 20.15` (instead of `27.49`) without raising any error or producing `NaN`. (a) Explain algebraically why chunk 1's entries were over-weighted by exactly `e² ≈ 7.39 ×`. (b) Suppose instead that chunk 1 had the larger max (`[4.0, 0.0]` first, `[2.0, 1.0]` second). Would the buggy code still fail on that input, and why is that a dangerous trap for unit tests? (c) A teammate adds the assertion "the attention weights sum to 1" as a regression test. Does it catch the missing `α`? Check with the weights the buggy loop effectively applies.

> Hint: check what `m_new` and `exp(m_old - m_new)` equal when `m_blk <= m_old`. For (c), divide chunk 1's shifted terms (shifted by `m_1`) and chunk 2's (shifted by `m_2`) by the same wrong `l`, and add them up.

**7. Debug (lab).** In failure playground 8c, `torch.equal(naive_fp16, sdpa_fp16)` returned `False` (in the CPU rerun on `326,137` of `524,288` elements, with a max difference of `1.95 × 10⁻³`). Yet `sdpa_fp16` was closer to the `float32` ground truth than `naive_fp16` (CPU rerun: mean error `2.69 × 10⁻⁵` against `4.71 × 10⁻⁵`, about 1.75 times smaller; the max-error ratio varies more from seed to seed). Explain both facts: why two exact algorithms disagree in float16, and a likely reason the tiled kernel ended up *more* accurate. What experiment would test your reason?

> Hint: think about floating-point addition order and about which precision `S`, `P` and `acc` are stored in between steps in naive fp16 versus FlashAttention.

**8. Design (lab).** A production serving engineer switches a transformer from eager attention to `F.scaled_dot_product_attention`, tests it at `T = 512`, and deploys. A week later, requests with `T = 8,192` crash the server with `CUDA out of memory`. Give three distinct mistakes in how `scaled_dot_product_attention` might have been called that would move it off the FlashAttention kernel (say which backend each lands on and what it costs: memory, time, or both), explain which of them can still produce an `O(T²)` allocation and why, and describe the two-step test you would add to CI to catch it before deploy.

> Hint: think about `dtype` (Explore knob 5), custom attention masks, head dimensions, `torch.nn.attention.sdpa_kernel`, and `torch.cuda.max_memory_allocated()`. Which backend accepts `float32`? Which of your three mistakes allocates a `[T, T]` tensor by itself?

## Checkable lab outputs

Compare these with your notebook before you move on (the book's RTX 3060 values; your GPU's times will differ, so check the relations):

- Triton fused softmax (`4,096 × 4,096`, float32): `max |triton - torch|` at float32 rounding (the exact value printed by the book's GPU run was not saved); `0.4045 ms` (`331.8 GB/s`) vs `1.6449 ms` (`81.6 GB/s` eff) for 5-op naive (**4.07 ×** faster) and `0.4276 ms` for `torch.softmax`
- Triton fused softmax (`4,096 × 8,192`, float32): `0.8076 ms` (`332.4 GB/s`, 98.9 % of the 336.2 GB/s measured ceiling), **4.00 ×** faster than naive (`3.2336 ms`)
- online softmax worked example (`[2.0, 1.0]` + `[4.0, 0.0]`, `v = [10, 20, 30, 40]`): `m2 = 4.0`, `alpha = 0.135335`, `l2 = 1.203438`, `o_online = 27.489343`, `|o_online - o_full| = 0.00e+00`
- didactic `tiled_flash_attention_ref` (`2 × 4 × 256 × 64`, float32): at float32 rounding; CPU rerun `max abs diff = 3.28e-07` (non-causal) and `5.36e-07` (causal)
- Triton FlashAttention (`4 × 12 × 1,024 × 64`, float16): `max |triton - sdpa|` near float16 rounding (value not saved)
- attention scaling (`B = 4, H = 12, d = 64`, float16, causal):
  - `T = 4,096`: naive `64.05 ms`, `3,192.2 MiB` (`1.61 TFLOP/s`) vs `sdpa_flash` `4.38 ms`, `96.9 MiB` (`23.55 TFLOP/s`, **14.6 ×** faster) vs `triton_flash` `4.45 ms`, `96.1 MiB` (`23.16 TFLOP/s`)
  - `T = 6,144`: naive `145.91 ms`, `7,100.2 MiB` vs `sdpa_flash` `9.66 ms`, `145.3 MiB` (**15.1 ×** faster, **48.9 ×** less peak VRAM)
  - `T = 8,192`: naive `OOM` (trying to allocate a second `6.00 GiB` matrix); `sdpa_flash` `16.96 ms`, `193.6 MiB` (`24.32 TFLOP/s`)
  - `T = 16,384`: `sdpa_flash` `66.86 ms`, `387.1 MiB` (`24.67 TFLOP/s`, 91.4 % of the 26.99 TFLOP/s float16 ceiling)
- playground 8a (missing `α`): `l = 2.386195`, `o = 20.153513` (error `7.335830`; the effective weights still sum to `1.0`); playground 8c (`float16` equality): `torch.equal = False`; CPU rerun (seed 7): `326,137 / 524,288` differ, `max |sdpa - fp32| = 9.68e-04` vs `max |naive - fp32| = 1.26e-03`, mean `2.69e-05` vs `4.71e-05` (the GPU printout was not saved)
