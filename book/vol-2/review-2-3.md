# Review 2.3 · Softmax, Cross-Entropy and Sampling

Answer in writing, in your own words. Hints are below each question; answers are in the Instructor Companion, not here. Questions marked **(lab)** need your Lab 2.3 notebook.

## Questions

**1. Concept.** Adding `+10` to every logit leaves `softmax(z)` unchanged. Why does that happen algebraically, and how does PyTorch use that exact fact to stop `e^z` from overflowing in `float16` or `float32`?

> Hint: write `e^(z_i + c)` as a product of two exponentials and factor `e^c` out of the sum. Then choose `c = −max(z)` and check the largest and smallest possible values of `e^(z_i − m)`.

**2. Trace.** A three-token vocabulary has logits `[2.0, 2.0, 0.0]` for `" yes"`, `" no"`, and `" maybe"`. Without a calculator (use `e² ≈ 7.39`, `e⁰ = 1`), compute:
- the probabilities `p` at `T = 1.0`,
- the cross-entropy loss if the true token is `" yes"`,
- the gradient `p − onehot(" yes")` for all three tokens, and verify that its entries sum to `0`.

> Hint: sum `7.39 + 7.39 + 1 = 15.78`. Remember `−log(p) = log(1/p)` and `log 2 ≈ 0.693`.

**3. Read this diagram.** Look at the sampling-filters diagram (`ch-2-3-06`) and the float32 logits memory chart (`ch-2-3-08`):
- In `ch-2-3-06`, why did `top-p = 0.9` keep `" sunny"` even though `" time"` + `" day"` already covered `86.44%`, and why did `top-k = 2` drop it?
- In `ch-2-3-08`, a Llama 3 batch of `8 × 2,048` needs `8.41 GB` for the `float32` logits tensor alone. Will one training step with backpropagation fit inside the 12 GB RTX 3060 reference line if the full logits tensor is materialised?

> Hint: check the running total before and after adding `" sunny"`. For the memory chart, read the footnote about backpropagation.

**4. Concept.** A colleague switches a language model from a 50,257-token vocabulary to a byte-level 256-token vocabulary and celebrates because validation perplexity dropped from `20.1` to `4.0`. Should you celebrate too?

> Hint: perplexity is `e^loss` *per token*. Ask how many tokens each model needs to spell the same sentence (Ch 2.1), and what happens to the total sequence probability `∏ p_t`.

**5. Debug (lab).** In failure playground 7a, `softmax_naive` on `[12, 14, 11]` in `float16` returned `[nan, nan, 0.0]`, and `torch.log(softmax_stable([0, −120]))` in `float32` returned `[0.0, −inf]`. Explain *both* failures in terms of the smallest and largest finite floats, and name the single fused operation that avoids both during training.

> Hint: print `torch.exp(z_f16)` to see why entry 2 became `0.0` while entries 0 and 1 became `nan`. For `[0, −120]`, check what `float32` rounds `e^−120` to before `log` sees it.

**6. Debug (lab).** In failure playground 7b, `p(true)` after the first softmax reached `1.0000` by step 25, yet the loss froze at `9.8249` (`V = 50,257`). Derive that `9.8249` wall from the formula of `F.cross_entropy`, and explain why no learning rate or number of steps can push the loss below it without removing the extra `F.softmax`.

> Hint: plug the vector `[1, 0, 0, …, 0]` (one `1` and `50,256` zeros) into `softmax`, then take `−log` of the first entry.

**7. Debug (lab).** In failure playground 7c and `data/lab-2-3-softmax/repetition.csv`, greedy (`T = 0`) averaged `76.8%` repeated 4-grams while `T = 2.0` unfiltered gave `0.0%` repeated 4-grams yet unreadable word salad. Why is `0%` repeated 4-grams *not* proof of good text, and why did `T = 2.0` crush the top token's probability on a 50,257-token vocabulary?

> Hint: re-read the tail-collapse check in Section 3 of the notebook (`90.0% → 1.32%` when `50,256` tail tokens share `0.10` at `T = 1.0`). What happens if you apply `top-p = 0.9` before drawing?

**8. Design.** You are training a transformer with vocabulary `V = 128,256`, `d_model = 2,048`, batch size `8`, and sequence length `2,048`.
- At step zero (fresh near-zero weights), what cross-entropy loss should you expect? Suppose your first logged loss is right, but after 100 steps it has fallen to `0.9`, far below what a small model can reach on real text. What bug do you suspect, and why could the step-zero check not catch it?
- How many gigabytes (`1 GB = 10⁹ bytes`) do the `float32` logits and their gradient take together during training, versus the single-position logits tensor during inference decoding?

> Hint: compute `log(128,256)` for step zero. For the falling loss, ask which function is easiest to learn if each position's target is the token it was given. For the step-zero question, ask what a fresh model's loss depends on. For memory, multiply `batch × seq × V × 4` bytes and remember backprop doubles it, whereas decode scores only `[1, V]`.

## Checkable lab outputs

Compare these with your notebook before you move on:

- five-token worked example: `p = [0.7067, 0.1577, 0.0956, 0.0352, 0.0048]`, `sum(e^z) = 77.256`, shift-invariance max diff `0.00e+00`
- gradient for `" day"`: `[+0.7067, −0.8423, +0.0956, +0.0352, +0.0048]`, sum `≈ 0`
- hand-written vs PyTorch on `[64, 50,257]` `float32`: max abs diff `2.74e-06` (softmax), `1.14e-05` (log-softmax), `6.68e-06` (cross-entropy)
- step-zero check (`V = 50,257`): exact `10.8249`, perplexity `50,257.0`
- 10,000 draws (`seed = 42`): max `|empirical − exact|` is `0.0039` (`T = 1.0`), `0.0019` (`T = 2.0`), `0.0074` (`T = 1.0, top-p = 0.9`)
- GPT-2 small 200-token repetition (5 prompts): `greedy` mean `76.8%`, `T = 1.0` mean `0.4%`, `T = 0.7, top-p = 0.9` mean `19.9%`
- failure playground 7a: `[nan, nan, 0.0]` and `[0.0, −inf]`; 7b: loss stalls at `9.8249` even when `p(true) = 1.0000`
