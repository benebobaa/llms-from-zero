# Review 3.2 · The Transformer Block

Answer in writing, in your own words. Hints are below each question; answers are in the Instructor Companion, not here. Questions marked **(lab)** need your Lab 3.2 notebook.

## Questions

**1. Concept.** Explain in two or three sentences why a Transformer block needs *both* residual connections and LayerNorm — what breaks if you remove only residuals, and what breaks if you remove only LayerNorm?

> Hint: look at the four-way ablation table in Part 2 of the chapter (`res_and_ln`, `no_res_with_ln`, `res_no_ln`, `no_res_no_ln`). Name what happens to layer-1 gradients in one case and to activation standard deviation and gradients in the other.

**2. Trace.** Compute LayerNorm by hand (`γ = [1, 1, 1, 1]`, `β = [0, 0, 0, 0]`, ignoring the tiny `ε = 10⁻⁵`) on the 4-number token vector `x = [2, 6, 6, 10]`. Then say, without recomputing from scratch, what LayerNorm outputs on `x' = [202, 206, 206, 210]` and on `x'' = [10, 30, 30, 50]`.

> Hint: find the mean `μ`, subtract it from each entry, compute the *population* variance `(1/4) Σ (x_i − μ)²`, take its square root `σ`, and divide. For `x'` and `x''`, use the shift and scale invariance checked in Part 3.

**3. Read this diagram.** Look at the measured gradient-norm-vs-depth chart (`ch-3-2-04`). Compare the `res_and_ln` curve with `no_res_no_ln` and `res_no_ln` as depth goes from `L = 2` to `L = 32`. Which curve stays nearly horizontal, which falls off the bottom of the log chart to zero, and which climbs sharply upward? What does the `act_std` panel add to the explanation?

> Hint: read both the `‖∂L/∂W_q0‖` (or `‖∂L/∂x‖`) panel and the `act_std` panel together. Ask why `res_no_ln`'s activation standard deviation reaching `10.65` at depth 32 makes its plotted gradients climb (`‖∂L/∂W_q0‖` to `2.52`, `‖∂L/∂x‖` to `4.37`). Careful: this variant also drops the final `ln_f`, and a rerun with `ln_f` kept shows that most of the climb in the gradients comes from that (`‖∂L/∂x‖` `0.174` instead of `4.37`), while the `act_std` growth stays.

**4. Trace.** Using 2-D RoPE with base angle `θ = 45°` (`π/4` rad), take `q = [1, 0]` at position `m = 2` and `k = [1, 0]` at position `n = 0`. Compute `q_rot`, `k_rot`, and their dot product `q_rot · k_rot`. Now shift both tokens forward by 3 positions to `(m = 5, n = 3)` and verify that the dot product is unchanged.

> Hint: `R(α)[1, 0]ᵀ = [cos α, sin α]ᵀ`. Check the angles `90°`, `0°`, `225°`, and `135°` (`cos 45° = sin 45° = √2/2 ≈ 0.7071`), and remember which relative distance `(m − n)` stays fixed.

**5. Debug (lab).** In failure playground 9a, removing residual connections while keeping LayerNorm leaves block 1's total gradient norm `‖∂L/∂block_0‖` at `0.4629`, yet layer 1's attention query gradient `‖∂L/∂W_q0‖` plunges to `4.538e-10`. Why does the *attention* query weight die while LayerNorm keeps some gradient alive in the MLP, and why does adding `x +` fix both?

> Hint: trace what happens to token-to-token differences when 32 attention layers average token vectors without a residual stream carrying each token's own signal forward. Then write `∂(x + f(x))/∂x` using Ch 1.2's addition rule.

**6. Debug (lab).** In failure playground 9b, `WrongDimNorm` averages over `dim = 0` instead of `dim = -1`. Explain (a) why the output looks completely healthy on a batch of `B = 16` yet collapses to exact `0.0` at `B = 1`, and (b) why perturbing sentences `1..15` changed sentence `0`'s output by `6.5524`.

> Hint: when `B = 1`, what is the mean across `dim = 0` of a single example `x[0]`? Subtract that mean from `x[0]`. For (b), ask which tensor elements enter the mean and variance computed for `x[0]` under `dim = 0` versus `dim = -1`.

**7. Debug (lab).** In failure playground 9c, `"dog bites man ."` and `"man bites dog ."` pass through a **causal** Transformer block with no position embeddings, and the final token `"."` produces the identical vector (`max abs diff = 1.19e-07`). Why did the causal mask *not* save this single block, even though the causal mask does break symmetry at position 1 (`"bites"`)? Would the answer change with two or more stacked blocks?

> Hint: list the set of tokens that position 3 (`"."`) is allowed to attend to in both sentences. Does the query vector `q_.` or the set of key/value pairs `{k_j, v_j}` differ between the two sentences? For the second question, ask what the *earlier* positions (1 and 2) see in each sentence, since a second block reads their outputs.

**8. Design.** You are designing a small language model with `vocab_size = 32,000`, `d_model = 512`, `n_head = 8`, `n_layer = 8`, MLP expansion `4×`, biases on all linear layers and LayerNorms, weight-tied output head, and **RoPE** (so no learned `wpe` table). Compute its exact total parameter count, and state what percentage of the model lives in the 8 blocks versus the token embeddings.

> Hint: use `12d² + 13d` per block, `V × d` for tied `wte`, `0` for RoPE, and `2d` for `ln_f`. Check each piece's arithmetic the same way Part 5 verified GPT-2 small (`124,439,808`).

## Checkable lab outputs

Compare these with your notebook before you move on:

- LayerNorm by hand on `[3, 9, 11, 17]`: mean `10.0000`, var `25.0000`, output `[-1.4, -0.2, 0.2, 1.4]`, max diff vs `nn.LayerNorm(4)` `1.19e-07`; with `gamma = [2.0, 0.5, 1.0, 1.5]` and `beta = [0.0, 1.0, -0.5, 0.25]`: `[-2.8, 0.9, -0.3, 2.35]`
- `d_model = 64, n_head = 4` block: shape `[2, 8, 64] → [2, 8, 64]`, `49,984` parameters
- depth 32 gradient norms (`seed = 0`):
  - `res_and_ln`: `act_std = 1.993`, `‖dx‖ = 6.701e-02`, `‖dw_q0‖ = 3.606e-02`, `‖gb0‖ = 5.473e-01`
  - `no_res_with_ln`: `act_std = 0.211`, `‖dx‖ = 9.217e-03`, `‖dw_q0‖ = 4.538e-10`
  - `res_no_ln`: `act_std = 10.65`, `‖dx‖ = 4.368`, `‖gb0‖ = 43.24` (this variant also has no `ln_f`; a CPU rerun with `ln_f` kept gave `‖dx‖ = 0.174`, `‖gb0‖ = 1.585`, same `act_std`)
  - `no_res_no_ln`: `‖dx‖ = 0.0`, `‖dw_q0‖ = 0.0`, `‖gb0‖ = 0.0` (while `‖gb32‖ = 8.739e-02`)
- permutation test (`seed = 7`): unmasked `1.19e-07` without pos vs `2.0076` with pos; causal final `"."` `5.96e-08` without pos vs `0.1442` with pos
- 2-D RoPE (`θ = 30°`, `m − n = 2`): `0.5000` for `q = k = [1, 0]` and `6.830127` for `q = [2, 1], k = [1, 3]` at `(3, 1)`, `(5, 3)`, and `(10, 8)`
- GPT-2 small parameters: `7,087,872` per block (`2,362,368` attention, `4,722,432` MLP, `3,072` LayerNorms) and `124,439,808` total (`85,054,464` in 12 blocks, `38,597,376` in `wte`, `786,432` in `wpe`, `1,536` in `ln_f`)
- 9b (`WrongDimNorm` on `B = 16` vs `B = 1`): `B = 1` output max `0.00e+00`, train/eval mismatch `2.7280`, cross-example leak `6.5524` (vs `0.00e+00` and `0.00e+00` for `nn.LayerNorm`)
