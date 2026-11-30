# Review 1.2 · Gradients and Backpropagation

Answer in writing, in your own words. Hints are below each question; answers are in the Instructor Companion, not here. Questions marked **(lab)** need your Lab 1.2 notebook.

## Questions

**1. Concept.** Explain to a classmate—without writing a single formula—why backpropagation computes all `W` weight gradients in one backward pass while numerical nudging takes `2W` forward passes.

> Hint: contrast starting from each weight one at a time ("what happens to the loss if I wiggle you?") with starting from the loss and walking backward ("how much did each node contribute?").

**2. Trace.** Suppose a single-student neuron has `x1 = 2`, `x2 = 3`, `w1 = 0.5`, `w2 = −0.5`, `b = 0.5`, and label `y = 0` (failed). Compute the forward values `z`, `p = σ(z)`, and `L = −log(1 − p)`, then compute `dL/dz`, `dL/dw1`, `dL/dw2`, and `dL/db` by hand. Check the sign of `dL/dw1`: does gradient descent increase or decrease `w1`?

> Hint: `z = 0`, so you do not even need a calculator for `σ(0)`. Use `dL/dz = σ(z) − y` and remember `dL/dw1 = x1 · (dL/dz)`.

**3. Read this diagram.** Look at the worked-student computational graph (`ch-1-2-04`) in Ch 1.2. Notice that four different nodes (`z`, `s`, `p1`, `p2`) all carry the exact same gradient `−0.109097`, while `w1` (`−0.654581`) and `w2` (`−0.818226`) are different. Why did the gradient stay identical across the `+` nodes and then split into two different numbers across the `*` nodes?

> Hint: check the local derivatives of `x + y` and `x · y` in the part 1 table.

**4. Concept.** Ch 1.1 showed that the sigmoid curve is nearly flat far from zero, yet Ch 1.2 shows that for a confidently wrong output (`z = −5`, `y = 1`), `dL/dz = −0.9933` is nearly as large as it can be. How can `dL/dz` stay large when `σ'(−5) = 0.0066` is tiny? Why does this rescue **not** save a sigmoid neuron buried inside layer 1 of a 10-layer network?

> Hint: multiply the two factors `dL/dp` and `dp/dz` for the output neuron, then ask what sits immediately after a *hidden* sigmoid in layer 1.

**5. Debug (lab).** In failure playground 8a (`zero_grad=False`), why does the neuron overshoot the bottom of the loss valley and swing back and forth like a pendulum instead of stopping at the minimum?

> Hint: suppose the neuron reaches the exact bottom of the valley where the *current* step's true gradient is `0`. What is still stored in `p.grad` if you never zeroed it?

**6. Debug (lab).** In failure playground 8b (`=` instead of `+=` in `__mul__`), the bug broke `x * x` because both inputs were the same object. Construct a two-line graph using three *distinct* `Value` objects `a`, `b`, `c` where the exact same bug still produces the wrong gradient for `a`, and predict the exact wrong number before running it.

> Hint: make `a` appear in two separate multiplications whose results are added together. Which multiplication's `_backward` runs second?

**7. Debug (lab).** In failure playground 8c (`backward_no_topo`), `out = (x + 1) * (3 * (x + 1))` ends with `a.grad = 18.0` (right!) yet `x.grad = 9.0` (half the true gradient). List the exact order in which `backward_no_topo` calls `_backward` on `out`, `a`, `b`, `x`, and point to the exact moment the lost `+9.0` fails to reach `x`.

> Hint: write down the queue contents after popping each node. When does `a._backward` run relative to `b._backward`?

**8. Design (lab).** Look at your step-time benchmark table in Lab 1.2 (`n = 2` to `n = 512`). Backprop was *slower* than plain-float numerical gradients at `n = 2`, yet `7.5×` faster at `n = 512`. If you kept scaling the same single neuron to `n = 8192` inputs on 64 examples, roughly how long would one step take with each method (extrapolating from `n = 512`), and why does training also require much more memory as `n` (and depth) grows?

> Hint: use the scaling laws from part 5 (`O(n²)` vs `O(n)`): `8192 / 512 = 16`. For the memory question, check which forward values each `_backward` function reads.

## Checkable lab outputs

Compare these with your notebook before you move on:

- worked student gradients: `dL/dw1 = −0.654581`, `dL/dw2 = −0.818226`, `dL/db = −0.109097`, `dL/dz = −0.109097 = p − 1`
- gradient check: max relative error `< 1e-8` on both the worked student (`≈ 6.37e-10`) and the 5 random trials (`≈ 2.74e-10`)
- retrained `STUDENTS` neuron after 3000 steps at `lr = 0.1`: `loss 0.1928`, `20/20`, `w1 +1.116`, `w2 +0.826`, `b −10.459` (identical to Lab 1.1)
- Explore sigmoid chain at depth 32 (`x0 = 0.0`): `dy/dx ≈ 2.107e-21`
- failure playground 8b (`BrokenMulValue` on `x * x` at `x = 3`): `grad = 3.0` (relative error `0.50`)
- failure playground 8c (`backward_no_topo` on `diamond_graph` at `x = 2`): `x.grad = 9.0`, `a.grad = 18.0` (relative error `0.50`)
