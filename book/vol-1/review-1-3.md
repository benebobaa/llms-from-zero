# Review 1.3 · Layers and PyTorch

Answer in writing, in your own words. Hints are below each question; answers are in the Instructor Companion, not here. Questions marked **(lab)** need your Lab 1.3 notebook.

## Questions

**1. Concept.** A colleague removes the `ReLU` between two `nn.Linear` layers "to make the network simpler". Explain in two or three sentences what the network can still represent and what it can no longer represent, using the words "matrix" and "straight line".

> Hint: write the output of two linear layers as `x W1 W2` plus a bias term and ask whether you could have written the same function with one layer. Which shape of decision boundary does one layer give?

**2. Trace.** Use the hand-set `2 → 2 → 1` network from the chapter (`W1 = [[−1, 1], [1, −1]]`, `b1 = [−3, −3]`, `W2 = [[−2], [−2]]`, `b2 = [3]`). Compute `z1`, `h1`, `z2`, `h2` and `z_out` for the new point `(4, 9)`. Which class does the network predict, and which hidden neuron decided it?

> Hint: follow the worked trace of `(2, 8)` in the chapter. Only the sign of `z_out` matters for the prediction. Remember `h = max(0, z)` before the output layer.

**3. Read this diagram.** In the diagram of the two hidden lines (`ch-1-3-02`), find the four class-1 points. Which side of each hidden line do they all sit on, and what are their `(h1, h2)` values? What does that tell you about why one output neuron is enough?

> Hint: look at the signs of `z1` and `z2` in the chapter's table for these points. Then picture the hidden plane with axes `h1` and `h2`: where do the class-0 points go, and can one straight line separate them from the class-1 points?

**4. Trace.** A `MLP(2, 32, 1)` receives a batch of 8 points. Write the shape of every tensor from input to logits (`X`, `fc1.weight`, the product, the bias, after ReLU, `fc2.weight`, the logits), then count the learnable parameters.

> Hint: `nn.Linear(in, out)` stores `weight` as `[out, in]` and computes `x @ weight.T + bias`. The parameter count is `(inputs + 1) × hidden` for each layer, as in the chapter's table.

**5. Debug (lab).** In failure playground 8b the loss stops falling (it stalls near `0.50`) while the printed summed gradient norm grows over the first steps and then stays high. Explain why the gradient norm grows when you never clear it, and why the loss stalls instead of reaching zero. Then name one situation where adding gradients across several backward calls is exactly what you want.

> Hint: print `p.grad` for one weight after each of the first three backward calls and compare it with the true gradient of that step. For the last part, think of a batch that does not fit in GPU memory (Vol 5 returns to this).

**6. Debug (lab).** In 8c, with `lr = 2.0`, every hidden unit ends up outputting `0` on all eight points and the loss freezes at `0.6931`. Look at `model_c.fc1.bias` and `model_c.fc1.weight`, then explain why those units do not recover in this run. Give two changes that prevent it.

> Hint: what is the gradient of `ReLU(z)` for `z < 0`, and what does that make the gradient of every weight feeding that unit? Compare with how the loss behaves for a single neuron that overshoots (Lab 1.1, 7b). Test each fix before you claim it. A rerun with seed 0 gave these dead units out of 16, final loss and points right out of 8: SGD `lr = 2.0` gave `16`, `0.6931`, `4`; SGD `lr = 0.1` gave `6`, `0.0229`, `8`; Adam `lr = 2.0` gave `15`, `0.5975`, `5`; Adam `lr = 0.01` gave `6`, `0.0054`, `8`; Leaky ReLU (slope `0.01`) with SGD `lr = 2.0` gave `16`, `1.3183`, `4`. So a smaller learning rate is what helps. Only swapping the optimizer at `lr = 2.0` does not, and neither does Leaky ReLU alone. Note that some units are off on all eight points even when training works (6 of 16 at `lr = 0.1`), so the warning sign is 16 of 16 with the loss frozen at `0.6931`.

**7. Debug (lab).** Failure playground 8d prints `mat1 and mat2 shapes cannot be multiplied (8x2 and 3x4)`. Say where `8x2` comes from, where `3x4` comes from even though `bad_layer.weight.shape` is `(4, 3)`, and which single number fixes the layer.

> Hint: the first shape is the input, the second is the transposed weight. Write the shape rule `[a, b] @ [c, d]` needs and see which two numbers disagree.

**8. Design.** You must choose a device and a hidden width. (a) For a `2 → 2 → 1` network at batch 8 and for a `512 → 2048 → 512` network at batch 256, which device would you train each on, and why, using the step times from your own notebook? (b) For the spirals, one hidden unit reaches only about `59 %`. Argue from the `hidden-size` table whether to go to 8 units or to 32, and what extra evidence you would want before deciding. The table is one seed.

> Hint: for (a), compare launch overhead with the amount of arithmetic per step; Lab 0.1 showed the same crossover for raw matrix multiplication. For (b), the table shows accuracy, loss and parameters but only on the *training* points and for one seed: what would a held-out set, or several seeds, tell you that it cannot?

## Checkable lab outputs

Compare these with your notebook before you move on:

- hand-set `2 → 2 → 1` on `XOR_LIKE`: `8/8` correct, loss `0.0367`, `9` parameters
- PyTorch `MLP(2, 2, 1)` (`seed = 1`, SGD `lr = 0.1`): loss `0.7375` at step 0 and `0.0082` at step 2000, `8/8` correct from step 200 on
- 8a (no activation) after 2000 steps: `2/8` correct (not meaningful, the scores are near zero), loss `0.6931`; `W_eff = [0.0, 0.0]`, `b_eff = [15.0]` for the hand-set weights without ReLU
- 8b: summed gradient norm `0.94` at step 0 and `5.14` at step 20
- 8c: `16/16` dead hidden units, loss `0.6931`
- spirals, hidden `1 / 2 / 4 / 8 / 32`: accuracy `59.0 / 76.0 / 96.2 / 98.8 / 100.0 %`, loss `0.5829 / 0.4106 / 0.0855 / 0.0246 / 0.0005`
- step times on your machine: GPU slower than CPU on `2 → 2 → 1`, faster on `512 → 2048 → 512` (book runs: M1 `mps` 0.642 ms vs 0.077 ms CPU, then 3.062 ms vs 5.918 ms; RTX 3060 `cuda` 0.464 ms vs 0.215 ms CPU, then 0.669 ms vs 8.872 ms)
