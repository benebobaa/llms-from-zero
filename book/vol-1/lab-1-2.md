# Lab 1.2 · Build a Tiny Autograd Engine

**Goal:** build a scalar automatic differentiation engine (`Value` with `backward()`) in plain Python, verify it with numerical gradient checks, retrain the Lab 1.1 neuron using backpropagation, measure how step time scales with the number of inputs, and diagnose three classic backpropagation bugs.

**Time:** about 2 hours. **Runs on:** any laptop, CPU only; also Kaggle or Colab.

**Versions tested:** Python 3.12.10, matplotlib 3.11.2, macOS arm64 (Apple M1), executed headless on 2026-11-30. The autograd engine itself uses only Python's standard library (`math`, `random`, `time`, `csv`, `collections`).

{{diagram lab-1-2-01.jsx | What you will build}}

{{notebook notebooks/lab-1-2-backprop.ipynb | Lab 1.2 · Build a tiny autograd engine}}

## Steps

The notebook walks through each step with code you run, check, and modify. In outline:

1. **Predict first.** Before running any code, predict the signs and relative sizes of `dL/dw1`, `dL/dw2`, and `dL/db` for the Ch 1.1 student, whether backprop will reach the same final weights as Lab 1.1, and how step time should scale with `n` for numerical gradients versus backprop.
2. **Build `Value`.** Implement `+`, `*`, `-`, `/`, `**`, `exp()`, `log()`, and `sigmoid()`, each storing its inputs and local `_backward(grad)` rule using `+=`, plus `backward()` with a topological sort.
3. **Check every gradient.** Run the Ch 1.1 anatomy student (`x1 = 6`, `x2 = 7.5`, `y = 1`, `w1 = 1.1`, `w2 = 0.8`, `b = −10.5`) through `Value`, print every intermediate node's `data` and `grad`, and run `grad_check()` on both the worked student and five random inputs to a multi-operation graph.
4. **Retrain the Lab 1.1 neuron.** Train on the same 20 `STUDENTS` from `(0, 0, 0)` at `lr = 0.1` for 3000 steps using `L.backward()`, confirming identical weights to Lab 1.1.
5. **Measure scaling and plot.** Time one training step on 64 random examples for a neuron with `n = 2, 8, 32, 128, 512` inputs using plain-float numerical gradients versus `Value` backpropagation, save `step-time.csv`, and plot both linear and log-log views.

## Checkpoint

On the worked student (`x1 = 6.0`, `x2 = 7.5`, `y = 1`, `w1 = 1.1`, `w2 = 0.8`, `b = −10.5`), your autograd run prints:

```text
w1              1.100000        -0.654581
w2              0.800000        -0.818226
b             -10.500000        -0.109097
z=s+b           2.100000        -0.109097
p=sig(z)        0.890903        -1.122456
L=-log(p)       0.115520         1.000000

Check shortcut dL/dz = p - y:  p - 1 = -0.109097,  z.grad = -0.109097
```

Your gradient checks print relative errors below `1e-9`:

```text
max relative error: 6.37e-10
worst relative error across 5 random trials: 2.74e-10
```

Retraining the Lab 1.1 neuron from `(0, 0, 0)` at `lr = 0.1` reproduces Lab 1.1's exact trajectory:

```text
step     0  loss 0.6931  correct 10/20  w1 +0.000  w2 +0.000  b +0.000
step   500  loss 0.4112  correct 19/20  w1 +0.427  w2 +0.265  b -3.490
step  1000  loss 0.3158  correct 20/20  w1 +0.634  w2 +0.442  b -5.644
step  3000  loss 0.1928  correct 20/20  w1 +1.116  w2 +0.826  b -10.459
```

On the step-time benchmark (your exact millisecond numbers depend on your CPU; check the scaling shape and crossover):

```text
    n  params   numerical (ms)   backprop (ms)    speedup
----------------------------------------------------------
    2       3            0.120           0.885      0.14x
    8       9            0.557           1.931      0.29x
   32      33            4.803           6.736      0.71x
  128     129           61.353          29.365      2.09x
  512     513          932.005         124.084      7.51x
```

You are done with the build part when:

- `grad_check()` passes with relative error `< 1e-8` on both the worked student and the random trials;
- retraining `STUDENTS` matches Lab 1.1's checkpoint (`w1 +1.116`, `w2 +0.826`, `b -10.459`, loss `0.1928`, `20/20`);
- the log-log step-time plot shows numerical time growing faster than backprop time: close to `n²` for the large `n` (about `12.8×` then `15.2×` for each `4×` step from `n = 32`) and about `n` for backprop, with backprop overtaking numerical by `n = 128` in the book's run and beating it clearly at `n = 512`. Where the lines cross depends on your machine.

## Explore

The notebook's Explore table has three knobs: the finite-difference step `h` (`1e-1` down to `1e-15`), a deeper chain of sigmoids (`depth = 1, 4, 8, 16, 32`, where `dy/dx` drops from `2.500e-01` at depth 1 to `2.107e-21` at depth 32), and the learning rate (`0.05`, `0.5`, `1.0`). Run each and write one sentence explaining *what changed and why*.

## Failure playground

| | Break | Symptom you will see | What you are learning |
| --- | --- | --- | --- |
| 8a | omit resetting `p.grad = 0.0` between steps | on `STUDENTS` plus `(2.0, 2.0, 1)` at `lr = 0.1`, loss drops to `0.4863`, then climbs back to `0.6844` and swings accuracy down to `12/21` | why `+=` requires explicit zeroing between steps (`optimizer.zero_grad()` in PyTorch) |
| 8b | replace `+=` with `=` in `__mul__`'s `_backward` | `x * x` at `x = 3.0` reports `grad = 3.0` instead of `6.0` (relative error `5.00e-01`) | why gradients add across branches, and how `grad_check` catches silent backward bugs |
| 8c | replace topological sort with breadth-first traversal | on `out = (x + 1) * (3 * (x + 1))` at `x = 2.0`, `a.grad` ends at `18.0` yet `x.grad` is `9.0` (relative error `5.00e-01`) | why every outgoing branch of a node must finish before that node pushes its gradient further back |

Diagnose each failure in writing before fixing it: symptom, cause, evidence, and fix. Review 1.2 has hints.
