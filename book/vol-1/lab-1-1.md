# Lab 1.1 · Build, Train and Break a Neuron

**Goal:** build one neuron in plain Python, set its weights by hand, let it learn them by nudging, then break it three ways and diagnose each failure.

**Time:** about 2 hours. **Runs on:** any laptop, CPU only; also Kaggle or Colab.

**Versions tested:** Python 3.12.10, matplotlib 3.11.2, macOS arm64 (Apple M1), executed headless on 2026-11-30. The neuron itself uses only Python's `math` module.

{{diagram lab-1-1-01.jsx | What you will build}}

{{notebook notebooks/lab-1-1-neuron.ipynb | Lab 1.1 · A single neuron}}

## Steps

The notebook walks through each step with code you run and change. In outline:

1. **Predict first.** Before running anything, write down what an all-zero neuron outputs, how many students it gets right, and whether one straight line can separate the data.
2. **Build the neuron.** `z = w1·x1 + w2·x2 + b`, then `σ(z)`. Set the weights by hand until at least 18 of 20 are right (the explorer in Ch 1.1 is the same exercise with sliders).
3. **Write the loss.** Binary cross-entropy over all 20 students. Check that the all-zero neuron scores exactly `log 2`.
4. **Learn.** Measure each weight's slope by nudging it `±h`, step every weight downhill, repeat 3000 times.
5. **Plot** the loss curve and the learned boundary.

## Checkpoint

Starting from `(0, 0, 0)` with `lr = 0.1`, your run prints these lines (the last digit may differ):

```text
step     0  loss 0.6931  correct 10/20  w1 +0.000  w2 +0.000  b +0.000
step   500  loss 0.4112  correct 19/20  w1 +0.427  w2 +0.265  b -3.490
step  1000  loss 0.3158  correct 20/20  w1 +0.634  w2 +0.442  b -5.644
step  3000  loss 0.1928  correct 20/20  w1 +1.116  w2 +0.826  b -10.459
```

You are done with the build part when:

- the loss starts at `0.6931` and falls on every step;
- all 20 students are right by step 1000;
- `w1 > w2 > 0` and `b < 0`, and you can say in one sentence what each sign means.

## Explore

The notebook's Explore table has four knobs: the learning rate (`0.05`, `0.2`, `0.7`), the number of steps, the starting weights, and one extra student who passed without studying or sleeping. For each, write one sentence: *what changed, and why*. Two of the answers connect straight to later chapters: why the loss on clean data never reaches 0 (Vol 5, overconfidence and regularisation) and what one contradictory example does to the best possible loss (Vol 2, why language models never reach zero loss).

## Failure playground

| | Break | Symptom you will see | What you are learning |
| --- | --- | --- | --- |
| 7a | start from very large weights | `ValueError: math domain error` inside the loss | how a probability rounds to exactly 1.0, and how real libraries avoid `log(0)` |
| 7b | learning rate 1.0, then 2.0 | the same crash, at a step where the students with `p = 1.0` are *right* (the loss still works out the unused term); after a fix that clips `p`, a loss that jumps wildly, then one that freezes; with the stable form, no freeze | overshooting, why a formula that is fine in maths can still crash in code, and why a clipped loss has no slope to follow while the stable form keeps one |
| 7c | a dataset shaped like XOR | no error, but the loss stays at 0.6931 forever | the limit of one straight line, and why networks have layers (Ch 1.3) |

Diagnose each one in writing before you fix it: the symptom, the cause, the evidence that convinced you, the fix. Review 1.1 has hints.
