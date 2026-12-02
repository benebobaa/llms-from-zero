# Review 1.1 · A Single Neuron

Answer in writing, in your own words. Hints are below each question; answers are in the Instructor Companion, not here. Questions marked **(lab)** need your Lab 1.1 notebook.

## Questions

**1. Concept.** A neuron has weights `w1 = 2`, `w2 = −1` and bias `b = 0.5`. In plain words, what does each of the three numbers say about how the inputs affect the prediction?

> Hint: talk about direction (sign) and strength (size) separately. What does the bias do when both inputs are 0?

**2. Trace.** Using the neuron in the Ch 1.1 anatomy diagram (`w1 = 1.1`, `w2 = 0.8`, `b = −10.5`), compute `z` and `σ(z)` for a student who studied 4 hours and slept 6. Does the neuron predict *passed*?

> Hint: you only need the sign of `z` to answer the last part. The table of σ values in the chapter lets you estimate `σ(z)` without a calculator.

**3. Read this diagram.** In the "boundary after training" diagram, find the student closest to the line. Is the neuron confident about that student, or unsure? How would its loss compare with a student far from the line on the correct side?

> Hint: distance from the line is (proportional to) the size of `z`. Look again at the loss table in part 4.

**4. Concept.** Explain to a classmate why we train with the loss and not directly with accuracy, using the words "flat" and "slope".

> Hint: what happens to the number of correct answers when you nudge a weight by 0.001?

**5. Debug (lab).** In failure playground 7a, which student made the loss crash, and what was the value of `p` for that student? Give two different ways to write a loss that cannot crash. In 7b, with the loss as written, the crash comes at a step where the students with `p` exactly 1.0 are *right*: why does the loss crash for them anyway?

> Hint: print `z` and `p` for every student inside the loss. In 7b also print `y`, and ask which terms the line `y * log(p) + (1 - y) * log(1 - p)` works out when `y = 1`. One fix limits `p`; the other rewrites `log(σ(z))` so that the sigmoid and the log are computed together. Search the PyTorch documentation for `BCEWithLogitsLoss`.

**6. Debug (lab).** In 7b, with the fix that clips `p`, `lr = 2.0` gives a loss that never changes from step to step; with the stable form it keeps moving. Explain why the weights stopped moving in the first case and not in the second.

> Hint: compute `z` for a few students after the first two steps. Where are they on the sigmoid curve? Then ask what the slope of a clipped value is, and what the slope of `log σ(z)` is when `z` is very negative.

**7. Design.** Your neuron needs 2 loss computations per weight to measure the slopes for one step. Estimate how many passes over the data one training step would take for a model with 124 million weights, and say what Ch 1.2 will do about it.

> Hint: no calculator needed. Then compare with the claim in the chapter that backpropagation costs about as much as two forward passes.

**8. Design (lab).** Failure playground 7c never gets past 0.6931. Draw the 8 points and argue that no straight line separates them. Then sketch how *two* lines combined could. (You have just invented the hidden layer of Ch 1.3.)

> Hint: try one line that separates the top-left point from the rest, and another for the bottom-right. Which region is left over?

## Checkable lab outputs

Compare these with your notebook before you move on:

- all-zero neuron: `(10, 20)` correct and loss `0.6931`
- the learned weights after 3000 steps at `lr = 0.1`: `w1 ≈ +1.116`, `w2 ≈ +0.826`, `b ≈ −10.459`
- 7c after 2000 steps: loss `0.6931`
