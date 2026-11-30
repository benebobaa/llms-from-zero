# Vol 1 · Neural Networks from Scratch

Every large language model is a very big neural network, trained by one algorithm: follow the slope of a loss downhill. This volume builds that machinery from nothing, first by hand in plain Python so every number is visible, then with PyTorch, which does the same thing faster and for millions of weights.

## What you will be able to do

- Build a neuron and a small network by hand, and explain every number in them.
- Explain what a loss measures and why training follows its gradient.
- Derive gradients with the chain rule and run backpropagation by hand on a small graph.
- Train a network with PyTorch's autograd and read a loss curve like an engineer: spot a learning rate that is too high, a model that cannot fit, a run about to produce NaNs.

## Chapters

| Chapter | The question it answers | Lab |
| --- | --- | --- |
| **1.1 · A Single Neuron** | What is the smallest thing that can learn, and what does "learning" mean? | build, train and break a neuron |
| 1.2 · Gradients and Backpropagation *(coming)* | How do we get the slope for millions of weights at once? | build a tiny autograd engine |
| 1.3 · Layers and PyTorch *(coming)* | Why do networks need layers, and what does PyTorch automate? | a network that solves the XOR playground |

## Prerequisites

- Vol 0: a working notebook (Lab 0.1).
- Python: functions, lists, loops. No NumPy needed for Ch 1.1.
- Maths: multiplying and adding numbers, and reading a graph. The chain rule is taught in Ch 1.2 when it is first needed.

## Versions

Labs in this volume are tested with Python 3.12 and, from Ch 1.3, PyTorch 2.15. Each lab states its exact "Versions tested" line.
