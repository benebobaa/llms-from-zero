# Lab 1.3 · Layers and PyTorch

**Goal:** solve Lab 1.1's `XOR_LIKE` playground with a two-layer network (first with weights you set by hand, then trained in PyTorch), measure how hidden width controls what a network can learn on two interleaved spirals, time a training step on CPU and GPU, and break the training loop four ways.

**Time:** about 2.5 hours. **Runs on:** any laptop (CPU, plus the Apple GPU `mps` or an NVIDIA GPU `cuda` when present); also Kaggle or Colab, where PyTorch is preinstalled. On a laptop, run it with `uv run --with torch --with matplotlib jupyter lab` (or install `torch` and `matplotlib` into your own environment).

**Versions tested:** Python 3.12.10, PyTorch 2.15.0, matplotlib 3.11.2 on Apple M1 (`cpu` and `mps`); and Python 3.12.3, PyTorch 2.15.0+cu132 on an RTX 3060 (`cpu` and `cuda`). Both executed headless on 2026-11-30.

{{diagram lab-1-3-01.jsx | What you will build}}

{{notebook notebooks/lab-1-3-layers.ipynb | Lab 1.3 · Layers and PyTorch}}

## Steps

The notebook walks through each step with code you run and change. In outline:

1. **Predict first.** Before running anything, write down how many learnable numbers a `2 → 2 → 1` network has, the lowest loss two linear layers with no activation can reach on `XOR_LIKE`, how accurate you expect 1, 2, 4, 8 and 32 hidden ReLU units to be on the spirals, and which of a tiny and a large network a GPU will make *slower*.
2. **By hand.** Put the weights from Ch 1.3 (`W1`, `b1`, `W2`, `b2`) into tensors, run all eight points in one pass with shapes `[8, 2] @ [2, 2] + [2] → [8, 2]`, ReLU, then `[8, 2] @ [2, 1] + [1] → [8, 1]`, and print the same table as the chapter. Then multiply `W1` and `W2` together to see what the network collapses to without ReLU.
3. **PyTorch basics.** Run raw autograd on one small calculation, then wrap two `nn.Linear` layers in an `nn.Module` that returns raw logits. Train `MLP(2, 2, 1)` from random weights (`seed = 1`) with SGD and the five-line loop, and plot the loss curve and the learned decision regions.
4. **Capacity.** Generate 400 points on two interleaved spirals, train `2 → H → 1` with Adam for `H = 1, 2, 4, 8, 32`, save `hidden-size.csv`, and plot accuracy against hidden size next to the boundaries for `H = 1, 4, 32`.
5. **Moving to a GPU.** Time one full training step (forward, loss, backward, update) of a `2 → 2 → 1` network at batch 8 and a `512 → 2048 → 512` network at batch 256 on every device you have, with a warm-up and a synchronise so the stopwatch waits for the GPU. Save `device-speed.csv`.
6. **Checkpoint, Explore, Failure playground** (below), then a last cell that prints the versions that ran.

## Checkpoint

The notebook prints these lines (the last digit may differ across PyTorch versions; the step times depend on your machine).

The hand-set network, and the same run through PyTorch from random weights:

```text
Hand-set weights: 8/8 correct, loss 0.0367
step    0  loss 0.7375  correct 6/8
step  200  loss 0.1573  correct 8/8
step  500  loss 0.0493  correct 8/8
step 1000  loss 0.0195  correct 8/8
step 2000  loss 0.0082  correct 8/8
```

Without ReLU the two layers multiply out to nothing:

```text
Without ReLU: W_eff = [0.0, 0.0] b_eff = [15.0]
Max diff between two linear layers and collapsed one: 0.0
```

The spirals (400 points, Adam, `lr = 0.03`, 2000 steps, one run with `seed = 5`; other seeds give different numbers for 2, 4 and 8 units):

```text
hidden= 1  params=  5  acc= 59.0%  loss=0.5829
hidden= 2  params=  9  acc= 76.0%  loss=0.4106
hidden= 4  params= 17  acc= 96.2%  loss=0.0855
hidden= 8  params= 33  acc= 98.8%  loss=0.0246
hidden=32  params=129  acc=100.0%  loss=0.0005
```

Step times, median of 30 (the GPU loses on the tiny network and wins on the big one on both machines):

```text
Apple M1       tiny_2_2_1          params=        9  batch=  8  cpu     0.077 ms/step
Apple M1       tiny_2_2_1          params=        9  batch=  8  mps     0.642 ms/step
Apple M1       big_512_2048_512    params=2,099,712  batch=256  cpu     5.918 ms/step
Apple M1       big_512_2048_512    params=2,099,712  batch=256  mps     3.062 ms/step
RTX 3060 PC   tiny_2_2_1          params=        9  batch=  8  cpu     0.215 ms/step
RTX 3060 PC   tiny_2_2_1          params=        9  batch=  8  cuda    0.464 ms/step
RTX 3060 PC   big_512_2048_512    params=2,099,712  batch=256  cpu     8.872 ms/step
RTX 3060 PC   big_512_2048_512    params=2,099,712  batch=256  cuda    0.669 ms/step
```

You are done with the build part when:

- the hand-set network gets `8/8` and the loss `0.0367`, and you can trace one row of the table with a pencil;
- the PyTorch network reaches `8/8` and its loss falls below `0.01` by step 2000;
- accuracy on the spirals rises with hidden width overall, from about `59 %` at 1 unit to `100 %` at 32 (the values in between change from seed to seed, so do not expect `76.0 %` and `96.2 %` exactly with another seed);
- on your own machine the GPU is slower than the CPU on the tiny network and faster on the big one (if you have no GPU, your notebook only lists `cpu` and you skip this comparison).

## Explore

The notebook's Explore table has five knobs: hidden size beyond 32 (`16` and `64`), a second hidden layer (`2 → 8 → 8 → 1`), the activation (`sigmoid` and `tanh` instead of ReLU), the optimizer (`SGD` at two learning rates against Adam), and the learning rate on `XOR_LIKE`. For each, write one sentence: *what changed, and why*. Two of the answers connect to later chapters: why width and depth are different ways to buy capacity (Vol 3, where a transformer block stacks one wide MLP per layer) and why Adam needs less learning-rate tuning than SGD (Vol 5).

## Failure playground

| | Break | Symptom you will see | What you are learning |
| --- | --- | --- | --- |
| 8a | two `nn.Linear` layers with no activation between them | no error, 9 parameters, but the loss stays at `0.6931` and only 2 of 8 points are right (the `2` is not meaningful: every score is near zero, so the guesses are almost random) | two linear layers multiply out to one, so depth without a nonlinearity buys nothing |
| 8b | `optimizer.zero_grad()` deleted from the loop | the summed gradient norm climbs from `0.94` to `5.14` by step 20 and the loss stalls near `0.50` instead of falling | gradients add into `.grad` (Ch 1.2), so a stale gradient keeps pushing old directions |
| 8c | 16 hidden ReLU units with `lr = 2.0` | the loss freezes at `0.6931` and all 16 of 16 hidden units output `0` on every input | a dead ReLU has slope 0, so in this network no later step revives it; how to prevent it |
| 8d | `nn.Linear(3, 4)` fed the `[8, 2]` batch | `RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (8x2 and 3x4)` | reading shape errors: where each number comes from, and why the weight appears transposed |

Diagnose each one in writing before you fix it: the symptom, the cause, the evidence that convinced you, the fix. Review 1.3 has hints.
