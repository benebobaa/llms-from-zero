# Lab 5.2 · A Scaling Law of Your Own

**Goal:** train the Lab 3.3 GPT at six sizes for the same number of tokens, record the final validation loss, fit a straight line on log-log axes with plain least squares, predict the loss of a size you held back, train it and measure the error, check `6 · N · D` against a real FLOP count, ask the Chinchilla question on a small grid of sizes and token budgets, and break the method three ways.

**Time:** about 3 hours. The reference setting trains for 39 minutes on an RTX 3060 (43 training runs and a 40-step check, 2,355 s of training in total); the quick setting is a reduced sweep for a laptop CPU. **Runs on:** the reference setting wants a GPU (an NVIDIA card; Apple `mps` and CPUs also run it, only much slower, and it was not run there). The quick setting runs on any laptop CPU: five tiny sizes with a 128-token context and about a million tokens per run. Choose with the environment variable `SCALING_SETTING` (`quick`, the default, or `reference`) and the device with `TINYGPT_DEVICE`. On a laptop, run it with `uv run --with torch --with tiktoken --with matplotlib jupyter lab`. The notebook downloads 120 MB of TinyStories by itself unless Lab 3.3's files are already in `.work/`. Runs are saved as they finish, so an interrupted sweep resumes where it stopped.

**Versions tested:**
- reference setting: Python 3.12.3, PyTorch 2.15.0+cu132, tiktoken 0.14.0, matplotlib 3.11.2, NVIDIA GeForce RTX 3060 (cuda, bfloat16 autocast), executed headless on 2026-11-30 (training steps 39.2 minutes in total).
- quick setting: Python 3.12.3, PyTorch 2.15.0+cu132, tiktoken 0.14.0, matplotlib 3.11.2, executed headless on 2026-11-30 on the CPU of the `ai` VM (10 shared vCPUs; 14.2 minutes of training, while other jobs were running). Not run at full size on an Apple laptop. A speed test there (8 steps per size on random tokens, `data/lab-5-2-scaling/reruns/quick_tokens_per_s-output.txt`) ran at 13,778 to 20,952 tokens per second on an Apple M1 CPU, against 6,483 to 9,775 on the VM (`runs-quick.csv`): 1.8 to 2.9 times faster per size. So the quick setting should take well under the VM's 14.2 minutes on that laptop; that is an estimate, not a run.

{{diagram lab-5-2-01.jsx | What you will build}}

{{notebook notebooks/lab-5-2-scaling.ipynb | Lab 5.2 · A Scaling Law of Your Own}}

## Steps

The notebook walks through each step with code you run and change. In outline:

1. **Predict first.** Before running anything, write down where the 6 in `6 · N · D` comes from, how many weights a small model has with and without the embedding, the slope that "8 % less loss per doubling" means, whether the points stay on one line, and how far beyond your sweep you would trust a forecast.
2. **Data and model.** The same TinyStories slice and the same GPT as Lab 3.3, copied in; a size is a pair `(d_model, n_layer)` with 32-wide heads. Count `N` two ways (blocks only, and all weights) and check the count against the formula for all six sizes.
3. **Count the FLOPs.** PyTorch's `FlopCounterMode` counts one forward and backward pass; compare it per token with `6N`, with `6(N + V·d)` and with `6(N + V·d) + 12·L·d·T`. Save `flop-check.csv`. (The counter's exact content is `6(12·L·d² + V·d) + 14·L·d·T`, with the causal mask ignored; see Ch 5.2 part 1 and `reruns/flop_structure-output.txt`.)
4. **One run as a function.** `train_run(d, n_layer, steps, lr, seed)` trains, evaluates on the whole validation set, and appends a row to a CSV (a run already in the file is skipped). A 40-step check must beat `log V`.
5. **Learning-rate probe.** Four peak rates on a quarter-length run of every size; the best rate per size is kept. Save `lr-probe.csv`.
6. **The sweep.** Every size at a quarter, a half and all of the token budget, two seeds at the full budget. The largest size is trained too but kept out of the fit.
7. **The table and the fit.** Mean loss per size, the gap between seeds, and the least-squares fit of `log L` against `log N`, against `log N_total` and against `log` counted FLOPs, with R². Save `sweep.csv`.
8. **Predict, then check.** The forecast for the held-back size from the five smaller ones, its error in nats and percent against the seed gap, and the residual of every point. Save `prediction.csv`, `residuals.csv`. Then redo the fit with one learning rate for every size (`fixed-lr.csv`, `fixed-lr-fit.csv`).
9. **Tokens per parameter.** The grid of six sizes and three budgets: the efficient frontier by counted FLOPs, the best size at each budget, and every pair of cells within 20 % of the same compute (`grid.csv`, `best-size-per-budget.csv`, `matched-compute.csv`).
10. **Checkpoint, Explore, Failure playground** (below), then a last cell that prints the versions that ran.

Everything is seeded (`1337` and `1338`). The notebook saves its measurements to `data/lab-5-2-scaling/` (the quick setting's files end in `-quick`).

## Checkpoint

The notebook prints these lines. The last digit may differ across PyTorch versions and hardware; the losses of a rerun should agree to a few hundredths. All blocks are from the reference run on the RTX 3060 unless marked. One reading note: `0.87 passes` is the tokens drawn divided by the number of training tokens. The windows are drawn at random with replacement, so about 42 % of the training tokens are never read and 22 % are read more than once (`reruns/sampling_coverage-output.txt`).

The sizes and the FLOP count:

```text
full budget D = 1500 steps = 24,576,000 tokens = 0.87 passes over the training set
 size (d, L)   N (blocks)      N_total   6·N·D (FLOP)
     (64, 2)       99,968    1,335,040      1.474e+13
    (128, 4)      793,088    3,263,232      1.169e+14
    (320, 8)    9,863,680   16,039,040      1.454e+15
      size      counted           6N      6(N+Vd)   +attention  counted / 6N
   (64, 2)    8,359,936      599,808    7,911,168    8,304,384         13.94
  (128, 4)   21,176,320    4,758,528   19,381,248   20,954,112          4.45
  (320, 8)  104,714,240   59,182,080   95,738,880  103,603,200          1.77
```

The learning-rate probe (a quarter of the budget, four peak rates) and the table of the sweep:

```text
( 64, 2): best peak lr 2e-03
( 96, 3): best peak lr 4e-03
(128, 4): best peak lr 2e-03
(192, 5): best peak lr 2e-03
(256, 6): best peak lr 2e-03
(320, 8): best peak lr 2e-03
      size   N blocks    N total     D tokens       6·N·D     counted     lr  val loss  seed gap
    (64,2)     99,968  1,335,040   24,576,000   1.474e+13   2.055e+14  2e-03    3.0293    0.0120
    (96,3)    335,520  2,188,128   24,576,000   4.947e+13   3.438e+14  4e-03    2.5593    0.0071
   (128,4)    793,088  3,263,232   24,576,000   1.169e+14   5.204e+14  2e-03    2.5118    0.0133
   (192,5)  2,224,320  5,929,536   24,576,000   3.280e+14   9.498e+14  2e-03    2.2808    0.0069
   (256,6)  4,738,560  9,678,848   24,576,000   6.987e+14   1.550e+15  2e-03    2.1577    0.0003
   (320,8)  9,863,680 16,039,040   24,576,000   1.454e+15   2.573e+15  2e-03    2.0727    0.0044   <- held back
```

The fit and the prediction:

```text
fit L = a · x^slope on N (blocks only)         : slope -0.0836  a = 7.7380  R² (log space) = 0.9614
fit L = a · x^slope on N_total (all weights)   : slope -0.1599  a = 27.7559  R² (log space) = 0.9346
fit L = a · x^slope on compute, counted FLOPs  : slope -0.1571  a = 516.3974  R² (log space) = 0.9376
N (blocks only)        : predicted 2.0136  measured 2.0727  error -0.0591 nats (-2.85 %)   test size is 2.08x the largest fitted
N_total (all weights)  : predicted 1.9550  measured 2.0727  error -0.1177 nats (-5.68 %)   test size is 1.66x the largest fitted
compute, counted FLOPs : predicted 1.9589  measured 2.0727  error -0.1138 nats (-5.49 %)   test size is 1.66x the largest fitted
seed gap at the largest fitted sizes: [0.0069, 0.0003]   at the test size: 0.0044
```

One learning rate for every size, and matched compute (first seed only for the first two lines):

```text
tuned rate per size   : slope -0.0831  R² 0.9631  predicted 2.0175  measured 2.0749  error -2.77 %
one rate (2e-03)      : slope -0.0869  R² 0.9969  predicted 2.0150  measured 2.0749  error -2.89 %
     (128,4) f=1.0 loss 2.5185 (5.204e+14)  vs       (192,5) f=0.5 loss 2.6876 (4.749e+14)  -> small, more tokens
5 of 6 matched-compute pairs are won by the smaller model on more tokens
```

The quick setting on the VM's CPU (five tiny sizes, 1,024,000 tokens each, `T = 128`):

```text
    (32,2)     25,408    638,848    1,024,000   1.561e+11   4.012e+12  3e-03    4.3545       nan
   (128,3)    594,816  3,048,576    1,024,000   3.655e+12   1.930e+13  3e-03    3.7079       nan   <- held back
fit L = a · x^slope on N (blocks only)         : slope -0.0566  a = 7.8426  R² (log space) = 0.9166
N (blocks only)        : predicted 3.6929  measured 3.7079  error -0.0150 nats (-0.41 %)   test size is 2.66x the largest fitted
```

You are done with the build part when:

- all six weight counts equal the formula, and the FLOP counter agrees with `6(N + V·d) + 12·L·d·T` to within about 1 % (two small differences that nearly cancel: the counter charges attention `14` instead of `12` and skips the biases and LayerNorm);
- your losses fall with size, the fitted slope is negative, and the gaps between neighbouring sizes are larger than the gap between seeds;
- you made your forecast *before* you looked at the held-back loss, and you can say how large the error is next to the seed gap and what sign it has;
- you can explain why `6 · N · D` with block weights alone under-counts the compute of these small models.

## Explore

The notebook's Explore table has seven knobs: a second pass over the data (`fractions` with a 2.0), one fixed learning rate for all sizes, a third seed, fitting `N_total` instead of `N`, fitting only the three smallest sizes, adding a deep thin size (`d = 64`, `L = 8`), and halving the context. Each comes with a question; none has a spoiler in the table.

## Failure playground

| | Break | Symptom you will see | What you are learning |
| --- | --- | --- | --- |
| 9a | small sizes trained on the full budget, large sizes on a quarter of it, then `loss` fitted against `N` | the fitted slope is `+0.0346` instead of `−0.0836` (R² `0.1743`), the forecast for the held-back size is `3.1697` against `2.0727` measured (`+52.9 %`) | a sweep that fits `N` alone must hold `D` (and the recipe) fixed; a second variable that moves with `N` gets absorbed into the slope |
| 9b | the line `loss = a · N + b` fitted by `np.polyfit` on the raw numbers | it misses its own points (`3.029` fitted as `2.726`), predicts `1.340` for the held-back size (`2.073` measured) and `−64.522` at 100 times the largest fitted size | a power law is straight only in log-log space; in linear space the largest-`N` end sets the slope and the extrapolation leaves the possible range |
| 9c | the three smallest sizes fitted, then everything larger predicted | errors of `−2.26 %`, `−3.75 %` and `−6.45 %` at `2.8x`, `6.0x` and `12.4x` the largest fitted size, always the same sign; the same line, extended 1,000 times, says `1.286` | a forecast has a range; the error grows with distance and has a fixed sign, so more extrapolation is not more of the same evidence. Two causes are mixed: a real bend, and the `(96, 3)` learning-rate outlier inside a three-point fit (with one rate for every size, first seed: `−0.05 %`, `−1.07 %`, `−3.63 %`; tuned, same seed: `−1.90 %`, `−3.07 %`, `−5.74 %`) |

Diagnose each one in writing before you fix it: the symptom, the cause, the evidence that convinced you, the fix. Review 5.2 has hints.
