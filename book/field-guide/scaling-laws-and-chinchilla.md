# Scaling laws and Chinchilla

## What and why

Scaling laws describe how validation loss falls as a power law `L = a · N^(−α)` with model size `N`, token count `D`, and compute `C ≈ 6 · N · D`, appearing as straight lines on log-log axes. Training a ladder of cheap models lets a team fit that line and forecast the loss of a far larger run before spending the budget. Chinchilla (Hoffmann et al., 2022) showed that for compute-optimal training, `N` and `D` should grow together (`∝ C^0.5`), roughly 20 tokens per parameter—though models served heavily are deliberately over-trained far past 20 tokens per parameter to make inference cheaper.

## Diagram

{{diagram ../../vol-5/diagrams/ch-5-2-04.jsx | Measured validation loss of six GPT sizes against 6ND on log-log axes, fitted line and held-back forecast}}

## Minimal example

From Ch 5.2: fit `log L = b + m · log N` on five sizes (`(64, 2)` through `(256, 6)`), then forecast the held-back `(320, 8)` size (`N = 9,863,680` block params):

```python
import numpy as np
# log-log least squares on the five smaller sizes in Lab 5.2:
m, b = np.polyfit(np.log(N_fit), np.log(L_fit), 1)   # slope -0.0836, R^2 = 0.961
pred = np.exp(b + m * np.log(9_863_680))             # 2.0136 vs 2.0727 measured (-2.85 %)
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `C ≈ 6 · N · D` (`2` fwd + `4` bwd) | training FLOPs when blocks dominate (for tiny models `6(N + Vd) + 12 L d T`; PyTorch's counter agrees within about 1 %, but it counts `14 L d T` for attention and ignores the causal mask) | Ch 5.2 |
| `~20` tokens/param (`70 B` on `1.4 T`) | Chinchilla compute-optimal ratio (vs GPT-3 `175 B` on `300 B`, `~1.7`) | Ch 5.2 |
| `~143` / `> 1,800` tokens/param | inference-oriented over-training: LLaMA 7B (`1 T`) and Llama 3 8B (`> 15 T`) | Ch 5.2 |
| `α = 0.0836`, `R² = 0.961`, error `−2.85 %` | Lab 5.2 5-size log-log fit predicting held-back `(320, 8)` (`2.0136` vs `2.0727`) | Ch 5.2, `data/lab-5-2-scaling/prediction.csv` |
| `4 of 6` at equal compute (`5 of 6` within 20 %) | pairs where the smaller model on more tokens won in Lab 5.2's `(N, D)` grid: `5 of 6` pairs within 20 % compute, but the smaller model has `10`–`20 %` more compute in `4` of them, and interpolated to equal compute one flips (`3.5827` vs `3.5751`) | Ch 5.2, Lab 5.2 |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Fitted slope turns positive (`+0.035`, `R² = 0.17`, `+52.9 %` error) | Sweep mixed token budgets `D` across sizes, confounding `N` with `D` | Hold `D`, data mix, and cosine schedule end fixed across every size in the fit |
| Forecast predicts impossible negative loss (`−64.5` at `100×` size) | Fitted `L = a · N + b` in linear space instead of log-log space | Always fit power laws in `log(N)`–`log(L)` space |
| Forecast error grows systematically (`−2.3 %` at `2.8×`, `−6.5 %` at `12.4×`) | Single power law bends when fixed `D` or irreducible floor `E` takes over; part of the miss is one learning-rate outlier inside the 3-point fit (`−0.05 %` / `−3.63 %` with one rate, first seed) | Include the `E + A/N^α + B/D^β` form, tune the learning rate the same way for every size, and keep extrapolation range modest |

## Related

- [FLOP and FLOP/s](flop-and-flop-s.html)
- [Perplexity](perplexity.html)
- [Data parallelism and all-reduce](data-parallelism-and-all-reduce.html)
- [Ch 5.2 · Scaling Laws](../vol-5/ch-5-2.html)
- [Lab 5.2](../vol-5/lab-5-2.html)
