"""How many training tokens does the Lab 5.2 sweep really see? (Ch 5.2 part 3, "Tokens")

get_batch draws BATCH start indices per step with torch.randint(0, len(data) - T - 1, (batch,), generator=gen):
sampling WITH replacement. This script repeats that exact draw (reference setting: T = 256, batch = 64,
1,500 steps, generator seeded with the run's seed 1337 and 1338) over the 28,302,567 training tokens
(data/lab-3-3-tinygpt/reruns/data_and_checks.csv) and counts, for every training token, in how many
sampled input windows it appears. No data download and no model: only the indices matter.

Run: python3 data/lab-5-2-scaling/reruns/sampling_coverage.py   (needs torch and numpy)
"""
import math
import numpy as np
import torch

N_TRAIN = 28_302_567            # training tokens (Lab 3.3 rerun, data_and_checks.csv)
T, BATCH, STEPS = 256, 64, 1500

for seed in (1337, 1338):
    gen = torch.Generator().manual_seed(seed)
    starts = np.concatenate([torch.randint(0, N_TRAIN - T - 1, (BATCH,), generator=gen).numpy() for _ in range(STEPS)])
    diff = np.zeros(N_TRAIN + T + 2, dtype=np.int32)
    np.add.at(diff, starts, 1)
    np.add.at(diff, starts + T, -1)
    count = np.cumsum(diff)[:N_TRAIN]
    drawn = len(starts) * T
    print(f"seed {seed}: windows {len(starts):,}  tokens drawn {drawn:,} = {drawn / N_TRAIN:.4f} passes")
    for k in (0, 1):
        print(f"  seen {k} times: {100 * np.mean(count == k):6.2f} % of corpus tokens")
    print(f"  seen 2 or more times: {100 * np.mean(count >= 2):6.2f} % = {int(np.sum(count >= 2)):,} tokens;  most-seen token {int(count.max())} times")
    print(f"  seen at least once: {100 * np.mean(count >= 1):6.2f} %")

lam = STEPS * BATCH * T / N_TRAIN
print(f"Poisson expectation with mean {lam:.4f} windows per token: 0 times {100 * math.exp(-lam):.2f} %, "
      f"2+ times {100 * (1 - (1 + lam) * math.exp(-lam)):.2f} %")
