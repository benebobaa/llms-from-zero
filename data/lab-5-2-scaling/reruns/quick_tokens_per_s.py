"""Training speed of the Lab 5.2 quick setting on a laptop CPU (Lab 5.2 "Versions tested").

The lab page used to say that a smoke test on an Apple laptop "ran at 13,400 to 19,100 tokens per second"; that
printout was not saved. This script measures it again: the quick setting's five sizes (T = 128, batch 16 windows,
AdamW, float32, V = 19,040) for 8 training steps each on random token ids (speed does not depend on the data),
after 2 untimed warm-up steps, with the notebook's own GPT (read from notebooks/src/lab-5-2-scaling.py).
Tokens per second = 8 x 16 x 128 / seconds. The machine is not idle; the load average is printed.
The VM's figures for the same sizes are in runs-quick.csv (tokens_per_s).

Run: python3 data/lab-5-2-scaling/reruns/quick_tokens_per_s.py   (needs torch)
"""
import os
import pathlib
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass

ROOT = pathlib.Path(__file__).resolve().parents[3]
src = (ROOT / "notebooks/src/lab-5-2-scaling.py").read_text()
import math  # noqa: E402,F401  (used by the exec'd GPT code)
V, T, BATCH, STEPS = 19_040, 128, 16, 8
exec(src[src.index("@dataclass\nclass GPTConfig"):src.index("def n_nonembedding")], globals())

print(f"PyTorch {torch.__version__}, {os.cpu_count()} logical cores, torch threads {torch.get_num_threads()}, "
      f"load average before: {os.getloadavg()[0]:.1f}")
import csv  # noqa: E402
vm = {(int(r["d_model"]), int(r["n_layer"])): int(r["tokens_per_s"]) for r in csv.DictReader((ROOT / "data/lab-5-2-scaling/runs-quick.csv").open())
      if r["steps"] == "500"}                                        # the VM's full-budget runs
for d, L in [(32, 2), (48, 2), (64, 2), (96, 2), (128, 3)]:
    torch.manual_seed(0)
    model = GPT(config_for(d, L, T))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randint(0, V, (BATCH, T))
    for i in range(2 + STEPS):
        if i == 2:
            t0 = time.perf_counter()
        _, loss = model(x, x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    s = time.perf_counter() - t0
    rate = STEPS * BATCH * T / s
    print(f"({d:3d}, {L}): {rate:8,.0f} tokens per second  ({s:.2f} s for {STEPS} steps);  the VM trained the same size at "
          f"{vm[(d, L)]:,} (full-budget run in runs-quick.csv): this CPU is {rate / vm[(d, L)]:.1f}x faster")
