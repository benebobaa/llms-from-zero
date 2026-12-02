"""L0H2 (the flat head) under three ways of removing it: zeros, the notebook's global mean (one vector averaged over all
positions of windows 256..511), and a per-position mean (one vector per position, same windows). Also how much the head's
output differs between positions. CPU, float32, the reference checkpoint.
Run from the repo root: TS120=<slice> uv run --with torch --with tiktoken --with numpy python data/lab-3-4-inside/reruns/mean_ablation_per_position.py"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parent))
from common34 import *
base = mean_loss(WIN_X[EVAL], WIN_Y[EVAL]); print(f"baseline loss on the 256 evaluation windows (float32 cpu): {base:.4f}   (book: 2.0392)")
sum_pos = torch.zeros(T, DH); sum_glob = torch.zeros(DH); cnt = 0
for i in range(256, 512, 32):
    xb = WIN_X[i:i + 32]; ho = run(xb, head_out=True)["head_out"][0][:, 2]       # layer 0, head 2: [B, T, DH]
    sum_pos += ho.sum(0); sum_glob += ho.sum((0, 1)); cnt += len(xb)
posmean = sum_pos / cnt; glob = sum_glob / (cnt * T)
rise = {}
for label, val in (("zeros", None), ("global mean (the notebook's mean-ablation)", glob), ("per-position mean", posmean)):
    rise[label] = mean_loss(WIN_X[EVAL], WIN_Y[EVAL], {(0, 2): val}) - base
    print(f"L0H2 replaced by {label:44s}: loss rise {rise[label]:+.3f}")
ho = run(WIN_X[:64], head_out=True)["head_out"][0][:, 2]
print(f"L0H2 output: norm of the global mean {glob.norm().item():.2f}; mean over positions of |per-position mean - global mean| {(posmean - glob).norm(dim=-1).mean().item():.2f};"
      f" mean spread across windows at one position {ho.std(0).norm(dim=-1).mean().item():.2f}")
r = run(WIN_X[:64], att=True)["att"][0][:, 2]
print(f"L0H2 weight on position 0 from positions >= 1: {r[:, 1:, 0].mean().item():.3f} (an evenly spread head: {np.mean([1 / (t + 1) for t in range(1, T)]):.3f})")

import csv
with open(pathlib.Path(__file__).parent / "mean_ablation_per_position.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["L0H2 is replaced by", "loss rise on the 256 evaluation windows (baseline %.4f)" % base])
    for label, v in rise.items(): w.writerow([label, round(v, 4)])
    w.writerow(["(norm of the global mean output)", round(glob.norm().item(), 2)])
    w.writerow(["(mean over positions of the norm of per-position mean minus global mean)", round((posmean - glob).norm(dim=-1).mean().item(), 2)])
    w.writerow(["(mean spread across windows at one position)", round(ho.std(0).norm(dim=-1).mean().item(), 2)])
