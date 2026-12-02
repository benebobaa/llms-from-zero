"""The repeated-token test of Ch 3.4 part 2, re-run from scratch (uniform random tokens, 200 sequences of 64 written twice,
seed 34, and the natural-text version), plus what a model that only knows token frequencies would pay on the same
uniform tokens (the unigram loss of the training counts + 1, as in Lab 3.3). CPU. Run from the repo root:
TS120=<slice> uv run --with torch --with tiktoken --with numpy python data/lab-3-4-inside/reruns/copy_test_unigram.py"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parent))
from common34 import *
HALF, NSEQ = 64, 200
@torch.no_grad()
def per_pos(rep):
    out = []
    for i in range(0, len(rep), 50):
        xb = rep[i:i + 50]; lg = run(xb)["logits"]; out.append(F.cross_entropy(lg[:, :-1].reshape(-1, V), xb[:, 1:].reshape(-1), reduction="none").view(len(xb), -1))
    return torch.cat(out)
g = torch.Generator().manual_seed(34); pool = torch.tensor([i for i in range(V) if i != EOTn])
first = pool[torch.randint(0, len(pool), (NSEQ, HALF), generator=g)]
pu = per_pos(torch.cat([first, first], 1))
print(f"uniform random tokens written twice: first copy {pu[:, :63].mean():.3f}, second copy {pu[:, 64:127].mean():.3f}   (book: 12.598 / 12.156)")
counts = np.bincount(trf, minlength=V) + 1.0; p = counts / counts.sum(); nl = -np.log(p)
print(f"a unigram predictor on tokens drawn uniformly from the {len(pool):,} non-<eot> ids would pay {nl[pool.numpy()].mean():.3f} per token;"
      f" the model pays {pu[:, :63].mean():.3f} on the first copy; log V = {math.log(V):.3f}")
base = mean_loss(WIN_X[EVAL], WIN_Y[EVAL])
print(f"model on ordinary validation text: {base:.4f}; unigram predictor on the validation tokens: {float(nl[vaf].mean()):.4f}")
print(f"share of the uniform-test drop (0.442) that a control with fresh tokens (0.301) also shows: {0.301 / 0.442:.2f}")

import csv
with open(pathlib.Path(__file__).parent / "copy_test_unigram.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["quantity", "value"])
    w.writerow(["model loss on the first copy, uniform random tokens", round(pu[:, :63].mean().item(), 3)]); w.writerow(["model loss on the second copy", round(pu[:, 64:127].mean().item(), 3)])
    w.writerow(["unigram predictor (train counts + 1) on tokens drawn uniformly from the 19,039 non-eot ids", round(float(nl[pool.numpy()].mean()), 3)]); w.writerow(["log V", round(math.log(V), 3)])
    w.writerow(["share of the 0.442 uniform-test drop that the fresh-token control (0.301) also shows", round(0.301 / 0.442, 2)])
