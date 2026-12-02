"""What one 1 x 256 forward pass with autograd on really 'keeps for backward' (playground 10c of Lab 3.3):
the notebook's counter adds up every tensor autograd saves, and that includes the model's own weights
(saved by reference, resident anyway). CPU, float32, the reference checkpoint.
Run from the repo root: TS120=<slice> uv run --with torch --with tiktoken --with numpy python data/lab-3-3-tinygpt/reruns/autograd_saved.py"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parent))
from common import *
m = load(); xx = torch.randint(0, V, (1, T), generator=torch.Generator().manual_seed(0))
params = {p.data_ptr() for p in m.parameters()}
tot = [0]; ptot = [0]; n = [0]; seen = {}
def pack(t):
    tot[0] += t.numel() * t.element_size(); n[0] += 1
    if t.data_ptr() in params: ptot[0] += t.numel() * t.element_size()
    return t
with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
    m(xx)
saved_total, saved_w = tot[0], ptot[0]
pb = sum(p.numel() * p.element_size() for p in m.parameters())
print(f"autograd on, 1 x {T} tokens: {n[0]} tensors saved, {tot[0] / 1e6:.3f} MB in total (the notebook's counter; the book's 22.1)")
print(f"  of which tensors that are the model's own parameters (same data_ptr): {ptot[0] / 1e6:.3f} MB")
print(f"  the rest, activations that exist only because grad mode is on: {(tot[0] - ptot[0]) / 1e6:.3f} MB")
print(f"  all parameters of the model: {pb / 1e6:.3f} MB (the tied output matrix alone {m.wte.weight.numel() * 4 / 1e6:.3f} MB)")
tot[0] = 0; n[0] = 0; ptot[0] = 0
with torch.no_grad(), torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
    m(xx)
print(f"under no_grad: {n[0]} tensors, {tot[0] / 1e6:.3f} MB saved")

import csv
with open(pathlib.Path(__file__).parent / "autograd_saved.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["case", "mb_saved_total", "mb_saved_that_are_weights", "mb_saved_activations"])
    w.writerow(["autograd on, 1 x 256 tokens", round(saved_total / 1e6, 3), round(saved_w / 1e6, 3), round((saved_total - saved_w) / 1e6, 3)])
    w.writerow(["no_grad", 0.0, 0.0, 0.0])
