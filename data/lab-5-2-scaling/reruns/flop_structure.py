"""What does FlopCounterMode count in Lab 5.2's "counted FLOPs"? (Ch 5.2 part 1, Lab 5.2 step 3)

Rebuilds the notebook's GPT (the classes are read from notebooks/src/lab-5-2-scaling.py, so they cannot drift),
runs FlopCounterMode on one forward + backward pass of all six reference sizes (T = 256, V = 19,040), and
splits the count into the part that is a plain matrix product and the part that is attention.
It checks (a) the counts equal data/lab-5-2-scaling/flop-check.csv, (b) the count is exactly
6(12 L d^2 + V d) + 14 L d T, (c) the counter gives the same attention FLOPs with is_causal True and False,
(d) what the textbook formula 6(N + V d) + 12 L d T differs by, and (e) what a kernel that skips the masked half
would count (half of the attention term; an arithmetic estimate, not a measurement).

Run: python3 data/lab-5-2-scaling/reruns/flop_structure.py   (needs torch; CPU, a few seconds)
"""
import csv
import math
import pathlib
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from torch.utils.flop_counter import FlopCounterMode

ROOT = pathlib.Path(__file__).resolve().parents[3]
src = (ROOT / "notebooks/src/lab-5-2-scaling.py").read_text()
start = src.index("@dataclass\nclass GPTConfig")
end = src.index("def n_nonembedding")
V, T = 19_040, 256
exec(src[start:end], globals())          # GPTConfig, CausalSelfAttention, Block, GPT, count_params, config_for


def n_blocks(d, L):
    return L * (12 * d * d + 13 * d)


def counted(d, L, causal=True):
    torch.manual_seed(0)
    m = GPT(config_for(d, L, T))
    if not causal:                        # same model, attention called with is_causal=False
        for b in m.blocks:
            b.attn.forward = (lambda mod: lambda x: mod.drop(mod.proj(F.scaled_dot_product_attention(
                *(t.view(x.shape[0], x.shape[1], mod.n_head, x.shape[2] // mod.n_head).transpose(1, 2)
                  for t in mod.qkv(x).split(x.shape[2], dim=2)), is_causal=False).transpose(1, 2).reshape(x.shape))))(b.attn)
    x = torch.randint(0, V, (2, T))
    with FlopCounterMode(display=False) as fc:
        _, loss = m(x, x)
        loss.backward()
    return fc.get_total_flops() / (2 * T)


csv_rows = {(int(r["d_model"]), int(r["n_layer"])): float(r["counted_per_token"])
            for r in csv.DictReader((ROOT / "data/lab-5-2-scaling/flop-check.csv").open())}
print(f"{'size':>9} {'counted':>12} {'= csv':>6} {'6(12Ld2+Vd)':>12} {'14LdT':>11} {'rest':>5} {'causal=False':>13} "
      f"{'formula':>12} {'formula/counted':>16} {'+2LdT-78Ld':>11} {'if half masked':>15} {'saving':>7}")
for (d, L), csv_v in csv_rows.items():
    c, c_nc = counted(d, L), counted(d, L, causal=False)
    mm = 6 * (12 * L * d * d + V * d)
    att14 = 14 * L * d * T
    formula = 6 * (n_blocks(d, L) + V * d) + 12 * L * d * T
    half = c - att14 / 2
    print(f"{f'({d}, {L})':>9} {c:>12,.0f} {str(c == csv_v):>6} {mm:>12,} {att14:>11,} {c - mm - att14:>5.0f} {c_nc:>13,.0f} "
          f"{formula:>12,} {formula / c:>16.4f} {2 * L * d * T - 78 * L * d:>11,} {half:>15,.0f} {100 * (c - half) / c:>6.2f}%")

# Attention alone, so the 4 + 10 split is visible: one layer's SDPA, B*H*T*T*dh scale.
B, H, dh = 2, 4, 32
q, k, v = (torch.randn(B, H, T, dh, requires_grad=True) for _ in range(3))
for causal in (True, False):
    with FlopCounterMode(display=False) as fc:
        F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    fwd = fc.get_total_flops()
    with FlopCounterMode(display=False) as fc:
        F.scaled_dot_product_attention(q, k, v, is_causal=causal).sum().backward()
    tot = fc.get_total_flops()
    unit = B * T * (H * dh) * T          # B * T * d * T = tokens * d * T
    print(f"SDPA is_causal={causal}: forward {fwd / unit:.2f} x (tokens*d*T), forward+backward {tot / unit:.2f} x (tokens*d*T)")
