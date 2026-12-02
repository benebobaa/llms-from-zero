"""CPU rerun of Lab 4.3's online-softmax numbers (Ch 4.3 part 2, playground 8a, Review Q6).
Run from the repo root: uv run --python 3.12 --with torch python data/lab-4-3-triton/reruns/online_softmax_cpu.py"""
import math
import torch

print(f"torch {torch.__version__}, cpu, float64\n")

x = torch.tensor([2.0, 1.0, 4.0, 0.0], dtype=torch.float64)
v = torch.tensor([10.0, 20.0, 30.0, 40.0], dtype=torch.float64)

# Full row
m_full = x.max(); e_full = torch.exp(x - m_full); l_full = e_full.sum(); p_full = e_full / l_full
o_full = (p_full * v).sum()
print(f"full row : m = {m_full.item():.1f}, exp = {[round(z, 6) for z in e_full.tolist()]}, "
      f"l = {l_full.item():.6f}, o~ = {(e_full * v).sum().item():.6f}, o = {o_full.item():.6f}")

# Online, two chunks [2, 1] and [4, 0]
c1x, c1v, c2x, c2v = x[:2], v[:2], x[2:], v[2:]
m1 = c1x.max(); e1 = torch.exp(c1x - m1); l1 = e1.sum(); o1 = (e1 * c1v).sum()
print(f"chunk 1  : m1 = {m1.item():.1f}, exp = {[round(z, 6) for z in e1.tolist()]}, l1 = {l1.item():.6f}, "
      f"o~1 = {o1.item():.6f}, o1/l1 = {(o1 / l1).item():.6f}")
m2 = torch.maximum(m1, c2x.max()); alpha = torch.exp(m1 - m2); e2 = torch.exp(c2x - m2)
l2 = l1 * alpha + e2.sum(); o2 = o1 * alpha + (e2 * c2v).sum()
print(f"rescale  : alpha = {alpha.item():.6f}, l1*alpha = {(l1 * alpha).item():.6f}, o~1*alpha = {(o1 * alpha).item():.6f}")
print(f"chunk 2  : exp = {[round(z, 6) for z in e2.tolist()]}, sum = {e2.sum().item():.6f}, "
      f"sum(e2*v) = {(e2 * c2v).sum().item():.6f}")
print(f"online   : l2 = {l2.item():.6f}, o~2 = {o2.item():.6f}, o = {(o2 / l2).item():.6f}, "
      f"|o_online - o_full| = {abs((o2 / l2 - o_full).item()):.2e}")

# Playground 8a: no rescaling
l_bad = l1 + e2.sum(); o_bad = (o1 + (e2 * c2v).sum()) / l_bad
print(f"\n8a bug   : l_bad = {l_bad.item():.6f}, o_bad = {o_bad.item():.6f}, error = {abs((o_bad - o_full).item()):.6f}, "
      f"e^2 = {math.exp(2):.2f}")
p_hybrid = torch.exp(x - m2) / l_bad
print(f"8a notebook line: sum(exp(x - m2) / l_bad) = {p_hybrid.sum().item():.6f}   (correct numerators, wrong denominator)")
# What the buggy loop actually uses: chunk 1's terms shifted by m1 = 2, chunk 2's by m2 = 4, all over l_bad
w_implied = torch.cat([e1, e2]) / l_bad
print(f"8a weights the buggy loop effectively applies: {[round(z, 6) for z in w_implied.tolist()]}, "
      f"sum = {w_implied.sum().item():.6f}  (still 1, so a sum-to-1 check cannot catch the bug)")
print(f"   correct weights: {[round(z, 6) for z in p_full.tolist()]}; chunk-1 weight ratio implied/correct = "
      f"{(w_implied[0] / p_full[0]).item():.4f}")

# Is the printed zero luck? 200 random 4-element rows, same two-chunk update, float64
torch.manual_seed(0)
zero = 0
worst = 0.0
for _ in range(200):
    xs = torch.randn(4, dtype=torch.float64); vs = torch.randn(4, dtype=torch.float64)
    pf = torch.softmax(xs, 0); of = (pf * vs).sum()
    a1 = xs[:2]; a2 = xs[2:]
    mm1 = a1.max(); ee1 = torch.exp(a1 - mm1); ll1 = ee1.sum(); oo1 = (ee1 * vs[:2]).sum()
    mm2 = torch.maximum(mm1, a2.max()); al = torch.exp(mm1 - mm2); ee2 = torch.exp(a2 - mm2)
    ll2 = ll1 * al + ee2.sum(); oo2 = oo1 * al + (ee2 * vs[2:]).sum()
    d = abs((oo2 / ll2 - of).item())
    zero += d == 0.0
    worst = max(worst, d)
print(f"\n200 random float64 4-element cases (seed 0), same update: exactly 0.0 in {zero}, "
      f"a last-bit difference in {200 - zero}, worst {worst:.2e}")
