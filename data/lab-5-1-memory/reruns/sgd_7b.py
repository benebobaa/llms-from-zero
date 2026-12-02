"""CPU rerun of Lab 5.1 playground 7b, every step (not only 0/5/15/25), SGD lr = 0.08, K = 8.
Run from the repo root: uv run --with torch python data/lab-5-1-memory/reruns/sgd_7b.py"""
import math, os, pathlib, torch, torch.nn as nn, torch.nn.functional as F

src = pathlib.Path("notebooks/src/lab-5-1-memory.py").read_text()
a = src.index("class CausalSelfAttention"); b = src.index("def count_params")
exec(src[a:b])  # SmallGPT exactly as in the notebook

tiny_cfg = dict(vocab_size=128, seq_len=64, d_model=128, n_layer=4, n_head=4)
x = torch.stack([(torch.arange(64) + i) % 32 for i in range(16)])
y = torch.roll(x, -1, dims=1)
print(f"torch {torch.__version__}, cpu")
traces = {}
for mode in ("full_batch_16", "accum_8_scaled", "accum_8_UNSCALED"):
    torch.manual_seed(0)
    m = SmallGPT(**tiny_cfg)
    opt = torch.optim.SGD(m.parameters(), lr=0.08)
    losses, gn = [], []
    for step in range(26):
        opt.zero_grad(set_to_none=True)
        if mode == "full_batch_16":
            loss = F.cross_entropy(m(x).reshape(-1, 128), y.reshape(-1)); loss.backward(); sl = loss.item()
        else:
            sl = 0.0
            for k in range(8):
                s = slice(k * 2, (k + 1) * 2)
                l = F.cross_entropy(m(x[s]).reshape(-1, 128), y[s].reshape(-1))
                sl += l.item() / 8.0
                (l / 8.0 if mode == "accum_8_scaled" else l).backward()
        gn.append(math.sqrt(sum(p.grad.pow(2).sum().item() for p in m.parameters())))
        losses.append(sl)
        opt.step()
    traces[mode] = (losses, gn)
print("step | " + " | ".join(f"{k:>17s}" for k in traces))
for s in range(26):
    print(f"{s:4d} | " + " | ".join(f"{traces[k][0][s]:17.4f}" for k in traces))
print("step-0 gradient norms:", {k: round(v[1][0], 3) for k, v in traces.items()})
u = traces["accum_8_UNSCALED"][0]
print(f"unscaled: start {u[0]:.4f}, max {max(u):.4f} at step {u.index(max(u))}, end {u[-1]:.4f}")
