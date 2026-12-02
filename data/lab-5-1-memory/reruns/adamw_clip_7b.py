"""CPU rerun for the 7b follow-up question: does the missing /K matter under AdamW, with and without
clip_grad_norm_(max_norm=1.0)? Same model, data and K = 8 as playground 7b; SGD with clipping and
AdamW (lr 1e-3, weight_decay 0.1) with and without clipping. Reports the loss and the pre-clip norm.
Run from the repo root: uv run --with torch python data/lab-5-1-memory/reruns/adamw_clip_7b.py"""
import math, pathlib, torch, torch.nn as nn, torch.nn.functional as F

src = pathlib.Path("notebooks/src/lab-5-1-memory.py").read_text()
a = src.index("class CausalSelfAttention"); b = src.index("def count_params")
exec(src[a:b])

tiny_cfg = dict(vocab_size=128, seq_len=64, d_model=128, n_layer=4, n_head=4)
x = torch.stack([(torch.arange(64) + i) % 32 for i in range(16)])
y = torch.roll(x, -1, dims=1)
print(f"torch {torch.__version__}, cpu")

def run(mode, optname, clip):
    torch.manual_seed(0)
    m = SmallGPT(**tiny_cfg)
    opt = (torch.optim.SGD(m.parameters(), lr=0.08) if optname == "sgd"
           else torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.1))
    out, norms = {}, {}
    for step in range(26):
        opt.zero_grad(set_to_none=True)
        if mode == "full":
            loss = F.cross_entropy(m(x).reshape(-1, 128), y.reshape(-1)); loss.backward(); sl = loss.item()
        else:
            sl = 0.0
            for k in range(8):
                s = slice(k * 2, (k + 1) * 2)
                l = F.cross_entropy(m(x[s]).reshape(-1, 128), y[s].reshape(-1))
                sl += l.item() / 8.0
                (l / 8.0 if mode == "scaled" else l).backward()
        n = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0 if clip else 1e9).item()
        out[step], norms[step] = sl, n
        opt.step()
    return out, norms

for optname, clip in (("sgd", True), ("adamw", False), ("adamw", True)):
    print(f"\n{optname}, clip_grad_norm_ 1.0 = {clip}")
    print("mode     | loss@0  loss@5  loss@15 loss@25 | pre-clip norm @0 / @25")
    for mode in ("full", "scaled", "unscaled"):
        l, n = run(mode, optname, clip)
        print(f"{mode:8s} | {l[0]:.4f}  {l[5]:.4f}  {l[15]:.4f}  {l[25]:.4f} | {n[0]:.3f} / {n[25]:.3f}")
