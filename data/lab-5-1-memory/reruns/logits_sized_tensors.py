"""Which tensors of an fp32 SmallGPT step have the size of the [B, T, V] logits (the 1,024 MiB of playground
7c)? Records every op output with B*T*V elements during forward + backward at B = 2, T = 512, and then does
the 7c arithmetic from the measured CSVs (not a GPU run: the shapes are the same, the byte counts scale
with B). Run from the repo root: uv run --with torch python data/lab-5-1-memory/reruns/logits_sized_tensors.py"""
import csv, math, pathlib, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

src = pathlib.Path("notebooks/src/lab-5-1-memory.py").read_text()
a = src.index("class CausalSelfAttention"); b = src.index("def count_params")
exec(src[a:b])
print(f"torch {torch.__version__}, cpu")

B, T, V = 2, 512, 8192
class Rec(TorchDispatchMode):
    def __init__(self): super().__init__(); self.rows = []
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        outs = out if isinstance(out, (tuple, list)) else (out,)
        for o in outs:
            if isinstance(o, torch.Tensor) and o.numel() == B * T * V and o.dtype == torch.float32:
                self.rows.append(str(func))
        return out

torch.manual_seed(0)
m = SmallGPT(vocab_size=V, seq_len=T, d_model=512, n_layer=8, n_head=8)
x = torch.randint(0, V, (B, T)); y = torch.randint(0, V, (B, T))
rec = Rec()
with rec:
    loss = F.cross_entropy(m(x).reshape(-1, V), y.reshape(-1))
    n_fwd = len(rec.rows)
    loss.backward()
print(f"fp32 ops that output exactly B*T*V elements: {n_fwd} in forward, {len(rec.rows) - n_fwd} in backward")
for i, r in enumerate(rec.rows):
    print(f"   {'fwd' if i < n_fwd else 'bwd'}  {r}")

print("\n7c arithmetic from the measured CSVs (B = 64, T = 512, fp32, SDPA):")
rows = list(csv.DictReader(open("data/lab-5-1-memory/activation-growth.csv")))
r = next(r for r in rows if r["attention"] == "sdpa" and r["precision"] == "fp32" and r["seq_len"] == "512")
act4 = float(r["activations_mb"]); w_mb = 119.75
logits_term_mb = 4 * 512 * 8192 * 8 / 1e6
blocks_per_seq = (act4 - logits_term_mb) / 4
blocks64_gib = blocks_per_seq * 64 * 1e6 / 2**30
gib_each = B * 0 + 64 * 512 * 8192 * 4 / 2**30
print(f"   activations at B = 4: {act4} MB, of which logits terms (8 B/elem): {logits_term_mb:.2f} MB")
print(f"   block activations per sequence: {blocks_per_seq:.2f} MB; at B = 64: {blocks64_gib:.3f} GiB")
print(f"   weights: {w_mb} MB = {w_mb*1e6/2**30:.4f} GiB; one [B,T,V] fp32 tensor at B = 64: {gib_each:.3f} GiB")
base = blocks64_gib + w_mb * 1e6 / 2**30
print(f"   weights + block activations = {base:.3f} GiB; with 1, 2, 3 such tensors live: "
      f"{base+gib_each:.3f}, {base+2*gib_each:.3f}, {base+3*gib_each:.3f} GiB")
print("   reported by PyTorch before the failed allocation: 10.40 GiB allocated")

print("\n7c: free memory against the request (MiB, from the error message):")
print(f"   free 856.88 + reserved-unallocated 246.47 = {856.88 + 246.47:.2f} MiB against a 1024.00 MiB request")
N, L, d, Bb, TT = 29_676_544, 8, 512, 64, 512
static = 16 * N; blocks = 19 * L * Bb * TT * d * 4; logits = Bb * TT * V * 8
tot = static + blocks + logits
print(f"   chapter formula at B = 64: static {static/1e9:.3f} GB + blocks {blocks/1e9:.2f} GB + logits {logits/1e9:.3f} GB "
      f"= {tot/1e9:.2f} GB = {tot/2**30:.2f} GiB against 11.63 GiB = {11.63*2**30/1e9:.2f} GB total capacity")

print("\nch-5-1 part 2: estimate vs measured activations (est - meas) / meas, from activation-growth.csv")
for att, prec in (("eager", "fp32"), ("sdpa", "fp32"), ("sdpa", "bf16")):
    errs = []
    for t in ("128", "256", "512", "1024"):
        r = next(r for r in rows if r["attention"] == att and r["precision"] == prec and r["seq_len"] == t)
        errs.append(100 * (float(r["est_activations_mb"]) - float(r["activations_mb"])) / float(r["activations_mb"]))
    print(f"   {att:5s} {prec}: " + "  ".join(f"T={t}: {e:+.1f} %" for t, e in zip((128, 256, 512, 1024), errs)))
s = [float(next(r for r in rows if r["attention"] == "sdpa" and r["precision"] == "fp32" and r["seq_len"] == t)["activations_mb"]) for t in ("128", "256", "512", "1024")]
print("   SDPA fp32 growth per doubling of T: " + ", ".join(f"{s[i+1]/s[i]:.2f}x" for i in range(3)))

print("\nreview Q8: 24 layers, d = 2,048, V = 50,257 (no position table):")
p = 12 * 24 * 2048**2 + 50257 * 2048
print(f"   parameters {p:,} = {p/1e9:.2f} B; 16N = {16*p/1e9:.1f} GB; tokens per step 512 * 4,096 = {512*4096:,}")
