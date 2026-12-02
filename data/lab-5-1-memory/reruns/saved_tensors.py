"""CPU check of what one SmallGPT block keeps for backward, counted in units of B*T*d elements
(Ch 5.1 part 2, the "19 * B * T * d" figure), and of what autocast keeps (part 1).
Saved tensors are collected with torch.autograd.graph.saved_tensors_hooks and de-duplicated by
storage, so q, k, v (views of one qkv output) and aliases count once. Parameters are skipped.
Run from the repo root: uv run --with torch python data/lab-5-1-memory/reruns/saved_tensors.py"""
import math, pathlib, torch, torch.nn as nn, torch.nn.functional as F

src = pathlib.Path("notebooks/src/lab-5-1-memory.py").read_text()
a = src.index("class CausalSelfAttention"); b = src.index("def count_params")
exec(src[a:b])
print(f"torch {torch.__version__}, cpu")

B, T, d, H = 2, 128, 512, 8
unit = B * T * d


def saved_units(fn, params, dtype_filter=None):
    seen, rows = {}, []
    pset = {p.untyped_storage().data_ptr() for p in params}
    def pack(t):
        s = t.untyped_storage()
        key = s.data_ptr()
        if key not in pset and key not in seen:
            seen[key] = (tuple(t.shape), t.dtype, s.nbytes())
        return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = fn()
    return seen, out


for eager in (False, True):
    torch.manual_seed(0)
    blk = Block(d, H, eager=eager)
    x = torch.randn(B, T, d, requires_grad=True)
    seen, out = saved_units(lambda: blk(x), list(blk.parameters()))
    total_el = sum(n // 4 for (_, _, n) in seen.values())
    print(f"\nfp32 block, eager={eager}: {len(seen)} distinct saved storages")
    for shp, dt, n in seen.values():
        print(f"   shape {str(shp):22s} {n/4/unit:6.3f} x B*T*d")
    attn = B * H * T * T
    print(f"   total = {total_el/unit:.3f} x B*T*d   (B*H*T*T = {attn/unit:.3f} x B*T*d at T={T})")

print("\nautocast(bf16) on one nn.Linear 512 -> 512 (weights fp32):")
lin = nn.Linear(512, 512)
xx = torch.randn(4, 512, requires_grad=True)  # input needs grad, as inside a stack of blocks
with torch.autocast("cpu", dtype=torch.bfloat16):
    seen, y = saved_units(lambda: lin(xx), list(lin.parameters()))
    for shp, dt, n in seen.values():
        print(f"   saved {str(shp):14s} {dt}  {n} bytes")
    print(f"   grad_fn = {y.grad_fn.name()}, saved mat2 dtype = {y.grad_fn._saved_mat2.dtype}")
print(f"   fp32 weight bytes = {lin.weight.numel()*4}, bf16 copy bytes = {lin.weight.numel()*2}")
