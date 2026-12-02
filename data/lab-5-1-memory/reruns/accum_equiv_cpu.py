"""CPU rerun of Lab 5.1 section 3e (B = 16 in one pass vs 4 x 4 accumulated, T = 128), to show how much
the bf16 figure depends on the kernel. Same cell as the notebook, CPU autocast instead of CUDA.
Run from the repo root: uv run --with torch python data/lab-5-1-memory/reruns/accum_equiv_cpu.py"""
import math, pathlib, torch, torch.nn as nn, torch.nn.functional as F

src = pathlib.Path("notebooks/src/lab-5-1-memory.py").read_text()
a = src.index("class CausalSelfAttention"); b = src.index("def count_params")
exec(src[a:b])
print(f"torch {torch.__version__}, cpu")
cfg = dict(vocab_size=8192, seq_len=128, d_model=512, n_layer=8, n_head=8)
for prec, use_bf16 in (("fp32", False), ("bf16", True)):
    torch.manual_seed(42)
    x = torch.randint(0, 8192, (16, 128)); y = torch.randint(0, 8192, (16, 128))
    torch.manual_seed(0); big = SmallGPT(**cfg)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
        lb = F.cross_entropy(big(x).reshape(-1, 8192), y.reshape(-1))
    lb.backward(); gb = [p.grad.clone() for p in big.parameters()]
    torch.manual_seed(0); acc = SmallGPT(**cfg); ls = 0.0
    for k in range(4):
        s = slice(k * 4, (k + 1) * 4)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
            l = F.cross_entropy(acc(x[s]).reshape(-1, 8192), y[s].reshape(-1)) / 4
        ls += l.item(); l.backward()
    ga = [p.grad.clone() for p in acc.parameters()]
    mad = max((u - v).abs().max().item() for u, v in zip(gb, ga)); mg = max(u.abs().max().item() for u in gb)
    print(f"{prec}: loss_big={lb.item():.6f} loss_accum={ls:.6f} max_abs_diff={mad:.3e} max_grad={mg:.3e} rel_diff={mad/mg:.3e}")
