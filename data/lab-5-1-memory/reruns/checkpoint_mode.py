"""Is grad mode on inside torch.utils.checkpoint.checkpoint(..., use_reentrant=False)? (Ch 5.1 part 5)
Run from the repo root: uv run --with torch python data/lab-5-1-memory/reruns/checkpoint_mode.py"""
import torch
from torch.utils.checkpoint import checkpoint
print(f"torch {torch.__version__}, cpu")
for reentrant in (True, False):
    seen = []
    def fn(x):
        seen.append(torch.is_grad_enabled()); return x * 2
    x = torch.randn(3, requires_grad=True)
    checkpoint(fn, x, use_reentrant=reentrant).sum().backward()
    print(f"use_reentrant={reentrant}: grad mode inside the first (forward) call = {seen[0]}, "
          f"forward-time calls = 1")
