"""CPU checks of 16-bit rounding claims in Ch 5.1 (parts 3 and 4).
Run from the repo root: uv run --with torch python data/lab-5-1-memory/reruns/rounding.py"""
import torch
print(f"torch {torch.__version__}, cpu")

print("\nfp16: where do tiny positive values go? (smallest subnormal = 2^-24 = 5.96e-8)")
for name, v in [("2^-26", 2**-26), ("2^-25 (exact half)", 2**-25), ("1.5 * 2^-25", 1.5 * 2**-25),
                ("0.9 * 2^-24", 0.9 * 2**-24), ("2^-24", 2**-24)]:
    print(f"   {name:20s} {v:.3e} -> fp16 {torch.tensor(v, dtype=torch.float16).item():.3e}")

print("\nA step of -1e-4 (the AdamW step is about lr) against weights of different size:")
for dt in (torch.bfloat16, torch.float16):
    for w in (1.0, 0.1, 0.02, 0.005):
        t = torch.tensor(w, dtype=dt)
        after = (t - torch.tensor(1e-4, dtype=dt)).item()
        gap = (torch.nextafter(t, torch.tensor(0.0, dtype=dt)) - t).abs().item()
        print(f"   {str(dt)[6:]:9s} w = {t.item():.6f}  gap below = {gap:.3e}  w - 1e-4 -> {after:.6f}  "
              f"{'moved' if after != t.item() else 'STALLED'}")

print("\nAn update below half the gap rounds back. Half the gap as a fraction of |w| lies between:")
for dt, mant in ((torch.bfloat16, 7), (torch.float16, 10)):
    print(f"   {str(dt)[6:]:9s} 2^-{mant+2} = {2**-(mant+2):.3e} (w just below a power of two) "
          f"and 2^-{mant+1} = {2**-(mant+1):.3e} (w just above one)")
