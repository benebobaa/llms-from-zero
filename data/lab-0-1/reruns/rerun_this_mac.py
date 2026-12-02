"""CPU and Apple-GPU rerun of Lab 0.1 on this Mac (technical review g-1, findings 2 and 4).
Uses the notebook's own sync() and time_matmul() (read from notebooks/src/lab-0-1-setup.py).
Part A: float32 CPU sweep n = 128 ... 4096, and the MPS float32 / float16 sweep.
Part B: playground 8a as the notebook writes it, run on this Mac's GPU (mps) three times.
Run: python3 rerun_this_mac.py > rerun_this_mac-output.txt   (python with torch installed)
These are new measurements on a machine that was running other jobs: the shape matters, not the digits.
"""
import pathlib
import platform
import re
import time

import torch

SRC = pathlib.Path(__file__).resolve().parents[3] / "notebooks/src/lab-0-1-setup.py"
text = SRC.read_text(encoding="utf-8")
cells = re.split(r"^# %%.*$", text, flags=re.M)
ns = {"torch": torch, "time": time}
for c in cells:
    if "def sync(device)" in c:
        exec(compile(c.split("\ns, g = time_matmul")[0], str(SRC), "exec"), ns)
sync, time_matmul = ns["sync"], ns["time_matmul"]

print(f"Python {platform.python_version()} | {platform.system()} {platform.machine()} | PyTorch {torch.__version__} "
      f"| CPU threads {torch.get_num_threads()} | mps {torch.backends.mps.is_available()}")
SIZES = [128, 256, 512, 1024, 2048, 4096]
print("PART A: GFLOP/s (median of 5)")
res = {}
for dev, dt in (("cpu", torch.float32), ("mps", torch.float32), ("mps", torch.float16)):
    row = []
    for n in SIZES:
        s, g = time_matmul(n, dev, dt)
        row.append(g)
        res[(dev, str(dt), n)] = g
    print(f"  {dev:3s} {str(dt).replace('torch.', ''):8s} " + "  ".join(f"n={n}: {g:8.1f}" for n, g in zip(SIZES, row)))
cpu = [res[("cpu", "torch.float32", n)] for n in SIZES]
print(f"  CPU float32 peak at n={SIZES[cpu.index(max(cpu))]} ({max(cpu):.1f}); at n=4096 {cpu[-1]:.1f} "
      f"({100 * (cpu[-1] / max(cpu) - 1):+.1f} % from the peak)")
print(f"  mps/cpu at n=4096: float32 {res[('mps', 'torch.float32', 4096)] / cpu[-1]:.2f}x, "
      f"float16 {res[('mps', 'torch.float16', 4096)] / cpu[-1]:.2f}x")

print("PART B: playground 8a on mps (the notebook's cell), three runs; M1 GPU float32 matmul measured in part A at n=4096 for comparison")
for run in range(3):
    dev, n = "mps", 4096
    a = torch.randn(n, n, device=dev)
    b = torch.randn(n, n, device=dev)
    a @ b
    sync(dev)
    start = time.perf_counter()
    for _ in range(10):
        c = a @ b
    elapsed = time.perf_counter() - start
    print(f"  run {run + 1}: {dev}: 'measured' {10 * 2 * n**3 / elapsed / 1e12:.1f} TFLOP/s")
    sync(dev)
