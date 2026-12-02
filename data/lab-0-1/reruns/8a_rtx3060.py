"""RTX 3060 rerun of Lab 0.1 failure playground 8a ("The impossible speed-up"), 3 runs.

Uses sync() from notebooks/src/lab-0-1-setup.py and runs the exact section 8a cell three times on CUDA.
Run on the ai VM with the PyTorch 2.15.0+cu132 venv (same stack as data/lab-0-1/rtx3060-vm.csv):
    /home/book/work/lfs61/.venv/bin/python 8a_rtx3060.py > 8a-rtx3060.txt
"""
import pathlib
import platform
import re
import subprocess
import time

import torch


def find_source():
    here = pathlib.Path(__file__).resolve()
    for cand in (
        here.parents[3] / "notebooks/src/lab-0-1-setup.py" if len(here.parents) > 3 else pathlib.Path("__none__"),
        here.parent / "lab-0-1-setup.py",
        pathlib.Path("notebooks/src/lab-0-1-setup.py"),
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError("lab-0-1-setup.py not found")


SRC = find_source()
text = SRC.read_text(encoding="utf-8")
cells = re.split(r"^# %%.*$", text, flags=re.M)
ns = {"torch": torch, "time": time}
for c in cells:
    if "def sync(device)" in c:
        exec(compile(c.split("\ns, g = time_matmul")[0], str(SRC), "exec"), ns)
sync = ns["sync"]

assert torch.cuda.is_available(), "CUDA GPU required"
driver = subprocess.run(
    ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
    capture_output=True, text=True, check=True,
).stdout.strip()
print(
    f"Python {platform.python_version()} | {platform.system()} {platform.machine()} "
    f"| PyTorch {torch.__version__} | CUDA {torch.version.cuda} "
    f"| GPU: {torch.cuda.get_device_name(0)} | driver {driver}"
)
print("Playground 8a ('The impossible speed-up') on cuda, 3 runs (exact notebook cell, n = 4096, 10 matmuls, no sync):")

vals = []
for run in range(1, 4):
    dev = "cuda"
    n = 4096
    a = torch.randn(n, n, device=dev)
    b = torch.randn(n, n, device=dev)
    a @ b
    sync(dev)
    start = time.perf_counter()
    for _ in range(10):
        c = a @ b  # no sync inside the timed region
    elapsed = time.perf_counter() - start
    tflops = 10 * 2 * n**3 / elapsed / 1e12
    vals.append(tflops)
    print(f"  run {run}: {dev}: 'measured' {tflops:.1f} TFLOP/s (elapsed {elapsed * 1e3:.3f} ms)")
    sync(dev)
    del a, b, c
    torch.cuda.empty_cache()

s = sorted(vals)
print(f"Summary (3 runs): median {s[1]:.1f} TFLOP/s, range {s[0]:.1f} to {s[2]:.1f} TFLOP/s")
