# %% [markdown]
# # Lab 0.1 · Your lab, and why language models need GPUs
#
# **Goal:** get a working PyTorch notebook (laptop, Kaggle or Colab), find out which processor
# it runs on, and measure the one operation that large language models spend most of their time
# on: multiplying big matrices. By the end you will have your own numbers for "how much faster is
# a GPU", and a first feel for why model size is measured in gigabytes.
#
# **Where to run it:**
#
# | Place | How | Processor you get |
# | --- | --- | --- |
# | Your laptop | `uv venv && uv pip install torch matplotlib jupyterlab`, then `uv run jupyter lab` | CPU; on an Apple-silicon Mac also the Apple GPU (`mps`) |
# | Kaggle | New notebook → Settings → Accelerator: GPU | an NVIDIA GPU (free weekly quota) |
# | Google Colab | Runtime → Change runtime type → GPU | an NVIDIA GPU (free, time-limited) |
#
# Run it on your laptop first. If you can, run it a second time on Kaggle or Colab and compare.
#
# **Versions tested:** printed by the last cell.

# %% [markdown]
# ## 1 · Which processors do I have?

# %%
import platform
import time

import torch

print("Python ", platform.python_version(), "|", platform.system(), platform.machine())
print("PyTorch", torch.__version__)
print("CPU threads PyTorch will use:", torch.get_num_threads())
print("NVIDIA GPU (cuda):", torch.cuda.is_available(),
      f"→ {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "")
print("Apple GPU (mps):  ", torch.backends.mps.is_available())

DEVICES = ["cpu"]
if torch.cuda.is_available():
    DEVICES.append("cuda")
elif torch.backends.mps.is_available():
    DEVICES.append("mps")
print("This lab will measure:", DEVICES)

# %% [markdown]
# ## 2 · Predict first
#
# Multiplying two `n × n` matrices takes `n³` multiplications and about as many additions:
# **2·n³ floating-point operations (FLOP)**. For `n = 4096` that is 2 × 4096³ ≈ **137 billion**.
#
# Write down two guesses before you run the next cells:
#
# 1. How many seconds will your laptop's CPU need for one 4096 × 4096 multiply?
# 2. How many times faster will a GPU be: 2×, 10×, 100×?

# %% [markdown]
# ## 3 · A fair stopwatch
#
# Timing code on a GPU has two traps, and this function avoids both:
#
# - **Warm-up.** The first call pays one-off costs (loading code onto the GPU, allocating
#   memory), so we run once before timing.
# - **Asynchrony.** Python only *queues* work for the GPU and moves on immediately. We must wait
#   for the GPU to finish (`synchronize`) before stopping the clock. Section 8a shows what
#   happens if you forget.

# %%
def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def time_matmul(n, device, dtype=torch.float32, repeats=5):
    a = torch.randn(n, n, device=device, dtype=dtype)
    b = torch.randn(n, n, device=device, dtype=dtype)
    a @ b                      # warm-up
    sync(device)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        a @ b
        sync(device)           # wait for the device to really finish
        times.append(time.perf_counter() - start)
    times.sort()
    seconds = times[len(times) // 2]   # the median: robust to one slow run
    return seconds, 2 * n**3 / seconds / 1e9   # (seconds, GFLOP/s)


s, g = time_matmul(1024, "cpu")
print(f"1024 × 1024 on cpu: {s * 1000:.1f} ms → {g:.0f} GFLOP/s")

# %% [markdown]
# ## 4 · Measure: the same multiply, growing sizes, every processor you have

# %%
SIZES = [128, 256, 512, 1024, 2048, 4096]
rows = []
for device in DEVICES:
    dtypes = [torch.float32] + ([torch.float16] if device != "cpu" else [])
    for dtype in dtypes:
        for n in SIZES:
            s, g = time_matmul(n, device, dtype)
            rows.append({"device": device, "dtype": str(dtype).replace("torch.", ""),
                         "n": n, "ms": round(s * 1000, 3), "gflops": round(g, 1)})
            print(f"{device:4s} {rows[-1]['dtype']:8s} n={n:5d}  {s * 1000:9.2f} ms  {g:9.1f} GFLOP/s")

# %% [markdown]
# Save your numbers: Review 0.1 asks you to compare them with a classmate's or with the book's.

# %%
import csv

name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else f"{platform.system()} {platform.machine()}"
with open("lab-0-1-results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["machine", "device", "dtype", "n", "ms", "gflops"])
    w.writeheader()
    for r in rows:
        w.writerow({"machine": name, **r})
print("saved lab-0-1-results.csv,", len(rows), "rows")

# %%
try:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    for device in DEVICES:
        for dtype in sorted({r["dtype"] for r in rows if r["device"] == device}):
            pts = [r for r in rows if r["device"] == device and r["dtype"] == dtype]
            ax.plot([r["n"] for r in pts], [r["gflops"] for r in pts], marker="o", label=f"{device} {dtype}")
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xlabel("matrix size n (n × n)"); ax.set_ylabel("GFLOP/s (higher is faster)")
    ax.legend(); ax.set_title("Matrix multiply speed")
    plt.tight_layout(); plt.show()
except ImportError:
    print("matplotlib not installed: skip the plot")

# %% [markdown]
# ## 5 · Checkpoint
#
# Your numbers depend on your machine, so check the *shape*, not the exact values:
#
# - On a GPU, GFLOP/s **rises with n** and then levels off. Small multiplies cannot keep the
#   hardware busy; big ones can. A CPU curve is **bumpier**: it can peak at a medium size and
#   then dip, so do not expect a smooth climb.
# - On a GPU, small sizes (128, 256) are often **no faster than the CPU**, sometimes slower:
#   starting work on the GPU has a fixed cost that a tiny multiply cannot hide.
# - At `n = 4096` a discrete NVIDIA GPU is **tens of times** faster than a CPU in `float16`, and
#   `float16` is faster again than `float32` there. On an Apple-silicon Mac the gap is small: the
#   M1's GPU is only about 2 times its CPU (and `float16` is not always faster than `float32`).
#
# The chapter (Ch 0.1) shows the book's own measurements on an Apple M1 laptop and an
# NVIDIA RTX 3060, so you can place yours.

# %% [markdown]
# ## 6 · How big is a model?
#
# A model is mostly a long list of numbers, its **parameters** (weights). Each one is stored in
# a few bytes: 4 in `float32`, 2 in `float16`/`bfloat16`, 1 or even 0.5 when *quantized*
# (Vol 6). Just *holding* a model needs `parameters × bytes per parameter`.

# %%
def gigabytes(params, bytes_per_param):
    return params * bytes_per_param / 1e9


for label, params in [("GPT-2 small", 124e6), ("a 1B model", 1e9), ("a 7B model", 7e9), ("a 70B model", 70e9)]:
    print(f"{label:12s}  float32 {gigabytes(params, 4):7.1f} GB   float16 {gigabytes(params, 2):7.1f} GB   "
          f"4-bit {gigabytes(params, 0.5):6.1f} GB")
if torch.cuda.is_available():
    print(f"\nyour GPU has {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB of memory")

# %% [markdown]
# Which of these fit on your GPU, or in your laptop's memory? Keep the answer: in Vol 6 you will
# see that holding the weights is only part of the bill.

# %% [markdown]
# ## 7 · Explore
#
# | Knob | Try | Question |
# | --- | --- | --- |
# | size | add `8192` to `SIZES` (GPU only) | Does GFLOP/s keep growing, or has it levelled off? |
# | dtype | `torch.bfloat16` on the GPU | Faster than `float32`? The same as `float16`? |
# | many small multiplies | time 1000 multiplies of 64 × 64 in a loop vs one 2048 × 2048 | Which does more FLOP per second, and why? |
# | threads | `torch.set_num_threads(1)` then re-run the CPU sweep | How much of your CPU speed came from using several cores? |

# %%
# your experiments here

# %% [markdown]
# ## 8 · Failure playground
#
# ### 8a · The impossible speed-up
#
# A classmate times the GPU without `synchronize` and reports an amazing number. Run it (on a
# GPU or an Apple GPU; on CPU only, read along).

# %%
dev = DEVICES[-1]
n = 4096
a = torch.randn(n, n, device=dev)
b = torch.randn(n, n, device=dev)
a @ b
sync(dev)
start = time.perf_counter()
for _ in range(10):
    c = a @ b               # no sync inside the timed region
elapsed = time.perf_counter() - start
print(f"{dev}: 'measured' {10 * 2 * n**3 / elapsed / 1e12:.1f} TFLOP/s")
sync(dev)

# %% [markdown]
# Symptom: on a GPU, the "measured" speed is far above what the chip can physically do (an
# RTX 3060's peak for `float32` is about 12.7 TFLOP/s; see Ch 0.1). Run the cell three times: the
# number changes a lot from run to run, but it stays far above the peak. What did the stopwatch
# actually measure? Fix it, and explain why the last `sync(dev)` line still takes a while.
# On a CPU the number looks normal: why does the CPU not have this trap?

# %% [markdown]
# ### 8b · Out of memory
#
# How big a matrix can you multiply? Compute before you allocate.

# %%
n = 65536
need = 3 * n * n * 4 / 1e9      # a, b and the result, float32
print(f"n = {n}: needs about {need:.0f} GB")
if dev == "cuda":
    try:
        a = torch.empty(n, n, device="cuda")
        b = torch.empty(n, n, device="cuda")
        c = a @ b
    except torch.OutOfMemoryError as e:
        print("OutOfMemoryError:", str(e).splitlines()[0][:160])
    finally:
        a = b = c = None
        torch.cuda.empty_cache()
else:
    print("skipped on", dev, ": asking a laptop for this much memory makes it swap, not fail cleanly")

# %% [markdown]
# Symptom: an `OutOfMemoryError` on the GPU (or the skip message). Read the error: how much did
# PyTorch try to allocate, and how much was free? What is the largest `n` that fits on your GPU
# for this multiply? Why does a laptop *swap* instead of failing cleanly, and why is that worse?

# %%
print("Versions tested:", f"Python {platform.python_version()}", f"PyTorch {torch.__version__}",
      f"on {name} ({', '.join(DEVICES)})")
