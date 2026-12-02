# %% [markdown]
# # Lab 4.1 · Measure Your GPU and Draw its Roofline
#
# **Goal:** measure what your GPU can really do (memory bandwidth, matrix-multiply speed, the cost
# of launching one tiny operation, the gain from fusing a chain of operations), put every
# measurement on one roofline chart, and break the measurements three ways.
#
# **Runs on:** an NVIDIA GPU (a free Colab T4 was also tried; the book's numbers come from an RTX 3060).
# Without a GPU every cell still runs on CPU (or the Apple GPU `mps`) with smaller sizes, so you can
# read the code and the printed tables, but the roofline is a GPU story.
#
# **Versions tested:** printed by the last cell.

# %%
import csv
import math
import os
import pathlib
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

import torch
import torch.nn.functional as F

if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"
DEVICE = os.environ.get("LAB_DEVICE", DEVICE)  # e.g. LAB_DEVICE=cpu to force the CPU path
ON_GPU = DEVICE == "cuda"
print("PyTorch", torch.__version__, "| device:", DEVICE)


def sync(device=DEVICE):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def out_dir():
    forced = os.environ.get("LAB_OUT_DIR")
    if forced:
        d = pathlib.Path(forced)
        d.mkdir(parents=True, exist_ok=True)
        return d
    for candidate in (pathlib.Path("data"), pathlib.Path("../data")):
        if candidate.is_dir():
            d = candidate / "lab-4-1-roofline"
            d.mkdir(parents=True, exist_ok=True)
            return d
    return pathlib.Path(".")


def save_csv(name, rows):
    path = out_dir() / name
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("saved", path)


REF_NOTE = "" if ON_GPU else "  (RTX 3060 reference figures, not this machine)"
MACHINE = torch.cuda.get_device_name(0) if ON_GPU else f"{platform.system()} {platform.machine()} ({DEVICE})"
SMALL = not ON_GPU  # CPU / mps: smaller sizes so every cell finishes quickly

# %% [markdown]
# ## 1 · Predict first
#
# Write your answers down before you run anything below.
#
# 1. **Vector add.** `z = x + y` on float32 tensors: how many FLOP per element, and how many bytes
#    move per element? What is its arithmetic intensity (FLOP per byte)?
# 2. **The ridge.** Your GPU's spec sheet says peak float32 compute `P` (FLOP/s) and memory bandwidth
#    `B` (bytes/s). At which intensity `P / B` does an operation stop being limited by memory? Will
#    vector add be above or below it?
# 3. **Achieved bandwidth.** Copying a 1 GiB tensor: what fraction of the spec-sheet bandwidth do you
#    expect to reach: 50 %, 70 %, 90 %, 100 %?
# 4. **Matrix size.** A `n x n` float32 matrix multiply does `2 n^3` FLOP on `3 n^2 x 4` bytes
#    (read A and B, write C, each once). At which `n` does it cross the ridge?
# 5. **Fusion.** `y = gelu(x * 2 + 1)` run as three separate operations moves 24 bytes per element;
#    fused into one kernel it moves 8. How much faster do you expect the fused version to be?
# 6. **Launch.** How long, in microseconds, does the GPU need to start one tiny operation? 1? 10? 100?

# %% [markdown]
# ## 2 · Build by hand: intensity and the roofline
#
# **Arithmetic intensity** = FLOP performed / bytes moved to and from GPU memory. The **roofline**
# says no operation can run faster than
#
# ```text
# attainable FLOP/s = min( peak FLOP/s ,  intensity x bandwidth )
# ```
#
# First the spec sheet of *this* machine, read from the driver (nothing typed in by hand).

# %%
# FP32 lanes per SM for the architectures we know (a published fact per architecture; not in torch).
FP32_PER_SM = {(7, 0): 64, (7, 5): 64, (8, 0): 64, (8, 6): 128, (8, 9): 128, (9, 0): 128}

if ON_GPU:
    p = torch.cuda.get_device_properties(0)
    lanes = FP32_PER_SM.get((p.major, p.minor))
    clock_ghz = p.clock_rate / 1e6  # kHz -> GHz (boost clock the driver reports)
    bw_spec = p.memory_bus_width / 8 * (2 * p.memory_clock_rate / 1e6)  # bytes per transfer x Gtransfers/s -> GB/s
    peak_fp32 = p.multi_processor_count * lanes * 2 * clock_ghz if lanes else float("nan")  # GFLOP/s
    spec = {
        "machine": p.name,
        "compute_capability": f"{p.major}.{p.minor}",
        "sms": p.multi_processor_count,
        "fp32_lanes_per_sm": lanes,
        "boost_clock_ghz": round(clock_ghz, 3),
        "memory_bus_bits": p.memory_bus_width,
        "memory_clock_mhz": p.memory_clock_rate / 1e3,
        "bandwidth_spec_gbs": round(bw_spec, 1),
        "peak_fp32_gflops": round(peak_fp32, 1),
        "l2_bytes": p.L2_cache_size,
        "shared_mem_per_sm_bytes": p.shared_memory_per_multiprocessor,
        "shared_mem_per_block_optin_bytes": p.shared_memory_per_block_optin,
        "registers_per_sm": p.regs_per_multiprocessor,
        "warp_size": p.warp_size,
        "max_threads_per_sm": p.max_threads_per_multi_processor,
        "vram_bytes": p.total_memory,
    }
else:
    # No GPU: use the RTX 3060 figures of Ch 0.1 so the tables below still make sense.
    spec = {"machine": "RTX 3060 (reference figures, not this machine)", "bandwidth_spec_gbs": 360.0,
            "peak_fp32_gflops": 12742.0}
    bw_spec, peak_fp32 = 360.0, 12742.0

for k, v in spec.items():
    print(f"{k:34s} {v}")
ridge_spec = peak_fp32 / bw_spec
print(f"\nridge point (spec): {peak_fp32:,.0f} GFLOP/s / {bw_spec:.0f} GB/s = {ridge_spec:.1f} FLOP/byte")
save_csv("specs.csv", [{"key": k, "value": v} for k, v in spec.items()])

# %% [markdown]
# Now the worked intensities. Per element for the elementwise operations, per `n` for matrix
# multiply (assuming each matrix crosses the memory bus exactly once: the best case).

# %%
def attainable(intensity, peak_gflops, bw_gbs):
    return min(peak_gflops, intensity * bw_gbs)


# (name, FLOP per element, bytes per element). FLOP counts of gelu and softmax are a convention:
# every add, multiply, exp, erf, max... counts as 1; the real cost is a few times more, which does not
# change the conclusion (see the cell below).
ELEMENTWISE = [
    ("copy        z = x", 0, 8),
    ("vector add  z = x + y", 1, 12),
    ("scale       z = x * 2", 1, 8),
    ("chain unfused: mul, add, gelu as 3 kernels (10 FLOP)", 10, 24),
    ("chain fused:   one kernel (10 FLOP)", 10, 8),
    ("softmax, 5 separate ops (5 FLOP)", 5, 32),
    ("softmax, one kernel (5 FLOP)", 5, 8),
]
print(f"{'operation':58s} {'FLOP/el':>8s} {'bytes/el':>9s} {'FLOP/byte':>10s} {'roof @spec GFLOP/s':>19s}")
for name, fl, by in ELEMENTWISE:
    inten = fl / by
    print(f"{name:58s} {fl:8d} {by:9d} {inten:10.3f} {attainable(inten, peak_fp32, bw_spec):19.1f}")

# even if exp / erf / tanh cost 20 FLOP each, an elementwise op stays far below the ridge:
print(f"\nupper bound: 30 FLOP on 8 bytes = {30/8:.2f} FLOP/byte, ridge = {ridge_spec:.1f}")

print(f"\n{'n':>6s} {'FLOP 2n^3':>14s} {'bytes fp32':>14s} {'FLOP/byte fp32':>15s} {'FLOP/byte fp16':>15s}  side of the ridge (fp32)")
for n in (32, 64, 128, 256, 512, 1024, 4096):
    fl = 2 * n**3
    b32 = 3 * n * n * 4
    b16 = 3 * n * n * 2
    side = "memory-bound" if fl / b32 < ridge_spec else "compute-bound"
    print(f"{n:6d} {fl:14,d} {b32:14,d} {fl / b32:15.1f} {fl / b16:15.1f}  {side}")
print(f"\nfp32 matmul crosses the ridge at n = 6 x {ridge_spec:.1f} = {6 * ridge_spec:.0f}")

# %% [markdown]
# ## 3 · Measure: a timer you can trust
#
# GPU launches are asynchronous: Python returns long before the GPU is done (Lab 0.1, playground 8a).
# Two tools fix this: `torch.cuda.synchronize()` and **CUDA events**, timestamps recorded *on the GPU's
# own timeline*. The helper below records an event, runs the operation `reps` times back to back,
# records a second event, waits, and divides. Tiny operations need many repetitions so the total is
# well above the timer's resolution.

# %%
def _loop_ms(fn, reps, device=DEVICE):
    if device == "cuda":
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(reps):
            fn()
        end.record()
        end.synchronize()
        return start.elapsed_time(end)
    sync(device)
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    sync(device)
    return (time.perf_counter() - t0) * 1e3


def bench(fn, min_ms=30.0, repeats=7, warmup=3, device=DEVICE):
    """Median milliseconds per call: warm up, size the loop to last >= min_ms, repeat, take the median."""
    for _ in range(warmup):
        fn()
    sync(device)
    one = max(_loop_ms(fn, 1, device), 1e-4)
    reps = int(min(max(1, math.ceil(min_ms / one)), 20000))
    times = [_loop_ms(fn, reps, device) / reps for _ in range(repeats)]
    return statistics.median(times)


x = torch.randn(1 << 24, device=DEVICE)
print(f"sanity: x + x on 2^24 floats takes {bench(lambda: x + x):.3f} ms on {DEVICE}")

# %% [markdown]
# ### 3a · Achieved memory bandwidth
#
# Copy and add tensors from 4 K to 256 M elements. Bytes moved: copy `2 x 4N` (read x, write z), add
# `3 x 4N` (read x and y, write z). For small tensors the time is the launch floor (a few microseconds,
# the same for every small size), so the GB/s column just grows with the size; read where it stops.

# %%
bw_rows = []
max_exp = 26 if SMALL else 28
for e in range(12, max_exp + 1):
    n = 1 << e
    xs = torch.randn(n, device=DEVICE)
    ys = torch.randn(n, device=DEVICE)
    zs = torch.empty_like(xs)
    for op, fn, streams in (
        ("copy", lambda: zs.copy_(xs), 2),
        ("add", lambda: torch.add(xs, ys, out=zs), 3),
    ):
        ms = bench(fn)
        bytes_moved = streams * 4 * n
        bw_rows.append({"machine": MACHINE, "op": op, "n_elements": n, "bytes_moved": bytes_moved,
                        "ms": round(ms, 5), "gbs": round(bytes_moved / ms / 1e6, 1)})
    del xs, ys, zs
    if ON_GPU:
        torch.cuda.empty_cache()

print(f"{'op':5s} {'elements':>12s} {'MiB moved':>10s} {'ms':>9s} {'GB/s':>8s}  % of spec {bw_spec:.0f}{REF_NOTE}")
for r in bw_rows:
    print(f"{r['op']:5s} {r['n_elements']:12,d} {r['bytes_moved'] / 2**20:10.1f} {r['ms']:9.4f} {r['gbs']:8.1f}  {100 * r['gbs'] / bw_spec:6.1f} %")
save_csv("bandwidth.csv", bw_rows)

big = [r for r in bw_rows if r["n_elements"] >= (1 << 24)]
BW_MEAS = max(r["gbs"] for r in big)  # best sustained bandwidth on tensors far larger than L2
print(f"\nmeasured bandwidth ceiling (best of copy / add, >= 2^24 elements): {BW_MEAS:.1f} GB/s "
      f"= {100 * BW_MEAS / bw_spec:.1f} % of spec{REF_NOTE}")

# %% [markdown]
# ### 3b · Achieved matrix-multiply speed
#
# `2 n^3` FLOP divided by the measured time, float32 and float16, `n` from 64 to 8192. On the GPU the
# float16 multiply runs on the **tensor cores**. The `intensity` column assumes each matrix crosses the
# memory bus once (the best case), so it is an upper bound on the real intensity.

# %%
print("float32 matmul precision setting:", torch.get_float32_matmul_precision(),
      "| allow_tf32:", getattr(torch.backends.cuda.matmul, "allow_tf32", None))

mm_rows = []
sizes_mm = [64, 128, 256, 512, 1024, 2048] if SMALL else [64, 128, 256, 512, 1024, 2048, 4096, 8192]
dtypes = [("float32", torch.float32)] + ([] if DEVICE == "cpu" else [("float16", torch.float16)])
for dname, dt in dtypes:
    b = torch.tensor([], dtype=dt).element_size()
    for n in sizes_mm:
        a = torch.randn(n, n, device=DEVICE, dtype=dt)
        w = torch.randn(n, n, device=DEVICE, dtype=dt)
        ms = bench(lambda: a @ w, min_ms=40)
        flop = 2 * n**3
        mm_rows.append({"machine": MACHINE, "op": "matmul", "dtype": dname, "n": n, "batch": n,
                        "ms": round(ms, 5), "gflops": round(flop / ms / 1e6, 1),
                        "flop_per_byte": round(flop / (3 * n * n * b), 2),
                        "bytes_ideal": 3 * n * n * b})
        del a, w
    if ON_GPU:
        torch.cuda.empty_cache()

print(f"{'dtype':8s} {'n':>6s} {'ms':>9s} {'GFLOP/s':>10s} {'FLOP/byte':>10s}")
for r in mm_rows:
    print(f"{r['dtype']:8s} {r['n']:6d} {r['ms']:9.4f} {r['gflops']:10.1f} {r['flop_per_byte']:10.1f}")
save_csv("matmul.csv", mm_rows)

PEAK_MEAS = {d: max(r["gflops"] for r in mm_rows if r["dtype"] == d) for d, _ in dtypes}
for d, v in PEAK_MEAS.items():
    extra = f" = {100 * v / peak_fp32:.1f} % of the fp32 spec peak{REF_NOTE}" if d == "float32" else ""
    print(f"best measured {d}: {v:,.1f} GFLOP/s{extra}")
if ON_GPU:
    q = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,clocks.max.sm,power.draw,temperature.gpu",
                        "--format=csv,noheader"], capture_output=True, text=True)
    print("nvidia-smi right after the matmul sweep (sm clock, max sm clock, power, temp):", q.stdout.strip())

# %% [markdown]
# Which kernel did cuBLAS pick? The library chooses a different implementation for different shapes,
# which is one reason achieved FLOP/s is not a smooth curve in `n`. The profiler lists the kernels:

# %%
if ON_GPU:
    from torch.profiler import ProfilerActivity, profile

    for n in (2048, 4096, 8192):
        a = torch.randn(n, n, device="cuda")
        w = torch.randn(n, n, device="cuda")
        a @ w
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            a @ w
            torch.cuda.synchronize()
        names = [e.key for e in prof.key_averages() if "gemm" in e.key.lower()]
        print(f"float32 n={n}: {names[0][:78] if names else 'no gemm kernel found'}")
        del a, w
    torch.cuda.empty_cache()
else:
    print("no GPU: skipped")

# %% [markdown]
# ### 3c · One weight read, many tokens: matrix times vector
#
# A language model producing one token per user per step multiplies its weight matrix by a *vector*
# (batch 1). That is `2 n^2` FLOP on `n^2` weights: at float16, 1 FLOP per byte. Give the same weights
# `b` tokens at once (a matrix `n x b`) and the same read serves `b` times the FLOP. This is the
# reason inference servers batch (Vol 6): watch the time per step as `b` grows.

# %%
skinny_rows = []
n_sk = 4096 if SMALL else 8192
for dname, dt in dtypes:
    bsz = torch.tensor([], dtype=dt).element_size()
    A = torch.randn(n_sk, n_sk, device=DEVICE, dtype=dt)
    for bt in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512):
        X = torch.randn(n_sk, bt, device=DEVICE, dtype=dt)
        ms = bench(lambda: A @ X, min_ms=30)
        flop = 2 * n_sk * n_sk * bt
        bytes_ideal = bsz * (n_sk * n_sk + 2 * n_sk * bt)
        skinny_rows.append({"machine": MACHINE, "op": "weights_times_batch", "dtype": dname, "n": n_sk, "batch": bt,
                            "ms": round(ms, 5), "gflops": round(flop / ms / 1e6, 1),
                            "flop_per_byte": round(flop / bytes_ideal, 2), "bytes_ideal": bytes_ideal,
                            "gbs_ideal": round(bytes_ideal / ms / 1e6, 1)})
        del X
    del A
    if ON_GPU:
        torch.cuda.empty_cache()

print(f"n = {n_sk}: weights {n_sk}x{n_sk}, times a [{n_sk}, b] activation matrix")
print(f"{'dtype':8s} {'b':>4s} {'ms':>9s} {'GFLOP/s':>10s} {'FLOP/byte':>10s} {'GB/s':>8s}")
for r in skinny_rows:
    print(f"{r['dtype']:8s} {r['batch']:4d} {r['ms']:9.4f} {r['gflops']:10.1f} {r['flop_per_byte']:10.2f} {r['gbs_ideal']:8.1f}")
save_csv("skinny.csv", skinny_rows)

# %% [markdown]
# ### 3d · Kernel launch latency
#
# Three numbers for one tiny operation (`t.add_(1)` on a one-element tensor): the time Python spends
# *issuing* it, the time per operation when you issue many in a row, and the full round trip
# (issue, run, wait for the answer) that a naive stopwatch sees.

# %%
t_tiny = torch.zeros(1, device=DEVICE)
fn_tiny = lambda: t_tiny.add_(1)
for _ in range(50):
    fn_tiny()
sync()

k = 2000
t0 = time.perf_counter()
for _ in range(k):
    fn_tiny()
issue_us = (time.perf_counter() - t0) / k * 1e6
sync()

stream_us = bench(fn_tiny, min_ms=20) * 1e3

rt = []
for _ in range(300):
    t0 = time.perf_counter()
    fn_tiny()
    sync()
    rt.append((time.perf_counter() - t0) * 1e6)
roundtrip_us = statistics.median(rt)

# the same 1000 tiny steps as ONE big operation (a [1000]-element add): no launch cost per step
big_t = torch.zeros(1000, device=DEVICE)
one_big_us = bench(lambda: big_t.add_(1), min_ms=20) * 1e3

launch_rows = [
    {"machine": MACHINE, "what": "python_issue_per_op", "us": round(issue_us, 2)},
    {"machine": MACHINE, "what": "back_to_back_per_op", "us": round(stream_us, 2)},
    {"machine": MACHINE, "what": "roundtrip_with_sync", "us": round(roundtrip_us, 2)},
    {"machine": MACHINE, "what": "one_op_on_1000_elements", "us": round(one_big_us, 2)},
]
for r in launch_rows:
    print(f"{r['what']:26s} {r['us']:9.2f} us")
print(f"1000 tiny ops back to back would take about {1000 * stream_us / 1e3:.2f} ms; one 1000-element op takes {one_big_us / 1e3:.4f} ms")
save_csv("launch.csv", launch_rows)

# %% [markdown]
# ### 3e · Operator fusion: the same maths in one pass
#
# `y = gelu(x * 2 + 1)` written as three PyTorch operations launches three kernels; each reads its
# whole input from memory and writes its whole output back. `torch.compile` fuses them into one kernel
# that reads `x` once and writes `y` once. The softmax rows are the same experiment on a reduction.
# The first call of a compiled function compiles it; the loop below makes that call first and never
# times it (playground 7c measures it on purpose).

# %%
def chain(x):
    return F.gelu(x * 2 + 1)


def softmax5(x):  # softmax written as five separate operations
    m = x.max(dim=-1, keepdim=True).values
    e = (x - m).exp()
    return e / e.sum(dim=-1, keepdim=True)


compile_ok, compile_note = False, ""
if ON_GPU:
    try:
        import torch._dynamo
        compile_ok = True
    except Exception as ex:  # pragma: no cover
        compile_note = f"{type(ex).__name__}: {ex}"
else:
    compile_note = "skipped: no NVIDIA GPU (torch.compile is exercised on the GPU)"
print("torch.compile available for this lab:", compile_ok, compile_note)

fusion_rows = []
chain_sizes = [1 << 18, 1 << 22] if SMALL else [1 << 16, 1 << 18, 1 << 20, 1 << 22, 1 << 24, 1 << 26]

for n in chain_sizes:
    xc = torch.randn(n, device=DEVICE)
    variants = [("unfused", chain, 24)]
    if compile_ok:
        cc = torch.compile(chain, dynamic=False)
        yc = cc(xc)  # first call compiles; it is excluded from the timings below
        sync()
        assert torch.allclose(yc, chain(xc), atol=1e-5), "compiled chain differs"
        variants.append(("fused (torch.compile)", cc, 8))
    for name, fn, byt in variants:
        ms = bench(lambda: fn(xc))
        fusion_rows.append({"machine": MACHINE, "op": "chain_mul_add_gelu", "variant": name, "n_elements": n,
                            "ideal_bytes_per_element": byt, "ms": round(ms, 5),
                            "gbs": round(byt * n / ms / 1e6, 1),
                            "gflops": round(10 * n / ms / 1e6, 1), "flop_per_byte": round(10 / byt, 3)})

rows_sm = 4096 if SMALL else 4096
cols_sm = 1024 if SMALL else 4096
xs = torch.randn(rows_sm, cols_sm, device=DEVICE)
nsm = xs.numel()
sm_variants = [("5 separate ops", softmax5, 32), ("torch.softmax (one kernel)", lambda t: torch.softmax(t, dim=-1), 8)]
if compile_ok:
    cs = torch.compile(softmax5, dynamic=False)
    ys = cs(xs)  # first call compiles; excluded from the timings below
    sync()
    assert torch.allclose(ys, torch.softmax(xs, dim=-1), atol=1e-6), "compiled softmax differs"
    sm_variants.append(("5 ops, torch.compile", cs, 8))
for name, fn, byt in sm_variants:
    ms = bench(lambda: fn(xs))
    fusion_rows.append({"machine": MACHINE, "op": f"softmax_{rows_sm}x{cols_sm}", "variant": name, "n_elements": nsm,
                        "ideal_bytes_per_element": byt, "ms": round(ms, 5),
                        "gbs": round(byt * nsm / ms / 1e6, 1),
                        "gflops": round(5 * nsm / ms / 1e6, 1), "flop_per_byte": round(5 / byt, 3)})

print(f"{'op':22s} {'variant':28s} {'elements':>11s} {'ms':>9s} {'ideal GB/s':>11s}")
for r in fusion_rows:
    print(f"{r['op']:22s} {r['variant']:28s} {r['n_elements']:11,d} {r['ms']:9.4f} {r['gbs']:11.1f}")
save_csv("fusion.csv", fusion_rows)

print()
for op in sorted({r["op"] for r in fusion_rows}):
    for n in sorted({r["n_elements"] for r in fusion_rows if r["op"] == op}):
        sel = {r["variant"]: r["ms"] for r in fusion_rows if r["op"] == op and r["n_elements"] == n}
        base = sel.get("unfused") or sel.get("5 separate ops")
        for name, ms in sel.items():
            if name not in ("unfused", "5 separate ops"):
                print(f"{op:22s} n={n:>11,d}  {name:28s} {base / ms:5.2f}x faster than {'unfused' if 'unfused' in sel else '5 ops'}")

# %% [markdown]
# ## 4 · Every measurement on one roofline
#
# The x axis is intensity (FLOP per byte, log scale), the y axis achieved GFLOP/s (log scale). The
# slanted roof is `intensity x bandwidth`: the spec sheet's, and the best you measured in 3a. The
# flat roofs are the float32 spec peak and the best float16 matmul you measured (a measured ceiling,
# not a spec). Every point must lie on or below its roof.

# %%
points = []
for r in mm_rows:
    points.append({"group": "matmul", "label": f"matmul {r['dtype']} n={r['n']}", "dtype": r["dtype"],
                   "flop_per_byte": r["flop_per_byte"], "gflops": r["gflops"]})
for r in skinny_rows:
    points.append({"group": "weights_times_batch", "label": f"{r['dtype']} {r['n']}x{r['n']} @ b={r['batch']}",
                   "dtype": r["dtype"], "flop_per_byte": r["flop_per_byte"], "gflops": r["gflops"]})
top_n = max(r["n_elements"] for r in bw_rows)
for r in bw_rows:
    if r["op"] == "add" and r["n_elements"] == top_n:
        # NOTE: round(1/12, 3) = 0.083 makes the roof 27.9 and this point 28.0 (100.3 %); with the exact 1/12 it is 99.9 %.
        # The roof's bandwidth is this very add, so the point is on its roof by construction.
        points.append({"group": "elementwise", "label": f"vector add 2^{int(math.log2(top_n))}", "dtype": "float32",
                       "flop_per_byte": round(1 / 12, 3), "gflops": round(r["n_elements"] / r["ms"] / 1e6, 1)})
n_top_chain = max(r["n_elements"] for r in fusion_rows if r["op"] == "chain_mul_add_gelu")
for r in fusion_rows:
    if r["op"] == "chain_mul_add_gelu" and r["n_elements"] == n_top_chain or r["op"].startswith("softmax"):
        points.append({"group": "fusion", "label": f"{r['op']} {r['variant']}", "dtype": "float32",
                       "flop_per_byte": r["flop_per_byte"], "gflops": r["gflops"]})

for pt in points:
    peak = PEAK_MEAS.get(pt["dtype"], peak_fp32) if pt["dtype"] == "float16" else peak_fp32
    roof = attainable(pt["flop_per_byte"], peak, BW_MEAS)
    pt["roof_gflops"] = round(roof, 1)
    pt["pct_of_roof"] = round(100 * pt["gflops"] / roof, 1)
    ridge = peak / BW_MEAS
    pt["side"] = "memory-bound" if pt["flop_per_byte"] < ridge else "compute-bound"
save_csv("roofline-points.csv", points)

print(f"{'point':44s} {'FLOP/B':>8s} {'GFLOP/s':>10s} {'roof':>10s} {'% roof':>7s}  side")
for pt in points:
    print(f"{pt['label']:44s} {pt['flop_per_byte']:8.2f} {pt['gflops']:10.1f} {pt['roof_gflops']:10.1f} {pt['pct_of_roof']:7.1f}  {pt['side']}")

ridge_meas = PEAK_MEAS["float32"] / BW_MEAS
print(f"\nspec ridge (fp32): {ridge_spec:.1f} FLOP/byte | measured ridge (best fp32 matmul / measured bandwidth): {ridge_meas:.1f}")
if "float16" in PEAK_MEAS:
    print(f"measured fp16 ridge (best fp16 matmul / measured bandwidth): {PEAK_MEAS['float16'] / BW_MEAS:.1f}")

# %%
try:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    xs_ = [10 ** (i / 20) for i in range(-60, 61)]
    ax.plot(xs_, [attainable(i, peak_fp32, bw_spec) for i in xs_], "--", color="0.55", label=f"spec: {peak_fp32 / 1e3:.1f} TFLOP/s fp32, {bw_spec:.0f} GB/s")
    ax.plot(xs_, [attainable(i, PEAK_MEAS.get("float16", peak_fp32), BW_MEAS) for i in xs_], "-", color="k",
            label=f"measured: {BW_MEAS:.0f} GB/s, best fp16 {PEAK_MEAS.get('float16', float('nan')) / 1e3:.1f} TFLOP/s")
    marks = {"matmul": "o", "weights_times_batch": "^", "elementwise": "s", "fusion": "D"}
    for g, m in marks.items():
        sel = [pt for pt in points if pt["group"] == g]
        ax.scatter([pt["flop_per_byte"] for pt in sel], [pt["gflops"] for pt in sel], marker=m, s=28, label=g, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("arithmetic intensity (FLOP per byte)")
    ax.set_ylabel("achieved GFLOP/s")
    ax.set_title(f"Roofline of {MACHINE}")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.25)
    plt.show()
except ImportError:
    print("matplotlib not installed: read the table above instead")

# %% [markdown]
# ### Optional · what the profiler says (Nsight Compute)
#
# Asking the hardware itself which roof a kernel hit: bytes that really crossed the DRAM bus (not the
# ideal count of section 2) and how close the memory system and the SMs came to their peak. Needs `ncu` on the machine and permission to
# read GPU counters (Kaggle and Colab usually do not allow it: the cell then prints why and moves on).

# %%
NCU_TARGET = '''
import sys, torch
kind = sys.argv[1]
d = "cuda"
if kind == "add":
    x = torch.randn(1 << 27, device=d); y = torch.randn(1 << 27, device=d); z = torch.empty_like(x)
    f = lambda: torch.add(x, y, out=z)
elif kind in ("mm32", "mm16"):
    dt = torch.float32 if kind == "mm32" else torch.float16
    a = torch.randn(4096, 4096, device=d, dtype=dt); b = torch.randn(4096, 4096, device=d, dtype=dt)
    f = lambda: a @ b
elif kind == "mv16":
    a = torch.randn(8192, 8192, device=d, dtype=torch.float16); v = torch.randn(8192, device=d, dtype=torch.float16)
    f = lambda: a @ v
for _ in range(3):
    f()
torch.cuda.synchronize()
torch.cuda.profiler.start(); f(); torch.cuda.synchronize(); torch.cuda.profiler.stop()
'''
NCU_METRICS = ("gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,"
               "dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed")
ncu_rows = []
if ON_GPU and shutil.which("ncu"):
    with tempfile.TemporaryDirectory() as td:
        script = pathlib.Path(td) / "ncu_target.py"
        script.write_text(NCU_TARGET)
        for kind in ("add", "mm32", "mm16", "mv16"):
            try:
                res = subprocess.run(["ncu", "--csv", "--profile-from-start", "off", "--metrics", NCU_METRICS,
                                      sys.executable, str(script), kind],
                                     capture_output=True, text=True, timeout=300)
            except Exception as ex:
                print(f"ncu {kind}: {type(ex).__name__}: {ex}")
                continue
            lines = [l for l in res.stdout.splitlines() if l.startswith('"')]
            if not lines:
                print(f"ncu {kind}: no metrics. stderr/stdout tail:", (res.stdout + res.stderr)[-300:].strip())
                continue
            rd = list(csv.DictReader(lines))
            kname = rd[0]["Kernel Name"][:60]
            vals = {r["Metric Name"]: float(r["Metric Value"].replace(",", "")) for r in rd}
            unit = {r["Metric Name"]: r["Metric Unit"] for r in rd}
            to_bytes = {"byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9}
            to_ms = {"ns": 1e-6, "usecond": 1e-3, "us": 1e-3, "msecond": 1.0, "ms": 1.0, "second": 1e3, "s": 1e3}
            ms = vals["gpu__time_duration.sum"] * to_ms.get(unit["gpu__time_duration.sum"], float("nan"))
            dram = (vals["dram__bytes_read.sum"] * to_bytes.get(unit["dram__bytes_read.sum"], float("nan"))
                    + vals["dram__bytes_write.sum"] * to_bytes.get(unit["dram__bytes_write.sum"], float("nan")))
            flop = {"add": 1 << 27, "mm32": 2 * 4096**3, "mm16": 2 * 4096**3, "mv16": 2 * 8192**2}[kind]
            ncu_rows.append({"machine": MACHINE, "case": kind, "kernel": kname, "ms": round(ms, 4),
                             "dram_gb_moved": round(dram / 1e9, 3),
                             "flop_per_dram_byte": round(flop / dram, 2),
                             "dram_gbs": round(dram / (ms * 1e-3) / 1e9, 1),
                             "dram_pct_of_peak": round(vals["dram__throughput.avg.pct_of_peak_sustained_elapsed"], 1),
                             "sm_pct_of_peak": round(vals["sm__throughput.avg.pct_of_peak_sustained_elapsed"], 1)})
    if ncu_rows:
        print(f"{'case':5s} {'ms':>8s} {'DRAM GB':>8s} {'FLOP/DRAM byte':>15s} {'DRAM GB/s':>10s} {'DRAM %peak':>11s} {'SM %peak':>9s}  kernel")
        for r in ncu_rows:
            print(f"{r['case']:5s} {r['ms']:8.3f} {r['dram_gb_moved']:8.3f} {r['flop_per_dram_byte']:15.2f} {r['dram_gbs']:10.1f} {r['dram_pct_of_peak']:11.1f} {r['sm_pct_of_peak']:9.1f}  {r['kernel']}")
        print("(ncu locks the GPU clocks to their base value by default, so its durations are longer than the event timings above: compare bytes and percentages, not GFLOP/s)")
        save_csv("ncu.csv", ncu_rows)
else:
    print("ncu not available here (needs an NVIDIA GPU and Nsight Compute): skipped")

# %% [markdown]
# ## 5 · Checkpoint
#
# Compare your outputs with the book's reference run on an RTX 3060 (your numbers will differ: that
# is the point of measuring; a T4 has different peaks and a different ridge). The reference lines are
# in the Lab 4.1 page; the relations that should hold on a recent NVIDIA GPU:
#
# - the best copy / add bandwidth is a large fraction of, and never above, the spec-sheet bandwidth
#   (small tensors can read above it: their time is the launch floor, so GB/s only reflects the size);
# - float32 matmul at large `n` reaches a good share of the fp32 spec peak; float16 is several times
#   faster still;
# - the fused chain is faster than the unfused one by about the ratio of bytes moved (24 / 8);
# - a launch costs microseconds, not nanoseconds;
# - no point on the roofline is above its roof.

# %%
print("CHECKPOINT")
cp = [r for r in bw_rows if r["op"] == "copy" and r["n_elements"] == max(rr["n_elements"] for rr in bw_rows)][0]
ad = [r for r in bw_rows if r["op"] == "add" and r["n_elements"] == cp["n_elements"]][0]
print(f"copy 2^{int(math.log2(cp['n_elements']))} elements: {cp['gbs']:.1f} GB/s ({100 * cp['gbs'] / bw_spec:.1f} % of spec {bw_spec:.0f})")
print(f"add  2^{int(math.log2(ad['n_elements']))} elements: {ad['gbs']:.1f} GB/s ({100 * ad['gbs'] / bw_spec:.1f} % of spec)")
n_chk = max(r["n"] for r in mm_rows if r["dtype"] == "float32")
for dname, _ in dtypes:
    r = [r for r in mm_rows if r["dtype"] == dname and r["n"] == min(n_chk, 4096)][0]
    print(f"matmul {dname} n={r['n']}: {r['gflops']:,.1f} GFLOP/s")
for r in launch_rows:
    print(f"launch {r['what']}: {r['us']:.2f} us")
bad = [pt["label"] for pt in points if pt["pct_of_roof"] > 105]
print("points above their roof (> 105 %):", bad if bad else "none")

# %% [markdown]
# ## 6 · Explore
#
# Change one knob at a time and write one sentence on what changed and why.
#
# | Knob | Try | Question |
# | --- | --- | --- |
# | tensor size | in 3a, plot GB/s against `n_elements` (log x) | Where does the curve bend, and what limits the points before the bend (compare the times)? |
# | dtype | in 3a, repeat the add with `torch.float16` tensors | Do GB/s change? Do elements per second? |
# | matmul size | in 3b, add `n = 192`, `n = 1536`, `n = 3000` | Why can an "odd" size run slower than the next power of two? |
# | tensor cores | in 3b, set `torch.backends.cuda.matmul.allow_tf32 = True` and rerun the float32 sweep | What changed, and what did you give up? |
# | batch size | in 3c, use `n = 2048` and `n = 16384` | At which `b` does the time per step start to grow? Does the knee move with `n`? |
# | chain length | in 3e, add four more elementwise operations to `chain` | How does the fused time change, and the unfused time? |
# | fusion size | in 3e, try `n = 2^10` | Does fusion still help? What dominates now? |

# %%
# your experiments here

# %% [markdown]
# ## 7 · Failure playground
#
# Three ways measurements go wrong. For each: run it, read the symptom, find the cause, fix it.
# Hints are in Review 4.1; answers are not.

# %% [markdown]
# ### 7a · Timing without synchronising, now with events
#
# Lab 0.1 caught a classmate timing a GPU with a plain stopwatch. This time two people time a
# matrix multiply; both think they did it right. (Needs a GPU; on CPU read along.)

# %%
if ON_GPU:
    n = 4096
    a = torch.randn(n, n, device="cuda")
    w = torch.randn(n, n, device="cuda")
    a @ w
    torch.cuda.synchronize()

    # person 1: a stopwatch around ten launches
    t0 = time.perf_counter()
    for _ in range(10):
        c = a @ w
    elapsed = time.perf_counter() - t0
    print(f"person 1: {10 * 2 * n**3 / elapsed / 1e12:.1f} TFLOP/s  (spec peak {peak_fp32 / 1e3:.1f} TFLOP/s)")
    torch.cuda.synchronize()

    # person 2: CUDA events, as the lab told them
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(10):
        c = a @ w
    e.record()
    try:
        print(f"person 2: {s.elapsed_time(e):.2f} ms")
    except Exception as ex:
        print("person 2:", type(ex).__name__, "-", str(ex)[:140])
    torch.cuda.synchronize()
else:
    print("no GPU: skipped (read the cell and answer the questions)")

# %% [markdown]
# Symptom: person 1 reports a speed the chip cannot reach, person 2's code stops with an error. What
# did each timer actually measure, and why is the error message the *better* outcome? Fix both. Then
# explain why `end.synchronize()` inside `bench()` is placed where it is.

# %% [markdown]
# ### 7b · "My kernel is slow, so I removed the maths"
#
# A teammate's elementwise step is slow on a large tensor. They replace `torch.tanh(x)` with a
# cheaper formula, expecting a speed-up. Here is the timing of five single-kernel operations on the
# same 2^26 floats (a GPU is needed; on CPU the sizes are smaller).

# %%
n_b = (1 << 22) if SMALL else (1 << 26)
xb = torch.randn(n_b, device=DEVICE)
zb = torch.empty_like(xb)
ops_b = [
    ("x + 1", lambda: torch.add(xb, 1, out=zb)),
    ("x * x", lambda: torch.mul(xb, xb, out=zb)),
    ("exp(x)", lambda: torch.exp(xb, out=zb)),
    ("tanh(x)", lambda: torch.tanh(xb, out=zb)),
    ("erf(x)", lambda: torch.erf(xb, out=zb)),
]
print(f"{'operation':10s} {'ms':>9s} {'GB/s':>8s}")
for name, fn in ops_b:
    ms = bench(fn)
    print(f"{name:10s} {ms:9.4f} {8 * n_b / ms / 1e6:8.1f}")

# %% [markdown]
# Symptom: `exp`, `tanh` and `erf` do many times the arithmetic of `x + 1`, yet the times are almost
# the same, so removing maths from the kernel cannot help. Compute the intensity of each, compare it
# with the ridge point, and say which change *would* make this step faster. (Compare the same
# experiment on a CPU if you have time: is it still true there?)

# %% [markdown]
# ### 7c · Timing the first call
#
# A teammate times `torch.compile(chain)` once and reports that compiling "makes it slower".
# Another reports a CUDA matmul takes over a hundred milliseconds. Both timed a first call. Each
# runs in a fresh Python process so nothing is warm (for the compile case the on-disk compiler
# caches are switched off, as they would be on your first ever run).

# %%
if ON_GPU:
    code_mm = (
        "import time, torch\n"
        "t0 = time.perf_counter(); a = torch.randn(512, 512, device='cuda'); (a @ a); torch.cuda.synchronize()\n"
        "first = time.perf_counter() - t0\n"
        "t0 = time.perf_counter(); (a @ a); torch.cuda.synchronize()\n"
        "second = time.perf_counter() - t0\n"
        "print(f'matmul 512, fresh process: first call {first * 1e3:.1f} ms, second call {second * 1e3:.3f} ms')\n"
    )
    res = subprocess.run([sys.executable, "-c", code_mm], capture_output=True, text=True)
    print(res.stdout.strip() or res.stderr[-300:])
    code_c = (
        "import time, torch, torch.nn.functional as F\n"
        "def chain(x): return F.gelu(x * 2 + 1)\n"
        "x = torch.randn(1 << 22, device='cuda'); chain(x); torch.cuda.synchronize()\n"
        "def per_call_ms(f, k=200):\n"
        "    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)\n"
        "    s.record()\n"
        "    for _ in range(k): f(x)\n"
        "    e.record(); e.synchronize(); return s.elapsed_time(e) / k\n"
        "eager = per_call_ms(chain)\n"
        "g = torch.compile(chain, dynamic=False)\n"
        "t0 = time.perf_counter(); g(x); torch.cuda.synchronize(); first = time.perf_counter() - t0\n"
        "t0 = time.perf_counter(); g(x); torch.cuda.synchronize(); second = time.perf_counter() - t0\n"
        "steady = per_call_ms(g)\n"
        "print(f'chain 2^22: eager {eager:.3f} ms/call | compiled: first call {first:.2f} s, second call {second * 1e3:.2f} ms, steady {steady:.3f} ms/call')\n"
        "print(f'break-even: {first * 1e3 / (eager - steady):.0f} calls')\n"
    )
    if compile_ok:
        env = dict(os.environ, TORCHINDUCTOR_FORCE_DISABLE_CACHES="1")
        res = subprocess.run([sys.executable, "-W", "ignore", "-c", code_c], capture_output=True, text=True, env=env)
        print(res.stdout.strip() or res.stderr[-400:])
else:
    print("no GPU: skipped (read the cell and answer the questions)")

# %% [markdown]
# Symptom: the first call takes hundreds or thousands of times longer than every later one. What is
# spent in the first call, and who pays it? Re-derive the break-even the cell prints (calls needed
# before compiling wins), and say what a benchmark must do before it starts the clock.

# %% [markdown]
# ## 8 · Versions tested

# %%
print("Python", platform.python_version(), "|", platform.platform())
print("PyTorch", torch.__version__, "| CUDA runtime", torch.version.cuda)
if ON_GPU:
    print("GPU:", torch.cuda.get_device_name(0), "| compute capability", torch.cuda.get_device_capability(0))
    try:
        drv = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip()
        print("NVIDIA driver", drv)
    except Exception:
        pass
    try:
        import triton
        print("Triton", triton.__version__)
    except Exception:
        print("Triton not installed")
    print("ncu:", shutil.which("ncu") or "not found")
