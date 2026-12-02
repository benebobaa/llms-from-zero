# %% [markdown]
# # Lab 4.2 · Your First CUDA Kernels
#
# **Goal:** write, compile and call your first CUDA C++ kernels from Python (vector add, strided and
# coalesced naive matrix multiply, and shared-memory tiled matrix multiply at tile sizes 16 and 32),
# check each against PyTorch, measure GFLOP/s against cuBLAS, inspect them with Nsight Compute, and
# break them three ways.
#
# **Runs on:** an NVIDIA GPU (the book's numbers come from an RTX 3060; a T4 was not tried for this lab).
# Compiles kernels with `torch.utils.cpp_extension.load_inline`, which needs `nvcc` (pre-installed on
# Colab, Kaggle and the book's GPU machine) and `ninja` (installed automatically on Colab/Kaggle, or
# `pip install ninja` locally). Without an NVIDIA GPU, every cell still runs and prints why the GPU
# cells were skipped.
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

ON_GPU = torch.cuda.is_available() and os.environ.get("LAB_DEVICE", "cuda") == "cuda"
NVCC = shutil.which("nvcc")
NINJA = shutil.which("ninja")

if ON_GPU and NINJA is None and (
    "COLAB_RELEASE_TAG" in os.environ or "KAGGLE_KERNEL_RUN_TYPE" in os.environ
):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ninja"])
    NINJA = shutil.which("ninja")

CAN_COMPILE = ON_GPU and (NVCC is not None) and (NINJA is not None)
MACHINE = torch.cuda.get_device_name(0) if ON_GPU else f"{platform.system()} {platform.machine()} (cpu)"

print("PyTorch", torch.__version__, "| CUDA available:", ON_GPU, "| device:", MACHINE)
print("nvcc:", NVCC or "not found", "| ninja:", NINJA or "not found")
if ON_GPU and not CAN_COMPILE:
    print("CUDA compilation disabled: install ninja (pip install ninja) and ensure nvcc is on PATH.")


def out_dir():
    forced = os.environ.get("LAB_OUT_DIR")
    if forced:
        d = pathlib.Path(forced)
        d.mkdir(parents=True, exist_ok=True)
        return d
    for candidate in (pathlib.Path("data"), pathlib.Path("../data")):
        if candidate.is_dir():
            d = candidate / "lab-4-2-cuda"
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


def bench(fn, min_ms=40.0, repeats=7, warmup=2):
    """Median milliseconds per call on CUDA using GPU events (same recipe as Lab 4.1)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    fn()
    end.record()
    end.synchronize()
    one = max(start.elapsed_time(end), 1e-4)
    reps = int(min(max(1, math.ceil(min_ms / one)), 10000))
    times = []
    for _ in range(repeats):
        start.record()
        for _ in range(reps):
            fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) / reps)
    return statistics.median(times)


if ON_GPU:
    p = torch.cuda.get_device_properties(0)
    print(
        f"SMs: {p.multi_processor_count} | warp: {p.warp_size} | "
        f"max threads/block: {p.max_threads_per_block} | "
        f"max threads/SM: {p.max_threads_per_multi_processor} | "
        f"shared/SM: {p.shared_memory_per_multiprocessor // 1024} KB | "
        f"L2: {p.L2_cache_size / 2**20:.2f} MiB"
    )

# %% [markdown]
# ## 1 · Predict first
#
# Write your estimates down before running the cells below.
#
# 1. **Grid size and extra threads.** You want to add two vectors of length `n = 1,000,003` with
#    `256` threads per block. How many blocks must you launch, and how many threads in the last block
#    have index `i >= n`?
# 2. **Your first kernel vs PyTorch.** A five-line CUDA vector-add kernel does 1 FLOP per 12 bytes
#    (Lab 4.1). What fraction of PyTorch's `a + b` bandwidth do you expect your kernel to reach:
#    20 %, 50 %, 80 %, or ~100 %?
# 3. **Coalescing.** In a 2D naive matrix multiply, swapping `row` and `col` between `threadIdx.x`
#    and `threadIdx.y` changes *zero* arithmetic instructions. Will it change the runtime? By a few
#    percent, or by a large factor?
# 4. **Arithmetic intensity of naive vs tiled matmul.** In naive `N x N` float32 matmul, each thread
#    reads `N` floats from `A` and `N` floats from `B` (`8N` bytes) to perform `2N` FLOPs. What is
#    its per-thread intensity (FLOP/byte)? If a `TILE x TILE` block loads each tile once into shared
#    memory (`8 * TILE^2` bytes) and performs `2 * TILE^3` FLOPs, what is the block's intensity for
#    `TILE = 16` and `TILE = 32`?
# 5. **Tile 16 vs tile 32.** `TILE = 32` cuts global-memory reads in half relative to `TILE = 16`,
#    but uses `32 x 32 = 1,024` threads per block. On an SM that holds at most `1,536` threads
#    (RTX 3060), how many `32 x 32` blocks fit on one SM vs `16 x 16` blocks (`256` threads)? Which
#    tile size do you predict will be faster?
# 6. **Tiled vs cuBLAS.** Will your tiled shared-memory kernel match `torch.matmul`? If not, by what
#    factor do you expect cuBLAS to stay ahead?

# %% [markdown]
# ## 2 · Host vs device memory, and your first kernel: vector add
#
# A GPU cannot read your laptop's RAM directly at VRAM speed: tensors must cross the PCIe bus first.
# Measure that transfer speed on 64 MiB of float32 numbers (`2^24` floats) so you can compare it with
# GPU VRAM bandwidth (Lab 4.1 measured 336.2 GB/s on this RTX 3060).

# %%
h2d_rows = []
if ON_GPU:
    n_copy = 1 << 24  # 16,777,216 floats = 64 MiB
    n_bytes = n_copy * 4
    x_page = torch.randn(n_copy)
    x_pin = torch.randn(n_copy).pin_memory()
    x_gpu = torch.randn(n_copy, device="cuda")

    def bench_transfer(fn, reps=15, warmup=3):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(reps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1e3)
        return statistics.median(times)

    for label, fn in (
        ("host_to_device_pageable", lambda: x_page.to("cuda")),
        ("host_to_device_pinned", lambda: x_pin.to("cuda")),
        ("device_to_device_copy", lambda: x_gpu.clone()),
    ):
        ms = bench_transfer(fn)
        gbs = (n_bytes * (2 if label == "device_to_device_copy" else 1)) / ms / 1e6
        h2d_rows.append(
            {
                "machine": MACHINE,
                "transfer": label,
                "mib": n_bytes // 2**20,
                "ms": round(ms, 4),
                "gbs": round(gbs, 2),
            }
        )
    print(f"{'transfer':26s} {'MiB':>5s} {'ms':>9s} {'GB/s':>9s}")
    for r in h2d_rows:
        print(f"{r['transfer']:26s} {r['mib']:5d} {r['ms']:9.3f} {r['gbs']:9.2f}")
    save_csv("transfers.csv", h2d_rows)
    del x_page, x_pin, x_gpu
    torch.cuda.empty_cache()
else:
    print("no CUDA GPU: skipped host/device transfer benchmark")

# %% [markdown]
# Now write and compile your first CUDA kernel: `vector_add_kernel`.
#
# Every thread computes one global index `i = blockIdx.x * blockDim.x + threadIdx.x`, checks
# `if (i < n)` so extra threads in the last block do nothing, and writes `c[i] = a[i] + b[i]`.
# `torch.utils.cpp_extension.load_inline` invokes `nvcc` and `g++` via `ninja` and returns a normal
# Python module whose functions accept PyTorch GPU tensors directly.

# %%
VADD_CUDA = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>

__global__ void vector_add_kernel(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}

torch::Tensor vector_add(torch::Tensor a, torch::Tensor b, int threads) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(a.dtype() == torch::kFloat32 && b.dtype() == torch::kFloat32, "float32 only");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "contiguous tensors only");
    TORCH_CHECK(a.numel() == b.numel(), "size mismatch");

    auto c = torch::empty_like(a);
    int n = static_cast<int>(a.numel());
    int blocks = (n + threads - 1) / threads;
    vector_add_kernel<<<blocks, threads>>>(
        a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), n
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return c;
}
"""

VADD_CPP = "torch::Tensor vector_add(torch::Tensor a, torch::Tensor b, int threads);"

vadd_mod = None
vadd_rows = []
if CAN_COMPILE:
    from torch.utils.cpp_extension import load_inline

    t0 = time.perf_counter()
    vadd_mod = load_inline(
        name="lab_4_2_vadd",
        cpp_sources=VADD_CPP,
        cuda_sources=VADD_CUDA,
        functions=["vector_add"],
        extra_cuda_cflags=["-O3"],
    )
    print(f"compiled lab_4_2_vadd in {time.perf_counter() - t0:.1f} s")

    # Correctness check on a non-multiple of 256 (exercises the bounds check)
    torch.manual_seed(0)
    n_odd = 1_000_003
    a_odd = torch.randn(n_odd, device="cuda")
    b_odd = torch.randn(n_odd, device="cuda")
    err_odd = (vadd_mod.vector_add(a_odd, b_odd, 256) - (a_odd + b_odd)).abs().max().item()
    blocks_odd = (n_odd + 255) // 256
    extra_odd = blocks_odd * 256 - n_odd
    print(f"n={n_odd:,d}: {blocks_odd:,d} blocks x 256 threads ({extra_odd} guard threads), max_abs_err={err_odd:.1e}")
    del a_odd, b_odd

    # Bandwidth benchmark at 2^26 floats (768 MiB moved per add, far larger than L2)
    n_big = 1 << 26
    a_big = torch.randn(n_big, device="cuda")
    b_big = torch.randn(n_big, device="cuda")
    c_ref = a_big + b_big
    err_big = (vadd_mod.vector_add(a_big, b_big, 256) - c_ref).abs().max().item()
    print(f"n=2^26 ({n_big:,d}): max_abs_err={err_big:.1e}")

    for threads in (64, 128, 256, 512, 1024):
        ms = bench(lambda th=threads: vadd_mod.vector_add(a_big, b_big, th))
        gbs = 12 * n_big / ms / 1e6
        vadd_rows.append(
            {
                "machine": MACHINE,
                "impl": f"cuda_vector_add_t{threads}",
                "threads_per_block": threads,
                "n_elements": n_big,
                "ms": round(ms, 4),
                "gbs": round(gbs, 1),
                # NOTE: only the 256-thread run's error was measured; the other rows hold a literal 0.0, not a measurement.
                "max_abs_err": err_big if threads == 256 else 0.0,
            }
        )
    ms_pt = bench(lambda: a_big + b_big)
    vadd_rows.append(
        {
            "machine": MACHINE,
            "impl": "torch_add",
            "threads_per_block": 0,
            "n_elements": n_big,
            "ms": round(ms_pt, 4),
            "gbs": round(12 * n_big / ms_pt / 1e6, 1),
            "max_abs_err": 0.0,  # NOTE: literal 0.0 (torch_add is the reference itself), not a measurement
        }
    )

    print(f"\n{'implementation':24s} {'ms':>8s} {'GB/s':>8s}")
    for r in vadd_rows:
        print(f"{r['impl']:24s} {r['ms']:8.3f} {r['gbs']:8.1f}")
    save_csv("vector-add.csv", vadd_rows)
    del a_big, b_big, c_ref
    torch.cuda.empty_cache()
else:
    print("no CUDA compiler available: skipped vector_add build and benchmark")

# %% [markdown]
# ## 3 · Matrix multiply: strided naive → coalesced naive → tiled → cuBLAS
#
# Four kernels that compute the exact same float32 matrix product `C = A @ B` (`N x N`):
#
# 1. **`matmul_naive_strided`**: `row` on `threadIdx.x`, `col` on `threadIdx.y`. Adjacent threads in a
#    warp read `A[row * N + k]` with stride `N` floats (uncoalesced).
# 2. **`matmul_naive_coalesced`**: swap two characters — `col` on `threadIdx.x`, `row` on `threadIdx.y`.
#    Adjacent threads in a warp share `A[row * N + k]` (broadcast) and read consecutive `B[k * N + col]`
#    (coalesced).
# 3. **`matmul_tiled_16`**: each `16 x 16` block loads a `16 x 16` tile of `A` and a `16 x 16` tile of
#    `B` into on-chip `__shared__` memory, calls `__syncthreads()`, multiplies from shared memory, and
#    calls `__syncthreads()` before loading the next tile.
# 4. **`matmul_tiled_32`**: the same tiled kernel with `32 x 32 = 1,024` threads per block.
#
# Plus PyTorch's `A @ B` (cuBLAS) as the reference and ceiling.

# %%
MM_CUDA = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>

__global__ void matmul_naive_strided_kernel(const float* A, const float* B, float* C, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < N && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < N; ++k) {
            acc += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = acc;
    }
}

__global__ void matmul_naive_coalesced_kernel(const float* A, const float* B, float* C, int N) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < N && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < N; ++k) {
            acc += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = acc;
    }
}

template <int TILE>
__global__ void matmul_tiled_kernel(const float* A, const float* B, float* C, int N) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int col = blockIdx.x * TILE + tx;
    int row = blockIdx.y * TILE + ty;

    float acc = 0.0f;
    int num_tiles = (N + TILE - 1) / TILE;
    for (int t = 0; t < num_tiles; ++t) {
        int a_col = t * TILE + tx;
        int b_row = t * TILE + ty;
        As[ty][tx] = (row < N && a_col < N) ? A[row * N + a_col] : 0.0f;
        Bs[ty][tx] = (b_row < N && col < N) ? B[b_row * N + col] : 0.0f;
        __syncthreads();

        for (int k = 0; k < TILE; ++k) {
            acc += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();
    }
    if (row < N && col < N) {
        C[row * N + col] = acc;
    }
}

__global__ void diverge_kernel(const float* x, float* y, int n, int split_by_lane) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    bool cond = split_by_lane ? ((threadIdx.x & 1) == 0) : ((blockIdx.x & 1) == 0);
    if (cond) {
        for (int k = 0; k < 256; ++k) v = v * 1.0001f + 0.0001f;
    } else {
        for (int k = 0; k < 256; ++k) v = v * 0.9999f - 0.0001f;
    }
    y[i] = v;
}

static void check_mm(const torch::Tensor& A, const torch::Tensor& B) {
    TORCH_CHECK(A.is_cuda() && B.is_cuda(), "CUDA tensors only");
    TORCH_CHECK(A.dtype() == torch::kFloat32 && B.dtype() == torch::kFloat32, "float32 only");
    TORCH_CHECK(A.is_contiguous() && B.is_contiguous(), "contiguous tensors only");
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2 && A.size(0) == A.size(1) && A.sizes() == B.sizes(),
                "square N x N matrices of equal size required");
}

torch::Tensor matmul_naive_strided(torch::Tensor A, torch::Tensor B) {
    check_mm(A, B);
    int N = static_cast<int>(A.size(0));
    auto C = torch::empty({N, N}, A.options());
    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (N + 15) / 16);
    matmul_naive_strided_kernel<<<grid, block>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), N);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return C;
}

torch::Tensor matmul_naive_coalesced(torch::Tensor A, torch::Tensor B) {
    check_mm(A, B);
    int N = static_cast<int>(A.size(0));
    auto C = torch::empty({N, N}, A.options());
    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (N + 15) / 16);
    matmul_naive_coalesced_kernel<<<grid, block>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), N);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return C;
}

torch::Tensor matmul_tiled_16(torch::Tensor A, torch::Tensor B) {
    check_mm(A, B);
    int N = static_cast<int>(A.size(0));
    auto C = torch::empty({N, N}, A.options());
    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (N + 15) / 16);
    matmul_tiled_kernel<16><<<grid, block>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), N);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return C;
}

torch::Tensor matmul_tiled_32(torch::Tensor A, torch::Tensor B) {
    check_mm(A, B);
    int N = static_cast<int>(A.size(0));
    auto C = torch::empty({N, N}, A.options());
    dim3 block(32, 32);
    dim3 grid((N + 31) / 32, (N + 31) / 32);
    matmul_tiled_kernel<32><<<grid, block>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), N);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return C;
}

torch::Tensor diverge_test(torch::Tensor x, int split_by_lane) {
    auto y = torch::empty_like(x);
    int n = static_cast<int>(x.numel());
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    diverge_kernel<<<blocks, threads>>>(x.data_ptr<float>(), y.data_ptr<float>(), n, split_by_lane);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
"""

MM_CPP = """
torch::Tensor matmul_naive_strided(torch::Tensor A, torch::Tensor B);
torch::Tensor matmul_naive_coalesced(torch::Tensor A, torch::Tensor B);
torch::Tensor matmul_tiled_16(torch::Tensor A, torch::Tensor B);
torch::Tensor matmul_tiled_32(torch::Tensor A, torch::Tensor B);
torch::Tensor diverge_test(torch::Tensor x, int split_by_lane);
"""

mm_mod = None
mm_build_dir = None
if CAN_COMPILE:
    mm_build_dir = pathlib.Path(tempfile.mkdtemp(prefix="lab_4_2_mm_"))
    t0 = time.perf_counter()
    mm_mod = load_inline(
        name="lab_4_2_mm",
        cpp_sources=MM_CPP,
        cuda_sources=MM_CUDA,
        functions=[
            "matmul_naive_strided",
            "matmul_naive_coalesced",
            "matmul_tiled_16",
            "matmul_tiled_32",
            "diverge_test",
        ],
        extra_cuda_cflags=["-O3"],
        build_directory=str(mm_build_dir),
    )
    print(f"compiled lab_4_2_mm in {time.perf_counter() - t0:.1f} s")
else:
    print("no CUDA compiler available: skipped matmul kernel compilation")

# %% [markdown]
# ### 3a · Correctness checks against `torch.matmul`
#
# Always verify correctness *before* timing, including a size (`n = 300`) that is not a multiple of
# 16 or 32 so every boundary check in the tiled kernel is exercised. Small float32 differences
# (~`1e-5` to `1e-3`) are normal: float32 addition is not associative, and cuBLAS accumulates partial
# sums in a different order from a plain `k = 0 .. N-1` loop.

# %%
corr_rows = []
if CAN_COMPILE:
    print("allow_tf32:", torch.backends.cuda.matmul.allow_tf32)
    torch.manual_seed(42)
    for N in (300, 512):
        A = torch.randn(N, N, device="cuda")
        B = torch.randn(N, N, device="cuda")
        ref = A @ B
        for name, fn in (
            ("naive_strided", mm_mod.matmul_naive_strided),
            ("naive_coalesced", mm_mod.matmul_naive_coalesced),
            ("tiled_16", mm_mod.matmul_tiled_16),
            ("tiled_32", mm_mod.matmul_tiled_32),
        ):
            out = fn(A, B)
            max_err = (out - ref).abs().max().item()
            assert max_err < 1e-2, f"{name} failed at N={N}: max_err={max_err}"
            corr_rows.append({"n": N, "kernel": name, "max_abs_err": float(f"{max_err:.3e}")})
            print(f"N={N:4d}  {name:18s}  max_abs_err = {max_err:.3e}  OK")
        del A, B, ref
    save_csv("correctness.csv", corr_rows)
else:
    print("no CUDA compiler available: skipped correctness checks")

# %% [markdown]
# ### 3b · Benchmark: naive strided, naive coalesced, tiled 16, tiled 32, and cuBLAS
#
# Sweep `N = 256, 512, 1024, 2048, 4096` (float32). Every kernel computes `2 N^3` FLOPs.

# %%
mm_rows = []
if CAN_COMPILE:
    torch.manual_seed(0)
    sizes = (256, 512, 1024, 2048, 4096)
    kernels = (
        ("naive_strided", lambda a, b: mm_mod.matmul_naive_strided(a, b)),
        ("naive_coalesced", lambda a, b: mm_mod.matmul_naive_coalesced(a, b)),
        ("tiled_16", lambda a, b: mm_mod.matmul_tiled_16(a, b)),
        ("tiled_32", lambda a, b: mm_mod.matmul_tiled_32(a, b)),
        ("cublas", lambda a, b: a @ b),
    )
    for N in sizes:
        A = torch.randn(N, N, device="cuda")
        B = torch.randn(N, N, device="cuda")
        ref = A @ B
        for name, fn in kernels:
            out = fn(A, B)
            err = (out - ref).abs().max().item()
            ms = bench(lambda f=fn: f(A, B), min_ms=40.0, repeats=7 if N <= 2048 else 5, warmup=2)
            gflops = 2 * (N**3) / ms / 1e6
            mm_rows.append(
                {
                    "machine": MACHINE,
                    "kernel": name,
                    "n": N,
                    "ms": round(ms, 4),
                    "gflops": round(gflops, 1),
                    "max_abs_err": float(f"{err:.3e}"),
                }
            )
        del A, B, ref
        torch.cuda.empty_cache()

    print(f"{'N':>5s} {'kernel':17s} {'ms':>9s} {'GFLOP/s':>9s} {'% cuBLAS':>9s} {'vs strided':>11s}")
    for N in sizes:
        sub = {r["kernel"]: r for r in mm_rows if r["n"] == N}
        cb = sub["cublas"]["gflops"]
        st = sub["naive_strided"]["gflops"]
        for name, _ in kernels:
            r = sub[name]
            print(
                f"{N:5d} {name:17s} {r['ms']:9.3f} {r['gflops']:9.1f} "
                f"{100 * r['gflops'] / cb:8.1f}% {r['gflops'] / st:10.2f}x"
            )
        print()
    save_csv("matmul-kernels.csv", mm_rows)
else:
    print("no CUDA compiler available: skipped matmul benchmark")

# %%
if mm_rows:
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8.0, 4.8))
        styles = {
            "naive_strided": ("x--", "naive (strided)"),
            "naive_coalesced": ("s--", "naive (coalesced)"),
            "tiled_16": ("o-", "tiled 16x16"),
            "tiled_32": ("^-", "tiled 32x32"),
            "cublas": ("D-", "cuBLAS (torch.matmul)"),
        }
        for name, (sty, label) in styles.items():
            pts = [r for r in mm_rows if r["kernel"] == name]
            ax.plot([p["n"] for p in pts], [p["gflops"] for p in pts], sty, label=label)
        ax.set_xscale("log", base=2)
        ax.set_xticks([256, 512, 1024, 2048, 4096])
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.set_xlabel("matrix size N (N x N float32)")
        ax.set_ylabel("achieved GFLOP/s")
        ax.set_title(f"Matmul kernels on {MACHINE}")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.show()
    except ImportError:
        print("matplotlib not installed: read the table above instead")

# %% [markdown]
# ## 4 · Warp divergence and the hardware profiler (`ncu`)
#
# ### 4a · Warp divergence
#
# All 32 threads in a warp execute one instruction at a time. Here every thread runs a 256-step loop
# inside an `if / else`: in the first call the branch depends on `blockIdx.x & 1` (all 32 threads in
# every warp agree), and in the second call it depends on `threadIdx.x & 1` (even and odd lanes inside
# every warp disagree). Total FLOPs and total bytes are identical.

# %%
div_rows = []
if CAN_COMPILE:
    x_div = torch.randn(1 << 22, device="cuda")
    for label, mode in (("aligned_by_block", 0), ("divergent_even_odd_lane", 1)):
        ms = bench(lambda m=mode: mm_mod.diverge_test(x_div, m))
        div_rows.append({"machine": MACHINE, "mode": label, "n_elements": 1 << 22, "ms": round(ms, 4)})
    ratio = div_rows[1]["ms"] / div_rows[0]["ms"]
    for r in div_rows:
        print(f"{r['mode']:26s} {r['ms']:8.3f} ms")
    print(f"slowdown from intra-warp divergence: {ratio:.2f}x")
    save_csv("divergence.csv", div_rows)
    del x_div
    torch.cuda.empty_cache()
else:
    print("no CUDA compiler available: skipped warp divergence test")

# %% [markdown]
# ### 4b · Optional: ask Nsight Compute (`ncu`) what happened inside the chip
#
# Why did coalescing give a 4x speed-up? Why did `tiled_32` cut DRAM traffic in half yet run slower
# than `tiled_16`? And why is cuBLAS still far faster than both? Nsight Compute answers directly from
# the hardware counters (needs `ncu` and GPU counter permission; Kaggle and Colab usually disable it,
# in which case this cell prints why and moves on).

# %%
NCU_METRICS = (
    "gpu__time_duration.sum,"
    "dram__bytes_read.sum,"
    "dram__bytes_write.sum,"
    "dram__throughput.avg.pct_of_peak_sustained_elapsed,"
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,"
    "l1tex__throughput.avg.pct_of_peak_sustained_elapsed,"
    "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active,"
    "sm__warps_active.avg.pct_of_peak_sustained_active"
)

ncu_rows = []
if CAN_COMPILE and shutil.which("ncu"):
    ncu_script = mm_build_dir / "ncu_runner.py"
    ncu_script.write_text(
        "import importlib.util, sys, torch\n"
        f"spec = importlib.util.spec_from_file_location('lab_4_2_mm', {str(mm_build_dir / 'lab_4_2_mm.so')!r})\n"
        "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)\n"
        "kind, N = sys.argv[1], int(sys.argv[2])\n"
        "A = torch.randn(N, N, device='cuda'); B = torch.randn(N, N, device='cuda')\n"
        "fns = {\n"
        "    'naive_strided': lambda: mod.matmul_naive_strided(A, B),\n"
        "    'naive_coalesced': lambda: mod.matmul_naive_coalesced(A, B),\n"
        "    'tiled_16': lambda: mod.matmul_tiled_16(A, B),\n"
        "    'tiled_32': lambda: mod.matmul_tiled_32(A, B),\n"
        "    'cublas': lambda: A @ B,\n"
        "}\n"
        "fn = fns[kind]\n"
        "for _ in range(2): fn()\n"
        "torch.cuda.synchronize()\n"
        "torch.cuda.profiler.start(); fn(); torch.cuda.synchronize(); torch.cuda.profiler.stop()\n"
    )
    N_NCU = 2048
    to_bytes = {"byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9}
    to_ms = {"ns": 1e-6, "usecond": 1e-3, "us": 1e-3, "msecond": 1.0, "ms": 1.0, "second": 1e3, "s": 1e3}
    for kind in ("naive_strided", "naive_coalesced", "tiled_16", "tiled_32", "cublas"):
        try:
            res = subprocess.run(
                [
                    "ncu",
                    "--csv",
                    "--profile-from-start",
                    "off",
                    "--metrics",
                    NCU_METRICS,
                    sys.executable,
                    str(ncu_script),
                    kind,
                    str(N_NCU),
                ],
                capture_output=True,
                text=True,
                timeout=300,
            )
        except Exception as ex:
            print(f"ncu {kind}: {type(ex).__name__}: {ex}")
            continue
        lines = [ln for ln in res.stdout.splitlines() if ln.startswith('"')]
        if not lines:
            print(f"ncu {kind}: no metrics (permission or environment). tail:", (res.stdout + res.stderr)[-260:].strip())
            continue
        rd = list(csv.DictReader(lines))
        kname = rd[0]["Kernel Name"][:56]
        block_sz = rd[0].get("Block Size", "")
        grid_sz = rd[0].get("Grid Size", "")
        vals = {r["Metric Name"]: float(r["Metric Value"].replace(",", "")) for r in rd}
        unit = {r["Metric Name"]: r["Metric Unit"] for r in rd}
        ms = vals["gpu__time_duration.sum"] * to_ms.get(unit["gpu__time_duration.sum"], float("nan"))
        dram_r = vals["dram__bytes_read.sum"] * to_bytes.get(unit["dram__bytes_read.sum"], float("nan"))
        dram_w = vals["dram__bytes_write.sum"] * to_bytes.get(unit["dram__bytes_write.sum"], float("nan"))
        sectors = vals["l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"]
        ncu_rows.append(
            {
                "machine": MACHINE,
                "n": N_NCU,
                "case": kind,
                "kernel": kname,
                "block": block_sz,
                "grid": grid_sz,
                "ms": round(ms, 3),
                "dram_read_gb": round(dram_r / 1e9, 3),
                "dram_write_gb": round(dram_w / 1e9, 3),
                "global_ld_sectors_m": round(sectors / 1e6, 1),
                "dram_pct_peak": round(vals["dram__throughput.avg.pct_of_peak_sustained_elapsed"], 1),
                "l1tex_pct_peak": round(vals["l1tex__throughput.avg.pct_of_peak_sustained_elapsed"], 1),
                "fma_pct_active": round(vals["sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active"], 1),
                "occupancy_pct": round(vals["sm__warps_active.avg.pct_of_peak_sustained_active"], 1),
            }
        )
    if ncu_rows:
        print(
            f"{'case':16s} {'ms':>7s} {'DRAM R GB':>10s} {'LD sect(M)':>11s} "
            f"{'DRAM%':>6s} {'L1/Sh%':>7s} {'FMA%':>6s} {'Occ%':>6s}  block"
        )
        for r in ncu_rows:
            print(
                f"{r['case']:16s} {r['ms']:7.2f} {r['dram_read_gb']:10.3f} {r['global_ld_sectors_m']:11.1f} "
                f"{r['dram_pct_peak']:6.1f} {r['l1tex_pct_peak']:7.1f} {r['fma_pct_active']:6.1f} "
                f"{r['occupancy_pct']:6.1f}  {r['block']}"
            )
        print("(ncu locks GPU clocks to base, so durations are longer than section 3b: compare bytes, sectors and percentages)")
        save_csv("ncu.csv", ncu_rows)
else:
    print("ncu not available here (needs NVIDIA GPU + Nsight Compute + counter access): skipped")

# %% [markdown]
# ## 5 · Checkpoint
#
# Compare your outputs with the reference RTX 3060 run on the Lab 4.2 page. Your exact GFLOP/s will
# differ on another GPU (a T4 was not tried), but these relations should hold on a recent NVIDIA GPU:
#
# - `vector_add` matches `a + b` with `max_abs_err = 0.0` (including for `n = 1,000,003`) and runs at
#   virtually the same GB/s as `torch.add`;
# - all four matmul kernels pass the `n = 300` (non-multiple) and `n = 512` checks with small float32
#   rounding error (`< 1e-2`);
# - swapping `x` and `y` (`naive_strided` → `naive_coalesced`) gives a multi-times speed-up;
# - `tiled_16` beats `naive_coalesced`, and `cublas` (`torch.matmul`) stays several times faster than
#   both;
# - intra-warp divergence slows down the exact same arithmetic by close to 2x.

# %%
print("CHECKPOINT")
if CAN_COMPILE:
    v256 = [r for r in vadd_rows if r["impl"] == "cuda_vector_add_t256"][0]
    vpt = [r for r in vadd_rows if r["impl"] == "torch_add"][0]
    print(f"vector_add 2^26 (t=256): {v256['gbs']:.1f} GB/s vs torch {vpt['gbs']:.1f} GB/s (err={v256['max_abs_err']:.1e})")
    for r in corr_rows:
        if r["n"] == 300:
            print(f"correctness n=300 {r['kernel']:16s}: max_abs_err={r['max_abs_err']:.3e}")
    for N in (2048, 4096):
        sub = {r["kernel"]: r["gflops"] for r in mm_rows if r["n"] == N}
        print(
            f"matmul N={N}: strided {sub['naive_strided']:.1f} | coalesced {sub['naive_coalesced']:.1f} | "
            f"tiled16 {sub['tiled_16']:.1f} | tiled32 {sub['tiled_32']:.1f} | cublas {sub['cublas']:.1f} GFLOP/s"
        )
    print(f"divergence slowdown (even/odd lane vs block): {div_rows[1]['ms'] / div_rows[0]['ms']:.2f}x")
else:
    print("no CUDA compiler available: GPU checkpoint skipped")

# %% [markdown]
# ## 6 · Explore
#
# Change one knob at a time and write one sentence on what changed and why.
#
# | Knob | Try | Question |
# | --- | --- | --- |
# | vector-add block size | look at `threads = 64, 128, 256, 512, 1024` in section 2, then try `threads = 32` | Why is GB/s nearly flat from 64 to 1024, and what happens below 64? |
# | tile size | add `TILE = 8` alongside `16` and `32` | How does `TILE = 8` compare with `16` and `32`, and which resource limits each? |
# | non-power-of-two `N` | benchmark `N = 1000` and `N = 2000` | Do your kernels lose speed on sizes that are not multiples of 32? Does cuBLAS? |
# | naive block shape | change `matmul_naive_coalesced` from `dim3(16, 16)` to `dim3(32, 32)` | Does changing block size alone help the coalesced naive kernel, or hurt it? |
# | shared-memory padding | change `As[TILE][TILE]` to `As[TILE][TILE + 1]` and `Bs[TILE][TILE]` to `Bs[TILE][TILE + 1]` | Does avoiding 32-way bank conflicts change `tiled_32`? |
# | divergence granularity | in `diverge_kernel`, replace `(threadIdx.x & 1) == 0` with `threadIdx.x < 128` | Why does the slowdown disappear even though half of every block takes each branch? |

# %%
# your experiments here

# %% [markdown]
# ## 7 · Failure playground
#
# Three ways CUDA kernels break in real life. For each: run it, read the symptom, diagnose the cause,
# and write down the fix before checking Review 4.2.
#
# ### 7a · Missing bounds check
#
# Remove `if (i < n)` from `vector_add_kernel`. Two things can happen when `n` is not a multiple of
# the block size (or when the grid is slightly too big):
# 1. If the out-of-bounds threads land inside already-allocated memory, **no error is raised** — they
#    silently corrupt neighbouring data.
# 2. If they walk past an unmapped GPU memory page, CUDA raises an **illegal memory access** error.
#    (Part 2 runs in a fresh subprocess so the sticky CUDA error does not poison the rest of your
#    notebook.)

# %%
FAIL_CUDA = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>

__global__ void vadd_no_bounds_kernel(const float* a, const float* b, float* c) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    c[i] = a[i] + b[i];  // BUG: no if (i < n) check
}

template <int TILE>
__global__ void matmul_tiled_nosync_kernel(const float* A, const float* B, float* C, int N) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int tx = threadIdx.x, ty = threadIdx.y;
    int col = blockIdx.x * TILE + tx;
    int row = blockIdx.y * TILE + ty;
    float acc = 0.0f;
    int num_tiles = (N + TILE - 1) / TILE;
    for (int t = 0; t < num_tiles; ++t) {
        int a_col = t * TILE + tx;
        int b_row = t * TILE + ty;
        As[ty][tx] = (row < N && a_col < N) ? A[row * N + a_col] : 0.0f;
        Bs[ty][tx] = (b_row < N && col < N) ? B[b_row * N + col] : 0.0f;
        __syncthreads();
        for (int k = 0; k < TILE; ++k) {
            acc += As[ty][k] * Bs[k][tx];
        }
        // BUG: missing second __syncthreads() before the next tile overwrites As and Bs
    }
    if (row < N && col < N) C[row * N + col] = acc;
}

__global__ void vadd_ok_kernel(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

void vadd_no_bounds(torch::Tensor a, torch::Tensor b, torch::Tensor c, int blocks, int threads) {
    vadd_no_bounds_kernel<<<blocks, threads>>>(a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor matmul_tiled_nosync(torch::Tensor A, torch::Tensor B) {
    int N = static_cast<int>(A.size(0));
    auto C = torch::empty({N, N}, A.options());
    dim3 block(32, 32), grid((N + 31) / 32, (N + 31) / 32);
    matmul_tiled_nosync_kernel<32><<<grid, block>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), N);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return C;
}

torch::Tensor vadd_launch_unchecked(torch::Tensor a, torch::Tensor b, int threads) {
    auto c = torch::zeros_like(a);
    int n = static_cast<int>(a.numel());
    int blocks = (n + threads - 1) / threads;
    vadd_ok_kernel<<<blocks, threads>>>(a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), n);
    // Intentionally clear the error without raising, to show what silent failure looks like:
    cudaGetLastError();
    return c;
}
"""

FAIL_CPP = """
void vadd_no_bounds(torch::Tensor a, torch::Tensor b, torch::Tensor c, int blocks, int threads);
torch::Tensor matmul_tiled_nosync(torch::Tensor A, torch::Tensor B);
torch::Tensor vadd_launch_unchecked(torch::Tensor a, torch::Tensor b, int threads);
"""

fail_mod = None
fail_build_dir = None
if CAN_COMPILE:
    fail_build_dir = pathlib.Path(tempfile.mkdtemp(prefix="lab_4_2_fail_"))
    fail_mod = load_inline(
        name="lab_4_2_fail",
        cpp_sources=FAIL_CPP,
        cuda_sources=FAIL_CUDA,
        functions=["vadd_no_bounds", "matmul_tiled_nosync", "vadd_launch_unchecked"],
        extra_cuda_cflags=["-O3"],
        build_directory=str(fail_build_dir),
    )

    # Part 1: silent corruption of sentinel memory right after n = 200
    n_use = 200
    a = torch.full((256,), 1.0, device="cuda")
    b = torch.full((256,), 2.0, device="cuda")
    c = torch.full((256,), -99.0, device="cuda")  # slots 200..255 are untouched sentinel data (-99.0)
    fail_mod.vadd_no_bounds(a, b, c, 1, 256)
    torch.cuda.synchronize()
    overwritten = int((c[n_use:] != -99.0).sum().item())
    print(f"7a part 1 (silent corruption): n={n_use}, launched 1 block x 256 threads")
    print(f"   sentinel slots [200..255] overwritten: {overwritten} / {256 - n_use}")
    print(f"   c[198:204] = {[round(v, 1) for v in c[198:204].tolist()]}")

    # Part 2: walking far past an allocation in an isolated subprocess -> illegal memory access
    oob_code = (
        "import importlib.util, torch\n"
        f"spec = importlib.util.spec_from_file_location('lab_4_2_fail', {str(fail_build_dir / 'lab_4_2_fail.so')!r})\n"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        "a = torch.ones(1000, device='cuda'); b = torch.ones(1000, device='cuda'); c = torch.empty(1000, device='cuda')\n"
        "try:\n"
        "    m.vadd_no_bounds(a, b, c, 100000, 256)\n"
        "    torch.cuda.synchronize()\n"
        "    print('no error')\n"
        "except Exception as ex:\n"
        "    print('7a part 2 (illegal access):', type(ex).__name__, '-', str(ex).splitlines()[0])\n"
    )
    res = subprocess.run([sys.executable, "-c", oob_code], capture_output=True, text=True)
    print(res.stdout.strip() or res.stderr[-300:])
else:
    print("no CUDA compiler available: skipped 7a (read the kernel and answer the questions)")

# %% [markdown]
# Symptom: with `n = 200` and `256` threads, no error is raised, yet 56 sentinel floats past `n` were
# silently overwritten; with more threads, CUDA aborts with an illegal memory access. Which of the two
# bugs is harder to catch in a real training run, and why? Write down the one-line guard that prevents
# both.

# %% [markdown]
# ### 7b · Missing `__syncthreads()` in the tiled kernel
#
# In `matmul_tiled_nosync_kernel`, the first `__syncthreads()` (after loading `As` and `Bs`) is still
# there, and only the *second* `__syncthreads()` (after the inner `k` loop) was deleted. Run it five
# times on the exact same `1024 x 1024` matrices.

# %%
if CAN_COMPILE:
    torch.manual_seed(0)
    A_race = torch.randn(1024, 1024, device="cuda")
    B_race = torch.randn(1024, 1024, device="cuda")
    ref_race = A_race @ B_race
    errs_race = []
    for run in range(1, 6):
        out_race = fail_mod.matmul_tiled_nosync(A_race, B_race)
        torch.cuda.synchronize()
        e = (out_race - ref_race).abs().max().item()
        errs_race.append(e)
        print(f"run {run}: max_abs_err = {e:.4f}   (out[0,0]={out_race[0,0].item():+.4f}, ref[0,0]={ref_race[0,0].item():+.4f})")
    del A_race, B_race, ref_race, out_race
    torch.cuda.empty_cache()
else:
    print("no CUDA compiler available: skipped 7b (read the kernel and answer the questions)")

# %% [markdown]
# Symptom: every run on the exact same inputs produces a *different*, wrong answer, and no error is
# ever raised. Why is the *second* `__syncthreads()` necessary when the first one is already present?
# Explain what a fast warp does to `As` and `Bs` while a slower warp in the same block is still
# finishing its `k` loop.

# %% [markdown]
# ### 7c · Launching with too many threads per block
#
# Try launching `vector_add` with `threads = 2048` (above the hardware limit of 1,024 threads per
# block): first *without* checking the launch error, then *with* `C10_CUDA_KERNEL_LAUNCH_CHECK()`.

# %%
if CAN_COMPILE:
    x_bad = torch.full((2048,), 1.0, device="cuda")
    y_bad = torch.full((2048,), 2.0, device="cuda")

    silent = fail_mod.vadd_launch_unchecked(x_bad, y_bad, 2048)
    torch.cuda.synchronize()
    print("without launch check -> c[:5] =", silent[:5].tolist(), "(expected [3.0, ...]; kernel never ran!)")

    try:
        _ = vadd_mod.vector_add(x_bad, y_bad, 2048)
        torch.cuda.synchronize()
    except Exception as ex:
        print("with launch check    ->", type(ex).__name__, "-", str(ex).splitlines()[0])

    # Confirm the CUDA context is still healthy after a bad launch configuration
    ok = vadd_mod.vector_add(x_bad, y_bad, 256)
    print("after fixing threads=256 -> c[:5] =", ok[:5].tolist())
else:
    print("no CUDA compiler available: skipped 7c (read the cell and answer the questions)")

# %% [markdown]
# Symptom: without a launch check, the kernel silently never executes and returns all zeros; with the
# check, CUDA rejects the launch with an error for the invalid launch configuration. Note that the unchecked wrapper allocates its output with `zeros_like`, so "all zeros" is what a kernel that never ran leaves behind. What is the maximum number of threads
# per block on your GPU, why is it a fixed hardware limit, and why should every CUDA launcher call
# `C10_CUDA_KERNEL_LAUNCH_CHECK()` (or `cudaGetLastError()`) right after `<<<...>>>`?

# %% [markdown]
# ## 8 · Versions tested

# %%
print("Python", platform.python_version(), "|", platform.platform())
print("PyTorch", torch.__version__, "| CUDA runtime", torch.version.cuda)
if ON_GPU:
    print("GPU:", torch.cuda.get_device_name(0), "| compute capability", torch.cuda.get_device_capability(0))
    try:
        drv = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        print("NVIDIA driver", drv)
    except Exception:
        pass
if NVCC:
    nv = subprocess.run([NVCC, "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-2:]
    print("nvcc:", " | ".join(nv))
if NINJA:
    nj = subprocess.run([NINJA, "--version"], capture_output=True, text=True).stdout.strip()
    print("ninja:", nj)
if shutil.which("ncu"):
    ncu_v = subprocess.run(["ncu", "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1]
    print("ncu:", ncu_v)
