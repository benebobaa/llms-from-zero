# %% [markdown]
# # Lab 4.3 · Triton and FlashAttention
#
# **Goal:** write a fused row-wise softmax kernel in Triton and measure its memory bandwidth against
# unfused PyTorch and `torch.softmax`; build online softmax and tiled attention by hand in plain
# PyTorch to verify exactness; run a minimal Triton FlashAttention forward kernel; measure time and
# peak VRAM of naive attention versus PyTorch's FlashAttention backend (`scaled_dot_product_attention`)
# until naive runs out of memory; and break the code three ways.
#
# **Runs on:** an NVIDIA GPU with Triton (the book's numbers come from an Ampere RTX 3060 12 GB; a T4
# was not tried, and which GPUs Triton supports was not checked here). Without a CUDA GPU, the online-softmax, tiled-attention, and
# precision cells still run on CPU while GPU/Triton-only cells skip cleanly.
#
# **Versions tested:** printed by the last cell.

# %%
import csv
import gc
import math
import os
import pathlib
import platform
import statistics
import subprocess
import time

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import torch
import torch.nn.functional as F

if torch.cuda.is_available():
    DEVICE = "cuda"
else:
    DEVICE = "cpu"
DEVICE = os.environ.get("LAB_DEVICE", DEVICE)  # e.g. LAB_DEVICE=cpu to force the CPU path
ON_GPU = DEVICE == "cuda"

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False

print(
    f"PyTorch {torch.__version__} | device: {DEVICE} | "
    f"Triton: {triton.__version__ if HAS_TRITON else 'not installed'}"
)


def sync(device=DEVICE):
    if device == "cuda":
        torch.cuda.synchronize()


def out_dir():
    forced = os.environ.get("LAB_OUT_DIR")
    if forced:
        d = pathlib.Path(forced)
        d.mkdir(parents=True, exist_ok=True)
        return d
    for candidate in (pathlib.Path("data"), pathlib.Path("../data")):
        if candidate.is_dir():
            d = candidate / "lab-4-3-triton"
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
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) * 1e3


def bench(fn, min_ms=30.0, repeats=7, warmup=3, device=DEVICE):
    """Median milliseconds per call: warm up, size the loop to >= min_ms, repeat, take median."""
    for _ in range(warmup):
        fn()
    sync(device)
    one = max(_loop_ms(fn, 1, device), 1e-4)
    reps = int(min(max(1, math.ceil(min_ms / one)), 5000))
    times = [_loop_ms(fn, reps, device) / reps for _ in range(repeats)]
    return statistics.median(times)


MACHINE = (
    torch.cuda.get_device_name(0)
    if ON_GPU
    else f"{platform.system()} {platform.machine()} ({DEVICE})"
)
print("machine:", MACHINE)

# %% [markdown]
# ## 1 · Predict first
#
# Write down your answers before running the cells below:
#
# 1. **Fused softmax.** Softmax written as 5 separate PyTorch ops moves 32 bytes per float32 element
#    (Ch 4.1). A fused Triton kernel reads `x` once and writes `y` once: 8 bytes per element. On a
#    `4,096 × 4,096` float32 matrix, roughly how much faster do you expect the Triton kernel to be?
# 2. **Online softmax.** You split a row into two chunks `[2.0, 1.0]` and `[4.0, 0.0]`. After chunk 1
#    you have running max `m_1 = 2.0` and running sum `l_1 = e^0 + e^-1`. When chunk 2 arrives with
#    new max `m_2 = 4.0`, why can you not just add chunk 2's exponentials to `l_1`? What factor fixes
#    `l_1`?
# 3. **Attention matrix size.** Take GPT-2 small's head geometry (`H = 12` heads, `d = 64`), batch
#    size `B = 4`, in `float16` (2 bytes per element). How many GiB is one `[B, H, T, T]` score matrix
#    at `T = 4,096`, and at `T = 8,192`? On a 12 GB GPU, where do you expect naive attention to run
#    out of memory?
# 4. **FLOPs versus bytes.** Does FlashAttention do fewer matrix-multiply FLOPs than naive attention,
#    move fewer bytes to and from GPU memory, allocate less VRAM, or all three?
# 5. **Float16 equality.** If naive attention and FlashAttention compute the exact same mathematical
#    formula in `float16`, will `torch.equal(out_naive, out_flash)` return `True` or `False`?

# %% [markdown]
# ## 2 · Triton: a fused softmax kernel
#
# In Ch 4.2 you wrote CUDA kernels at the *thread* level (`threadIdx.x`, `__shared__`,
# `__syncthreads()`). **Triton** lets you write GPU kernels in Python at the *block* (tile) level:
# one program instance handles an entire row (or tile) using vectorised operations, and the Triton
# compiler handles thread mapping, memory coalescing and shared-memory layout.
#
# Below we compare three row-wise softmax implementations on float32 matrices of shape `[4096, C]`:
#
# 1. `naive_softmax`: five separate PyTorch ops (`max`, `-`, `exp`, `sum`, `/`) — ideal traffic
#    32 bytes/element (4 passes over VRAM).
# 2. `torch.softmax`: PyTorch's built-in fused CUDA kernel — ideal traffic 8 bytes/element.
# 3. `triton_softmax`: our 16-line Triton kernel — loads one row once, computes softmax in on-chip
#    registers/SRAM, writes the row back once — ideal traffic 8 bytes/element.

# %%
def naive_softmax(x):
    """Five separate PyTorch ops (same unfused baseline as Ch 4.1)."""
    x_max = x.max(dim=-1, keepdim=True).values
    z = x - x_max
    e = torch.exp(z)
    s = e.sum(dim=-1, keepdim=True)
    return e / s


if ON_GPU and HAS_TRITON:
    @triton.jit
    def softmax_kernel(
        x_ptr,
        y_ptr,
        x_row_stride,
        y_row_stride,
        n_cols,
        BLOCK_SIZE: tl.constexpr,
    ):
        # One program instance owns one full row of the input matrix.
        row_idx = tl.program_id(0)
        col_offsets = tl.arange(0, BLOCK_SIZE)
        mask = col_offsets < n_cols

        # Load the row once from global memory into on-chip registers/SRAM.
        # Out-of-bounds lanes get -inf so they affect neither max nor exp (exp(-inf) = 0).
        x_row_ptr = x_ptr + row_idx * x_row_stride + col_offsets
        x = tl.load(x_row_ptr, mask=mask, other=-float("inf"))

        x_max = tl.max(x, axis=0)
        numerator = tl.exp(x - x_max)
        denominator = tl.sum(numerator, axis=0)
        y = numerator / denominator

        # Write the finished row back to global memory once.
        y_row_ptr = y_ptr + row_idx * y_row_stride + col_offsets
        tl.store(y_row_ptr, y, mask=mask)

    def triton_softmax(x):
        n_rows, n_cols = x.shape
        block_size = triton.next_power_of_2(n_cols)
        num_warps = 4 if block_size <= 1024 else (8 if block_size <= 4096 else 16)
        y = torch.empty_like(x)
        softmax_kernel[(n_rows,)](
            x, y,
            x.stride(0), y.stride(0),
            n_cols,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
        return y

    # Correctness check on both power-of-two and non-power-of-two row widths
    torch.manual_seed(0)
    for r, c in ((4096, 4096), (1024, 3000)):
        xt = torch.randn(r, c, device="cuda", dtype=torch.float32)
        ref = torch.softmax(xt, dim=-1)
        got_triton = triton_softmax(xt)
        got_naive = naive_softmax(xt)
        print(
            f"shape {r}x{c}: max |triton - torch| = {(got_triton - ref).abs().max().item():.2e}  |  "
            f"max |naive - torch| = {(got_naive - ref).abs().max().item():.2e}"
        )
        del xt, ref, got_triton, got_naive
    torch.cuda.empty_cache()
else:
    print("no CUDA GPU with Triton: skipping Triton softmax kernel execution")

# %% [markdown]
# Now benchmark all three across row widths from `512` to `8,192` (including `3,000`, which is not a
# power of two so the `mask` matters). Every matrix is larger than the RTX 3060's 2.25 MiB L2 cache
# (`4,096 × 512 × 4 B = 8 MiB` input + `8 MiB` output = `16 MiB`).
#
# Notice we print two bandwidth numbers:
#
# - **Effective GB/s** counts only the minimum required bytes (`8 × N`, read `x` once + write `y`
#   once). Higher means the operation finished faster.
# - **Ideal-traffic GB/s** counts each variant's own reads and writes (`32 × N` for 5 separate ops,
#   `8 × N` for fused). Both hit ~320–330 GB/s on the 3060, proving the unfused version is not
#   "wasting bandwidth": it is saturating the bus while moving 4× too many bytes.

# %%
softmax_rows = []
if ON_GPU and HAS_TRITON:
    N_ROWS = 4096
    COL_SIZES = [512, 1024, 2048, 3000, 4096, 8192]
    print(
        f"{'cols':>6s} | {'naive ms':>9s} {'torch ms':>9s} {'triton ms':>9s} | "
        f"{'naive eff':>10s} {'torch eff':>10s} {'triton eff':>10s} | {'triton/naive':>12s}"
    )
    print("-" * 92)
    for n_cols in COL_SIZES:
        torch.manual_seed(0)
        x = torch.randn(N_ROWS, n_cols, device="cuda", dtype=torch.float32)
        n_el = N_ROWS * n_cols
        min_bytes = 8 * n_el  # 4 B read + 4 B write

        t_naive = bench(lambda: naive_softmax(x))
        t_torch = bench(lambda: torch.softmax(x, dim=-1))
        t_triton = bench(lambda: triton_softmax(x))

        eff_naive = min_bytes / t_naive / 1e6
        eff_torch = min_bytes / t_torch / 1e6
        eff_triton = min_bytes / t_triton / 1e6

        for variant, ms, ideal_b in (
            ("naive_5op", t_naive, 32),
            ("torch_softmax", t_torch, 8),
            ("triton_fused", t_triton, 8),
        ):
            softmax_rows.append({
                "machine": MACHINE,
                "n_rows": N_ROWS,
                "n_cols": n_cols,
                "n_elements": n_el,
                "variant": variant,
                "ideal_bytes_per_el": ideal_b,
                "ms": round(ms, 5),
                "effective_gbs": round(min_bytes / ms / 1e6, 1),
                "actual_gbs": round((ideal_b * n_el) / ms / 1e6, 1),
            })

        print(
            f"{n_cols:6d} | {t_naive:9.4f} {t_torch:9.4f} {t_triton:9.4f} | "
            f"{eff_naive:8.1f}GB {eff_torch:8.1f}GB {eff_triton:8.1f}GB | {t_naive / t_triton:10.2f} x"
        )
        del x
        torch.cuda.empty_cache()

    save_csv("softmax.csv", softmax_rows)
else:
    print("no CUDA GPU with Triton: skipping softmax GPU benchmark (runs on CUDA)")

# %% [markdown]
# ## 3 · By hand: online softmax and tiled attention in plain PyTorch
#
# Our Triton softmax kernel loaded one whole row into SRAM at once. That works for a row of 4,096
# floats (16 KiB). What about attention? Each row of `S = Q K^T / √d` has length `T`, and we do not
# even *have* `S` in memory unless we compute and store all `T × T` entries first — which blows up
# VRAM and saturates the memory bus.
#
# **Online softmax** lets us walk through a row in small chunks, keeping only two running numbers
# (`m` = running max, `l` = running sum of shifted exponentials) plus a running unnormalised output
# vector `o_tilde`. Whenever a new chunk raises the max from `m_old` to `m_new`, we multiply the old
# `l` and `o_tilde` by `alpha = exp(m_old - m_new)` so every earlier term is rescaled to the new
# max. At the end, one division `o_tilde / l` gives the **exact** attention output.
#
# ### 3a · Worked two-chunk example (every number printed)
#
# Scores `x = [2.0, 1.0, 4.0, 0.0]` split into two chunks of two, with scalar values
# `v = [10.0, 20.0, 30.0, 40.0]`:

# %%
x_demo = torch.tensor([2.0, 1.0, 4.0, 0.0], dtype=torch.float64)
v_demo = torch.tensor([10.0, 20.0, 30.0, 40.0], dtype=torch.float64)

# Full (standard) softmax and weighted value sum
m_full = x_demo.max()
exp_full = torch.exp(x_demo - m_full)
l_full = exp_full.sum()
p_full = exp_full / l_full
o_full = (p_full * v_demo).sum()

print("=== Standard (full row) ===")
print(f"m_full = {m_full.item():.4f}")
print(f"exp(x - m) = {[round(z, 6) for z in exp_full.tolist()]}")
print(f"l_full = {l_full.item():.6f}")
print(f"probs  = {[round(z, 6) for z in p_full.tolist()]}")
print(f"o_full = {o_full.item():.6f}\n")

# Online (two chunks: [2.0, 1.0] then [4.0, 0.0])
c1_x, c1_v = x_demo[:2], v_demo[:2]
c2_x, c2_v = x_demo[2:], v_demo[2:]

# Chunk 1
m1 = c1_x.max()
e1 = torch.exp(c1_x - m1)
l1 = e1.sum()
o_tilde1 = (e1 * c1_v).sum()
print("=== Online chunk 1: x=[2.0, 1.0], v=[10, 20] ===")
print(f"m1 = {m1.item():.4f}, exp(c1 - m1) = {[round(z, 6) for z in e1.tolist()]}")
print(f"l1 = {l1.item():.6f}, o_tilde1 = {o_tilde1.item():.6f}  (chunk-1 output = {(o_tilde1/l1).item():.6f})\n")

# Chunk 2
m_blk = c2_x.max()
m2 = torch.maximum(m1, m_blk)
alpha = torch.exp(m1 - m2)
e2 = torch.exp(c2_x - m2)
l1_rescaled = l1 * alpha
l2 = l1_rescaled + e2.sum()
o_tilde1_rescaled = o_tilde1 * alpha
o_tilde2 = o_tilde1_rescaled + (e2 * c2_v).sum()
o_online = o_tilde2 / l2

print("=== Online chunk 2: x=[4.0, 0.0], v=[30, 40] ===")
print(f"m_blk = {m_blk.item():.4f} -> m2 = {m2.item():.4f}, alpha = exp({m1.item():.1f} - {m2.item():.1f}) = {alpha.item():.6f}")
print(f"e2 = exp(c2 - m2) = {[round(z, 6) for z in e2.tolist()]}, sum(e2) = {e2.sum().item():.6f}")
print(f"l2 = {l1.item():.6f} * {alpha.item():.6f} + {e2.sum().item():.6f} = {l1_rescaled.item():.6f} + {e2.sum().item():.6f} = {l2.item():.6f}")
print(f"o_tilde2 = {o_tilde1.item():.6f} * {alpha.item():.6f} + {(e2*c2_v).sum().item():.6f} = {o_tilde1_rescaled.item():.6f} + {(e2*c2_v).sum().item():.6f} = {o_tilde2.item():.6f}")
print(f"o_online = {o_tilde2.item():.6f} / {l2.item():.6f} = {o_online.item():.6f}")
print(f"|o_online - o_full| = {abs(o_online.item() - o_full.item()):.2e}")

# %% [markdown]
# ### 3b · General online softmax and didactic tiled FlashAttention in PyTorch
#
# Here is the exact FlashAttention algorithm written in plain PyTorch loops over tiles of size
# `B_r` (rows of `Q`) and `B_c` (columns/rows of `K` and `V`). At no point does this function create
# a `[B, H, T, T]` tensor: the largest score tile in memory is `[B, H, B_r, B_c]`.

# %%
def online_softmax_1d(x, block_size=64):
    """Two-pass online softmax on a 1-D tensor (first pass finds global m and l in chunks)."""
    m = torch.tensor(-float("inf"), dtype=x.dtype, device=x.device)
    l = torch.tensor(0.0, dtype=x.dtype, device=x.device)
    for start in range(0, x.numel(), block_size):
        blk = x[start : start + block_size]
        m_new = torch.maximum(m, blk.max())
        l = l * torch.exp(m - m_new) + torch.exp(blk - m_new).sum()
        m = m_new
    return torch.exp(x - m) / l


def naive_attention(q, k, v, is_causal=True):
    """Standard Ch 3.1 attention: materialises the full [B, H, T, T] score and weight matrices."""
    T, d = q.shape[-2], q.shape[-1]
    scale = 1.0 / math.sqrt(d)
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    if is_causal:
        mask = torch.triu(torch.ones(T, T, device=q.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v)


def tiled_flash_attention_ref(q, k, v, block_r=64, block_c=64, is_causal=True):
    """Didactic FlashAttention forward pass in plain PyTorch: never allocates [B, H, T, T]."""
    B, H, T, D = q.shape
    scale = 1.0 / math.sqrt(D)
    out = torch.empty_like(q)

    # Outer loop over Q tiles (each tile is B_r x D; in a GPU kernel these run in parallel!)
    for r0 in range(0, T, block_r):
        r1 = min(r0 + block_r, T)
        q_blk = q[:, :, r0:r1, :]  # [B, H, br, D]
        br = r1 - r0

        # Running statistics kept on-chip (SRAM / registers) in float32
        m_i = torch.full((B, H, br, 1), -float("inf"), device=q.device, dtype=torch.float32)
        l_i = torch.zeros((B, H, br, 1), device=q.device, dtype=torch.float32)
        acc = torch.zeros((B, H, br, D), device=q.device, dtype=torch.float32)

        # For causal attention, K/V blocks strictly after r1 are completely masked out -> skip!
        c_end = r1 if is_causal else T
        for c0 in range(0, c_end, block_c):
            c1 = min(c0 + block_c, T)
            k_blk = k[:, :, c0:c1, :]  # [B, H, bc, D]
            v_blk = v[:, :, c0:c1, :]  # [B, H, bc, D]

            # Tiny [B, H, br, bc] score tile — never written to VRAM
            s_blk = torch.matmul(q_blk.float(), k_blk.float().transpose(-2, -1)) * scale
            if is_causal and c1 > r0:
                q_pos = torch.arange(r0, r1, device=q.device)[:, None]
                k_pos = torch.arange(c0, c1, device=q.device)[None, :]
                s_blk = s_blk.masked_fill(k_pos > q_pos, float("-inf"))

            m_new = torch.maximum(m_i, s_blk.max(dim=-1, keepdim=True).values)
            p_blk = torch.exp(s_blk - m_new)
            alpha = torch.exp(m_i - m_new)

            l_i = l_i * alpha + p_blk.sum(dim=-1, keepdim=True)
            acc = acc * alpha + torch.matmul(p_blk, v_blk.float())
            m_i = m_new

        out[:, :, r0:r1, :] = (acc / l_i).to(q.dtype)

    return out


# Verify online_softmax_1d and tiled_flash_attention_ref in float32
torch.manual_seed(42)
vec = torch.randn(4096, device=DEVICE, dtype=torch.float32)
diff_sm = (online_softmax_1d(vec, block_size=64) - torch.softmax(vec, dim=0)).abs().max().item()
print(f"online_softmax_1d (4096 elements, block=64): max abs diff = {diff_sm:.2e}")

q_t = torch.randn(2, 4, 256, 64, device=DEVICE, dtype=torch.float32)
k_t = torch.randn(2, 4, 256, 64, device=DEVICE, dtype=torch.float32)
v_t = torch.randn(2, 4, 256, 64, device=DEVICE, dtype=torch.float32)
for causal in (False, True):
    ref_o = naive_attention(q_t, k_t, v_t, is_causal=causal)
    til_o = tiled_flash_attention_ref(q_t, k_t, v_t, block_r=64, block_c=64, is_causal=causal)
    print(
        f"tiled_flash_attention_ref (2x4x256x64 fp32, causal={str(causal):5s}): "
        f"max abs diff = {(til_o - ref_o).abs().max().item():.2e}"
    )
del vec, q_t, k_t, v_t, ref_o, til_o
if ON_GPU:
    gc.collect()
    torch.cuda.empty_cache()

# %% [markdown]
# ## 4 · Optional: a minimal Triton FlashAttention forward kernel (~70 lines)
#
# Turning `tiled_flash_attention_ref` into a real GPU kernel in Triton is almost line-for-line the
# same algorithm:
#
# - Each Triton program owns one `(Q-block, batch*head)` pair: the outer loop over `Q` tiles becomes
#   the launch grid `(ceil(T / BLOCK_M), B * H)`, running in parallel across all 28 SMs.
# - The `Q` tile `[BLOCK_M, D]` is loaded **once** into SRAM/registers.
# - The inner loop streams `K` and `V` tiles `[BLOCK_N, D]`, multiplies with `tl.dot` on the tensor
#   cores, updates `(m_i, l_i, acc)` in float32, and writes `O` **once** at the end.

# %%
if ON_GPU and HAS_TRITON:
    @triton.jit
    def flash_attn_fwd_kernel(
        Q_ptr, K_ptr, V_ptr, O_ptr,
        stride_bh, stride_t, stride_d,
        T, scale,
        IS_CAUSAL: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        start_m = tl.program_id(0)
        bh = tl.program_id(1)

        offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        base = bh * stride_bh

        # Load Q tile [BLOCK_M, HEAD_DIM] once; keep it on-chip for the whole inner loop.
        q_ptrs = Q_ptr + base + offs_m[:, None] * stride_t + offs_d[None, :] * stride_d
        q = tl.load(q_ptrs, mask=offs_m[:, None] < T, other=0.0)

        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        # Causal attention skips every K/V block strictly above the diagonal.
        hi = tl.minimum((start_m + 1) * BLOCK_M, T) if IS_CAUSAL else T

        for start_n in range(0, hi, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_mask = offs_n < T

            k_ptrs = K_ptr + base + offs_n[:, None] * stride_t + offs_d[None, :] * stride_d
            v_ptrs = V_ptr + base + offs_n[:, None] * stride_t + offs_d[None, :] * stride_d
            k = tl.load(k_ptrs, mask=n_mask[:, None], other=0.0)
            v = tl.load(v_ptrs, mask=n_mask[:, None], other=0.0)

            # [BLOCK_M, BLOCK_N] scores on tensor cores, accumulated in float32.
            qk = tl.dot(q, tl.trans(k)) * scale
            if IS_CAUSAL:
                valid = n_mask[None, :] & (offs_n[None, :] <= offs_m[:, None])
            else:
                valid = n_mask[None, :]
            qk = tl.where(valid, qk, -float("inf"))

            # Online softmax + rescaled accumulator update.
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.exp(qk - m_ij[:, None])
            alpha = tl.exp(m_i - m_ij)

            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
            m_i = m_ij

        out = (acc / l_i[:, None]).to(tl.float16)
        o_ptrs = O_ptr + base + offs_m[:, None] * stride_t + offs_d[None, :] * stride_d
        tl.store(o_ptrs, out, mask=offs_m[:, None] < T)

    def triton_flash_attention(q, k, v, is_causal=True, block_m=64, block_n=64):
        assert q.is_cuda and q.dtype == torch.float16
        B, H, T, D = q.shape
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        o = torch.empty_like(q)
        grid = (triton.cdiv(T, block_m), B * H)
        flash_attn_fwd_kernel[grid](
            q, k, v, o,
            q.stride(1), q.stride(2), q.stride(3),
            T, 1.0 / math.sqrt(D),
            IS_CAUSAL=is_causal,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            HEAD_DIM=D,
            num_warps=4,
            num_stages=2,
        )
        return o

    # Check our Triton FlashAttention kernel against PyTorch SDPA (and float32 ground truth)
    torch.manual_seed(0)
    q_chk = torch.randn(4, 12, 1024, 64, device="cuda", dtype=torch.float16)
    k_chk = torch.randn(4, 12, 1024, 64, device="cuda", dtype=torch.float16)
    v_chk = torch.randn(4, 12, 1024, 64, device="cuda", dtype=torch.float16)
    for causal in (False, True):
        o_sdpa = F.scaled_dot_product_attention(q_chk, k_chk, v_chk, is_causal=causal)
        o_tri = triton_flash_attention(q_chk, k_chk, v_chk, is_causal=causal)
        o_f32 = naive_attention(q_chk.float(), k_chk.float(), v_chk.float(), is_causal=causal)
        print(
            f"Triton FlashAttention (4x12x1024x64 fp16, causal={str(causal):5s}): "
            f"max|triton - sdpa| = {(o_tri - o_sdpa).abs().max().item():.2e}  |  "
            f"max|triton - fp32| = {(o_tri.float() - o_f32).abs().max().item():.2e}  |  "
            f"max|sdpa - fp32| = {(o_sdpa.float() - o_f32).abs().max().item():.2e}"
        )
    del q_chk, k_chk, v_chk, o_sdpa, o_tri, o_f32
    gc.collect()
    torch.cuda.empty_cache()
else:
    print("no CUDA GPU with Triton: skipping Triton FlashAttention kernel")

# %% [markdown]
# ## 5 · Measure: naive attention vs PyTorch SDPA (FlashAttention) vs Triton
#
# First we confirm that PyTorch's `F.scaled_dot_product_attention` selects the **FlashAttention**
# backend on this GPU (Ampere sm_86 supports FlashAttention-2 in fp16/bf16). Then we sweep context
# length `T` from `512` to `16,384` using GPT-2 small's head geometry (`B = 4`, `H = 12`, `d = 64`,
# `float16`, causal) and record both **time (ms)** and **peak allocated VRAM (MiB)** until naive
# attention runs out of memory.

# %%
B_BENCH, H_BENCH, D_BENCH = 4, 12, 64  # GPT-2 small head geometry (12 x 64 = 768)

# Analytical IO model for T = 4,096 (and the sweep sizes), printed so the chapter uses exact numbers.
print(f"=== Analytical memory and IO table (B={B_BENCH}, H={H_BENCH}, d={D_BENCH}, float16 = 2 B) ===")
print(
    f"{'T':>6s} | {'Q,K,V,O (MiB)':>13s} | {'1x TxT (MiB)':>12s} | "
    f"{'3-kern IO (MiB)':>15s} | {'Flash Br=128 nc':>15s} | {'Flash Br=128 c':>14s}"
)
print("-" * 92)
io_rows = []
for T_io in (512, 1024, 2048, 4096, 8192, 16384):
    bh = B_BENCH * H_BENCH
    qkvo_b = 4 * bh * T_io * D_BENCH * 2
    tt_b = bh * T_io * T_io * 2
    # Bare-minimum 3-kernel standard attention: 4*T*d + 4*T^2 elements per head
    std3_b = bh * (4 * T_io * D_BENCH + 4 * T_io * T_io) * 2
    # FlashAttention (B_r = 128): read Q once, write O once, read K,V T/B_r times
    flash_nc_b = bh * (2 * T_io * D_BENCH + (T_io / 128) * 2 * T_io * D_BENCH) * 2
    # Causal skips half of K,V tiles on average: (T/B_r + 1)/2 passes over K,V
    avg_kv_frac = ((T_io // 128) + 1) / (2 * (T_io // 128))
    flash_c_b = bh * (2 * T_io * D_BENCH + (T_io / 128) * avg_kv_frac * 2 * T_io * D_BENCH) * 2
    print(
        f"{T_io:6d} | {qkvo_b / 2**20:13.1f} | {tt_b / 2**20:12.1f} | "
        f"{std3_b / 2**20:15.1f} | {flash_nc_b / 2**20:15.1f} | {flash_c_b / 2**20:14.1f}"
    )
    io_rows.append({
        "B": B_BENCH, "H": H_BENCH, "D": D_BENCH, "T": T_io,
        "qkvo_mib": round(qkvo_b / 2**20, 2),
        "one_tt_mib": round(tt_b / 2**20, 2),
        "std_3kernel_io_mib": round(std3_b / 2**20, 2),
        "flash_br128_noncausal_io_mib": round(flash_nc_b / 2**20, 2),
        "flash_br128_causal_io_mib": round(flash_c_b / 2**20, 2),
    })

# %%
attn_rows = []

if ON_GPU:
    from torch.nn.attention import SDPBackend, sdpa_kernel

    # Verify the FlashAttention SDPA backend runs on this GPU
    q0 = torch.randn(1, 4, 256, 64, device="cuda", dtype=torch.float16)
    k0 = torch.randn_like(q0)
    v0 = torch.randn_like(q0)
    try:
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            _ = F.scaled_dot_product_attention(q0, k0, v0, is_causal=True)
        torch.cuda.synchronize()
        HAS_FLASH_SDPA = True
        print("SDPA FlashAttention backend: AVAILABLE and verified")
    except RuntimeError as e:
        HAS_FLASH_SDPA = False
        print("SDPA FlashAttention backend unavailable:", e)
    del q0, k0, v0
    gc.collect()
    torch.cuda.empty_cache()

    def measure_mem_mib(fn):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        out = fn()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
        del out
        gc.collect()
        torch.cuda.empty_cache()
        return peak / (1024 ** 2), (peak - base) / (1024 ** 2)

    def sdpa_flash_call(q, k, v):
        if HAS_FLASH_SDPA:
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                return F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    T_LIST = [512, 1024, 2048, 4096, 6144, 8192, 16384]
    print(
        f"\n{'T':>6s} | {'variant':14s} | {'status':6s} | {'ms':>9s} | "
        f"{'peak MiB':>10s} | {'extra MiB':>10s} | {'TFLOP/s':>8s}"
    )
    print("-" * 82)

    for T in T_LIST:
        torch.manual_seed(0)
        q = torch.randn(B_BENCH, H_BENCH, T, D_BENCH, device="cuda", dtype=torch.float16)
        k = torch.randn(B_BENCH, H_BENCH, T, D_BENCH, device="cuda", dtype=torch.float16)
        v = torch.randn(B_BENCH, H_BENCH, T, D_BENCH, device="cuda", dtype=torch.float16)

        # Causal attention does half the matmul FLOPs of non-causal: 2 * B * H * T^2 * D
        causal_flops = 2 * B_BENCH * H_BENCH * T * T * D_BENCH

        variants = [
            ("naive", lambda: naive_attention(q, k, v, is_causal=True)),
            ("sdpa_flash", lambda: sdpa_flash_call(q, k, v)),
        ]
        if HAS_TRITON:
            variants.append(("triton_flash", lambda: triton_flash_attention(q, k, v, is_causal=True)))

        for vname, fn in variants:
            try:
                peak_mib, extra_mib = measure_mem_mib(fn)
                ms = bench(fn, min_ms=30.0, repeats=7, warmup=3)
                tflops = causal_flops / (ms * 1e-3) / 1e12
                attn_rows.append({
                    "machine": MACHINE,
                    "B": B_BENCH, "H": H_BENCH, "D": D_BENCH, "T": T,
                    "dtype": "float16", "is_causal": True,
                    "variant": vname, "status": "ok",
                    "ms": round(ms, 4),
                    "peak_mib": round(peak_mib, 1),
                    "extra_mib": round(extra_mib, 1),
                    "tflops": round(tflops, 2),
                })
                print(
                    f"{T:6d} | {vname:14s} | {'ok':6s} | {ms:9.4f} | "
                    f"{peak_mib:10.1f} | {extra_mib:10.1f} | {tflops:8.2f}"
                )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                attn_rows.append({
                    "machine": MACHINE,
                    "B": B_BENCH, "H": H_BENCH, "D": D_BENCH, "T": T,
                    "dtype": "float16", "is_causal": True,
                    "variant": vname, "status": "OOM",
                    "ms": "", "peak_mib": "", "extra_mib": "", "tflops": "",
                })
                print(
                    f"{T:6d} | {vname:14s} | {'OOM':6s} | {'--':>9s} | "
                    f"{'--':>10s} | {'--':>10s} | {'--':>8s}"
                )

        del q, k, v
        torch.cuda.empty_cache()

    save_csv("attention-bench.csv", attn_rows)
    save_csv("io-model.csv", io_rows)
else:
    print("no CUDA GPU: running tiny CPU sanity check (naive vs SDPA math backend)")
    torch.manual_seed(0)
    for T in (128, 256):
        q = torch.randn(1, 4, T, 64)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        t_n = bench(lambda: naive_attention(q, k, v, is_causal=True), min_ms=10.0, repeats=3, warmup=1)
        t_s = bench(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True), min_ms=10.0, repeats=3, warmup=1)
        diff = (naive_attention(q, k, v, is_causal=True) - F.scaled_dot_product_attention(q, k, v, is_causal=True)).abs().max().item()
        print(f"CPU sanity T={T}: naive {t_n:.2f} ms, SDPA {t_s:.2f} ms, max diff {diff:.2e}")

# %% [markdown]
# Plot the measured time and peak VRAM against sequence length `T` (GPU runs only).

# %%
try:
    import matplotlib.pyplot as plt

    if attn_rows:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
        styles = {
            "naive": ("o-", "naive (materialises T x T)"),
            "sdpa_flash": ("s-", "PyTorch SDPA (FlashAttention)"),
            "triton_flash": ("^--", "our Triton FlashAttention"),
        }
        for vname, (fmt, label) in styles.items():
            sub = [r for r in attn_rows if r["variant"] == vname and r["status"] == "ok"]
            if not sub:
                continue
            ts = [r["T"] for r in sub]
            ax1.plot(ts, [r["ms"] for r in sub], fmt, label=label)
            ax2.plot(ts, [r["peak_mib"] for r in sub], fmt, label=label)

        for ax, title, ylabel in (
            (ax1, "Attention forward time vs T (fp16, causal)", "time (ms)"),
            (ax2, "Peak allocated VRAM vs T (B=4, H=12, d=64)", "peak VRAM (MiB)"),
        ):
            ax.set_xlabel("sequence length T")
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.legend()
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()
    else:
        print("no GPU benchmark rows to plot")
except ImportError:
    print("matplotlib not installed: skip the plot")

# %% [markdown]
# ## 6 · Checkpoint
#
# Compare your outputs against the book's RTX 3060 reference run (numbers on a T4 or another GPU
# will differ; the *relations* must hold):
#
# - **Triton fused softmax (`4,096 × 4,096`, float32):** the differences against `torch.softmax` print at
#   float32 rounding (the book's GPU printout was not saved, so no value is quoted). Timings:
#
# ```text
# 4096 | naive 1.6449 ms (81.6 GB/s eff) | torch 0.4276 ms (313.9 GB/s) | triton 0.4045 ms (331.8 GB/s, 4.07 x)
# 8192 | naive 3.2336 ms (83.0 GB/s eff) | torch 0.8114 ms (330.8 GB/s) | triton 0.8076 ms (332.4 GB/s, 4.00 x)
# ```
#
# - **Online softmax worked example (`[2.0, 1.0, 4.0, 0.0]`, `v = [10, 20, 30, 40]`):**
#   `m2 = 4.0000`, `alpha = 0.135335`, `l2 = 1.203438`, `o_online = 27.489343`,
#   `|o_online - o_full| = 0.00e+00` (a last-bit difference in `float64` is also normal for other inputs).
# - **Didactic tiled FlashAttention (`2×4×256×64`, float32):** float32 rounding; the CPU rerun saved in
#   the repo gives `max abs diff = 3.28e-07` (non-causal) and `5.36e-07` (causal).
# - **Triton FlashAttention (`4×12×1024×64`, float16):** `max |triton - sdpa|` near float16 rounding
#   (the book's value was not saved).
# - **Attention scaling (`B = 4, H = 12, d = 64`, float16, causal):**
#
# ```text
# T= 4096 | naive       64.0502 ms | peak 3192.2 MiB (extra 3120.1 MiB) |  1.61 TFLOP/s
# T= 4096 | sdpa_flash   4.3772 ms | peak   96.9 MiB (extra   24.8 MiB) | 23.55 TFLOP/s
# T= 4096 | triton_flash 4.4506 ms | peak   96.1 MiB (extra   24.0 MiB) | 23.16 TFLOP/s
# T= 8192 | naive       OOM
# T= 8192 | sdpa_flash  16.9569 ms | peak  193.6 MiB (extra   49.5 MiB) | 24.32 TFLOP/s
# T=16384 | sdpa_flash  66.8584 ms | peak  387.1 MiB (extra   99.0 MiB) | 24.67 TFLOP/s
# ```

# %% [markdown]
# ## 7 · Explore
#
# Change one knob at a time and write one sentence on what changed and why.
#
# | Knob | Try | Question |
# | --- | --- | --- |
# | softmax row width | try `n_cols = 1000`, `4096`, `16384`, `65536` in `triton_softmax` | Where does loading a full row into SRAM start to lose speed or fail, and how does online softmax lift that cap? |
# | `num_warps` | run `softmax_kernel` at `n_cols = 4096` with `num_warps = 2, 4, 8, 16` | How much does warp count move the achieved GB/s? |
# | chunk size `block_c` | run `tiled_flash_attention_ref` with `block_c = 16, 32, 64, 128` | Does the output change at all? What changes about the number of `K, V` passes? |
# | `is_causal` | time SDPA and Triton FlashAttention at `T = 4096` with `is_causal=False` vs `True` | Why is causal attention nearly 2× faster, while naive attention barely speeds up at all? |
# | `dtype` in SDPA | run `F.scaled_dot_product_attention` in `float32` vs `float16` vs `bfloat16` at `T = 4096` | Which backend runs for `float32`? What happens to peak VRAM and time? |
# | Triton tile size | try `block_m=32, block_n=32` vs `64, 64` vs `128, 64` in `triton_flash_attention` | Which tile gives the best time on your GPU, and how does `B_r` change the number of `K, V` reads? |

# %%
# your experiments here

# %% [markdown]
# ## 8 · Failure playground
#
# Three broken runs below. For each: execute it, read the symptom, diagnose the cause, and write
# the fix. Hints are in Review 4.3; answers are not.
#
# ### 8a · Online softmax without rescaling the running sum
#
# Someone writes the online softmax loop and forgets to multiply the running sum `l` (and
# accumulator `o_tilde`) by `alpha = exp(m_old - m_new)` when chunk 2 raises the max from `2.0` to
# `4.0`.

# %%
# Chunk 1: [2.0, 1.0], Chunk 2: [4.0, 0.0], Values: [10, 20, 30, 40]
m_bad = c1_x.max()
e1_bad = torch.exp(c1_x - m_bad)
l_bad = e1_bad.sum()
o_tilde_bad = (e1_bad * c1_v).sum()

# BUG: chunk 2 updates m_bad, but forgets to rescale l_bad and o_tilde_bad by exp(m_old - m_new)!
m_new_bad = torch.maximum(m_bad, c2_x.max())
e2_bad = torch.exp(c2_x - m_new_bad)
l_bad = l_bad + e2_bad.sum()                  # <-- missing * exp(m_bad - m_new_bad)
o_tilde_bad = o_tilde_bad + (e2_bad * c2_v).sum()  # <-- missing * exp(m_bad - m_new_bad)
o_bad = o_tilde_bad / l_bad

# Also show what happens to the probabilities if you divide chunk 1's e1 and chunk 2's e2 by l_bad
p_bad_using_new_m = torch.exp(x_demo - m_new_bad) / l_bad

print(f"8a true   : l = {l_full.item():.6f}, sum(p) = {p_full.sum().item():.6f}, o = {o_full.item():.6f}")
print(f"8a broken : l = {l_bad.item():.6f}, sum(exp(x-m2)/l_bad) = {p_bad_using_new_m.sum().item():.6f}, o = {o_bad.item():.6f}")
print(f"8a error in output o: {abs(o_bad.item() - o_full.item()):.6f} (factor of exp(m2 - m1) = {math.exp(2.0):.2f}x weight on chunk 1)")

# %% [markdown]
# Symptom: no crash, no `NaN`, yet the output `o` is off by more than 7 units and the denominator
# `l` is nearly twice too large. (The printed `sum(exp(x-m2)/l_bad)` of about 0.50 mixes the correct
# numerators with the wrong denominator; the weights the loop effectively applies, chunk 1 shifted by
# `m_1` and chunk 2 by `m_2` over the same `l_bad`, sum to exactly 1, so a sum-to-1 assertion would
# not catch this bug.) Why are chunk 1's terms `e^2 ≈ 7.39×` too large relative to chunk 2's? What
# single factor fixes both `l_bad` and `o_tilde_bad`?
#
# ### 8b · Naive attention out of memory at long `T`
#
# `Q`, `K` and `V` for `B = 4, H = 12, T = 8,192, d = 64` in `float16` take only 144 MiB combined —
# barely 1 % of a 12 GB GPU. Yet calling `naive_attention(Q, K, V)` crashes.

# %%
T_OOM = 8192
qkv_mib = 3 * B_BENCH * H_BENCH * T_OOM * D_BENCH * 2 / (1024 ** 2)
one_tt_gib = B_BENCH * H_BENCH * T_OOM * T_OOM * 2 / (1024 ** 3)
print(f"8b input Q+K+V size at T={T_OOM}: {qkv_mib:.1f} MiB | one [B, H, T, T] fp16 matrix: {one_tt_gib:.2f} GiB")

if ON_GPU:
    torch.cuda.empty_cache()
    q_big = torch.randn(B_BENCH, H_BENCH, T_OOM, D_BENCH, device="cuda", dtype=torch.float16)
    k_big = torch.randn_like(q_big)
    v_big = torch.randn_like(q_big)
    try:
        _ = naive_attention(q_big, k_big, v_big, is_causal=True)
        torch.cuda.synchronize()
        print("8b: naive_attention fit on this GPU (try T=16384 if you have > 16 GB VRAM)")
    except torch.cuda.OutOfMemoryError as e:
        print("8b naive_attention OutOfMemoryError:", str(e).splitlines()[0])
    torch.cuda.empty_cache()

    torch.cuda.reset_peak_memory_stats()
    o_big = F.scaled_dot_product_attention(q_big, k_big, v_big, is_causal=True)
    torch.cuda.synchronize()
    print(f"8b SDPA on the exact same Q, K, V: succeeded! peak VRAM = {torch.cuda.max_memory_allocated() / 2**20:.1f} MiB")
    del q_big, k_big, v_big, o_big
    torch.cuda.empty_cache()
else:
    print("8b no CUDA GPU: on a 12 GB GPU naive attention fails allocating multiple 6.00 GiB [4, 12, 8192, 8192] tensors.")

# %% [markdown]
# Symptom: `torch.cuda.OutOfMemoryError` when the inputs are only 144 MiB. Read the GiB count in
# the error message: which intermediate tensor triggered it, how many copies of `[B, H, T, T]` does
# naive attention hold at once, and why did `scaled_dot_product_attention` finish in a couple of
# hundred MiB on the exact same inputs?
#
# ### 8c · Comparing `float16` kernels with exact equality
#
# A colleague writes a unit test asserting `torch.equal(out_naive, out_flash)` in `float16`. The
# test fails and they conclude FlashAttention is an approximation.

# %%
torch.manual_seed(7)
q_c = torch.randn(2, 8, 512, 64, device=DEVICE, dtype=torch.float16)
k_c = torch.randn_like(q_c)
v_c = torch.randn_like(q_c)

# Reference in float32 (high precision)
out_fp32 = naive_attention(q_c.float(), k_c.float(), v_c.float(), is_causal=True)

# Naive attention in float16 vs SDPA (FlashAttention on GPU, tiled/math on CPU)
out_naive_16 = naive_attention(q_c, k_c, v_c, is_causal=True)
out_sdpa_16 = F.scaled_dot_product_attention(q_c, k_c, v_c, is_causal=True)

exact = torch.equal(out_naive_16, out_sdpa_16)
n_differ = int((out_naive_16 != out_sdpa_16).sum().item())
n_total = out_naive_16.numel()
diff_ns = (out_naive_16 - out_sdpa_16).abs()
diff_n32 = (out_naive_16.float() - out_fp32).abs()
diff_s32 = (out_sdpa_16.float() - out_fp32).abs()

print(f"8c torch.equal(naive_fp16, sdpa_fp16): {exact}  ({n_differ:,d} / {n_total:,d} elements differ)")
print(f"8c |naive_fp16 - sdpa_fp16|: max = {diff_ns.max().item():.2e}, mean = {diff_ns.mean().item():.2e}")
print(f"8c |naive_fp16 - fp32_ref |: max = {diff_n32.max().item():.2e}, mean = {diff_n32.mean().item():.2e}")
print(f"8c |sdpa_fp16  - fp32_ref |: max = {diff_s32.max().item():.2e}, mean = {diff_s32.mean().item():.2e}")
print(f"8c torch.allclose(atol=1e-2, rtol=1e-2): {torch.allclose(out_naive_16, out_sdpa_16, atol=1e-2, rtol=1e-2)}")

# %% [markdown]
# Symptom: `torch.equal` returns `False`, and thousands of elements differ by up to `~1e-3`. Look at
# the two lines comparing each float16 result against the `float32` ground truth: which one is
# actually *closer* to the float32 answer, and why? Why can two exact algorithms differ in float16
# when they sum the same numbers in a different order?

# %% [markdown]
# ## 9 · Versions tested

# %%
print("Python", platform.python_version(), "|", platform.platform())
print("PyTorch", torch.__version__, "| CUDA runtime", torch.version.cuda)
if ON_GPU:
    print("GPU:", torch.cuda.get_device_name(0), "| compute capability", torch.cuda.get_device_capability(0))
    try:
        drv = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True,
        ).stdout.strip()
        print("NVIDIA driver", drv)
    except Exception:
        pass
if HAS_TRITON:
    print("Triton", triton.__version__)
try:
    import matplotlib
    print("matplotlib", matplotlib.__version__)
except ImportError:
    pass
