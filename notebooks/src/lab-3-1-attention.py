# %% [markdown]
# # Lab 3.1 · Attention
#
# **Goal:** compute scaled dot-product attention by hand on a 4-token sentence (printing every
# intermediate matrix), build single-head and multi-head causal self-attention in PyTorch and
# verify them against `F.scaled_dot_product_attention`, measure how naive attention time and memory
# grow with sequence length `T` (`128` to `4,096`), visualise one head's weights on an 8-token
# sentence (and export them as JSON for the Ch 3.1 explorer), and break attention three ways.
#
# **Runs on:** any laptop (CPU, plus the Apple GPU `mps` on Apple Silicon or an NVIDIA GPU `cuda`
# when present); also Kaggle or Colab. Install locally with `uv run --with torch --with matplotlib`.
#
# **Versions tested:** printed by the last cell.

# %%
import csv
import json
import math
import pathlib
import platform
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICES = ["cpu"]
if torch.cuda.is_available():
    DEVICES.append("cuda")
elif torch.backends.mps.is_available():
    DEVICES.append("mps")

print("PyTorch", torch.__version__, "| devices available:", DEVICES)


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def out_dir():
    for candidate in (pathlib.Path("data"), pathlib.Path("../data")):
        if candidate.is_dir():
            d = candidate / "lab-3-1-attention"
            d.mkdir(parents=True, exist_ok=True)
            return d
    return pathlib.Path(".")


# %% [markdown]
# ## 1 · Predict first
#
# Before running the cells below, write down your answers:
#
# 1. On a 4-token sequence with a causal mask, how many of the `4 × 4 = 16` entries in the
#    attention weight matrix are forced to `0`, and what must each row of weights sum to?
# 2. Take two random vectors `q` and `k` of length `d_k`, each entry drawn independently from a
#    standard normal distribution (mean `0`, variance `1`). As `d_k` grows from `2` to `512`, how
#    does the standard deviation of `q · k` change, and what happens to `softmax(q · k)` if you
#    leave out the `1 / √d_k` scaling?
# 3. When sequence length `T` doubles from `1,024` to `2,048` (and again to `4,096`), by roughly
#    what factor do you expect naive attention's score-matrix memory and runtime to grow?
# 4. If you accidentally leave out the causal mask while training a next-token predictor on random
#    tokens (`V = 16`, chance loss `log 16 ≈ 2.77`), will the training loss stay stuck near `2.77`
#    or drop suspiciously close to `0`?

# %% [markdown]
# ## 2 · By hand: a 4-token soft lookup, every intermediate matrix
#
# Start with the 4-token sentence `["the", "river", "near", "bank"]` and 2-D token vectors
# `X` (`[4, 2]`). Three `2 × 2` weight matrices turn `X` into queries `Q`, keys `K`, and values `V`.
# First we compute the attention output token by token in plain Python loops (so nothing is hidden
# inside a matrix multiply), then we run the matrix formula `softmax(Q Kᵀ / √d_k + mask) V` and
# check both against PyTorch's `F.scaled_dot_product_attention`.

# %%
TOKENS_4 = ["the", "river", "near", "bank"]

X = torch.tensor([
    [0.0, 1.0],   # "the"
    [2.0, 0.0],   # "river"
    [0.5, 1.0],   # "near"
    [1.0, 1.0],   # "bank"
], dtype=torch.float32)

W_q = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
W_k = torch.tensor([[1.0, 0.0], [0.0, 0.5]])
W_v = torch.tensor([[1.0, 0.0], [0.5, 1.0]])

Q = X @ W_q   # [4, 2]
K = X @ W_k   # [4, 2]
V = X @ W_v   # [4, 2]


def print_matrix(name, mat, row_labels, col_labels=None, fmt="{:7.4f}"):
    print(f"\n{name}  shape={tuple(mat.shape)}")
    if col_labels is not None:
        header = "         " + "".join(f"{c:>8s}" for c in col_labels)
        print(header)
    for label, row in zip(row_labels, mat):
        vals = " ".join(fmt.format(v.item()) for v in row)
        print(f"  {label:6s} {vals}")


print_matrix("X (input embeddings)", X, TOKENS_4, ["d0", "d1"], "{:7.2f}")
print_matrix("Q = X @ W_q", Q, TOKENS_4, ["q0", "q1"], "{:7.2f}")
print_matrix("K = X @ W_k", K, TOKENS_4, ["k0", "k1"], "{:7.2f}")
print_matrix("V = X @ W_v", V, TOKENS_4, ["v0", "v1"], "{:7.2f}")

# Step-by-step Python loops for causal scaled dot-product attention
T_4, d_k_4 = Q.shape
scale_4 = math.sqrt(d_k_4)
raw_scores_loop = torch.zeros(T_4, T_4)
scaled_scores_loop = torch.zeros(T_4, T_4)
weights_loop = torch.zeros(T_4, T_4)
out_loop = torch.zeros(T_4, V.shape[1])

for i in range(T_4):
    # Raw dot products q_i · k_j for all positions j
    for j in range(T_4):
        raw_scores_loop[i, j] = sum(Q[i, c].item() * K[j, c].item() for c in range(d_k_4))
        scaled_scores_loop[i, j] = raw_scores_loop[i, j] / scale_4

    # Causal softmax over j <= i (future positions j > i are masked to -inf -> weight 0)
    visible = [scaled_scores_loop[i, j].item() for j in range(i + 1)]
    m = max(visible)
    exps = [math.exp(s - m) for s in visible]
    denom = sum(exps)
    for j in range(i + 1):
        weights_loop[i, j] = exps[j] / denom

    # Weighted average of value vectors v_j
    for c in range(V.shape[1]):
        out_loop[i, c] = sum(weights_loop[i, j].item() * V[j, c].item() for j in range(i + 1))

print_matrix("Raw scores Q @ K.T", raw_scores_loop, TOKENS_4, TOKENS_4, "{:7.2f}")
print_matrix(f"Scaled scores (÷ √{d_k_4} = {scale_4:.4f})", scaled_scores_loop, TOKENS_4, TOKENS_4)
print_matrix("Causal weights = softmax(scaled + mask)", weights_loop, TOKENS_4, TOKENS_4)
print("Row sums:", [round(s, 4) for s in weights_loop.sum(dim=-1).tolist()])
print_matrix("Output = weights @ V", out_loop, TOKENS_4, ["o0", "o1"])

# Exact same computation in matrix form:
causal_mask_4 = torch.triu(torch.full((T_4, T_4), float("-inf")), diagonal=1)
scores_mat = (Q @ K.T) / math.sqrt(d_k_4) + causal_mask_4
weights_mat = torch.softmax(scores_mat, dim=-1)
out_mat = weights_mat @ V

# Verify against PyTorch's F.scaled_dot_product_attention:
out_sdpa = F.scaled_dot_product_attention(
    Q.unsqueeze(0), K.unsqueeze(0), V.unsqueeze(0), is_causal=True
).squeeze(0)

print(f"\nMax abs diff (loop vs matrix): {(out_loop - out_mat).abs().max().item():.2e}")
print(f"Max abs diff (matrix vs F.scaled_dot_product_attention): {(out_mat - out_sdpa).abs().max().item():.2e}")

# %% [markdown]
# Look closely at the last row (`"bank"`, position 3):
# - Its raw dot product with `"river"` (`[2.0, 1.0] · [2.0, 0.0] = 4.0`) is the largest of the four.
# - After dividing by `√2 = 1.4142` and running softmax, `"bank"` places **62.5 %** of its weight
#   on `"river"`, **21.6 %** on itself, **10.7 %** on `"near"`, and **5.3 %** on `"the"`.
# - Its output vector `[1.7064, 0.3754]` has shifted strongly toward `"river"`'s value `[2.0, 0.0]`,
#   away from its ambiguous starting vector `[1.0, 1.0]`.

# %% [markdown]
# ## 3 · Why divide by `√d_k`? Measuring dot-product variance
#
# When each entry of `q` and `k` has mean `0` and variance `1`, each product `q_i k_i` has variance
# `1`, so the sum of `d_k` independent products has variance `d_k` and standard deviation `√d_k`.
# Below we check that formula numerically across `d_k = 2` to `512` (2,000 random pairs per `d_k`)
# and record how unscaled scores push softmax into saturation.

# %%
D_K_SWEEP = [2, 8, 32, 64, 256, 512]
scaling_rows = []

print("  d_k |  √d_k  | std(q·k) | std(q·k/√d_k) | max_w(raw) | max_w(scaled)")
print("  ----+--------+----------+---------------+------------+--------------")
for d_k in D_K_SWEEP:
    torch.manual_seed(0)
    # 2,000 independent (q, k) pairs for variance check
    q_pairs = torch.randn(2000, d_k)
    k_pairs = torch.randn(2000, d_k)
    dots = (q_pairs * k_pairs).sum(dim=-1)
    std_raw = dots.std().item()
    std_scaled = (dots / math.sqrt(d_k)).std().item()

    # 100 random sequences of length T=16 (causal) to measure softmax sharpness on the last row
    q_seq = torch.randn(100, 16, d_k)
    k_seq = torch.randn(100, 16, d_k)
    raw_s = q_seq @ k_seq.transpose(-2, -1)
    mask_16 = torch.triu(torch.full((16, 16), float("-inf")), diagonal=1)
    w_raw = torch.softmax(raw_s + mask_16, dim=-1)
    w_scl = torch.softmax(raw_s / math.sqrt(d_k) + mask_16, dim=-1)
    max_w_raw = w_raw[:, -1, :].max(dim=-1).values.mean().item()
    max_w_scl = w_scl[:, -1, :].max(dim=-1).values.mean().item()

    row = {
        "d_k": d_k,
        "sqrt_d_k": round(math.sqrt(d_k), 4),
        "std_raw": round(std_raw, 4),
        "std_scaled": round(std_scaled, 4),
        "mean_max_weight_raw": round(max_w_raw, 4),
        "mean_max_weight_scaled": round(max_w_scl, 4),
    }
    scaling_rows.append(row)
    print(f"  {d_k:3d} | {math.sqrt(d_k):6.2f} | {std_raw:8.3f} | {std_scaled:13.3f} | {max_w_raw:10.4f} | {max_w_scl:13.4f}")

scaling_csv = out_dir() / "scaling-variance.csv"
with scaling_csv.open("w", newline="") as f:
    w = csv.DictWriter(
        f,
        fieldnames=["d_k", "sqrt_d_k", "std_raw", "std_scaled", "mean_max_weight_raw", "mean_max_weight_scaled"],
        lineterminator="\n",
    )
    w.writeheader()
    w.writerows(scaling_rows)
print("saved", scaling_csv)

# %% [markdown]
# ## 4 · Single-head and multi-head causal self-attention in PyTorch
#
# Now we package self-attention as an `nn.Module`. In **multi-head attention**, `d_model` is split
# evenly across `n_head` heads (`d_head = d_model // n_head`), each head computes its own
# `[B, T, d_head]` weighted average in parallel, and the heads are concatenated back to
# `[B, T, d_model]` and mixed by a final output projection `W_o`.
#
# Notice the shape trace:
# ```text
# x         : [B, T, d_model]
# Q, K, V   : [B, T, d_model]  -> reshape + transpose -> [B, n_head, T, d_head]
# scores    : [B, n_head, T, T]
# weights   : [B, n_head, T, T]
# head_out  : [B, n_head, T, d_head]
# concat    : [B, T, d_model]
# output    : [B, T, d_model]
# ```

# %%
class CausalMultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_head):
        super().__init__()
        assert d_model % n_head == 0, "d_model must be divisible by n_head"
        self.d_model = d_model
        self.n_head = n_head
        self.d_head = d_model // n_head
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

    def _split_heads(self, t):
        B, T, _ = t.shape
        return t.view(B, T, self.n_head, self.d_head).transpose(1, 2)  # [B, H, T, d_head]

    def forward(self, x, use_sdpa=False, return_weights=False):
        B, T, C = x.shape
        q = self._split_heads(self.w_q(x))
        k = self._split_heads(self.w_k(x))
        v = self._split_heads(self.w_v(x))

        if use_sdpa:
            head_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            weights = None
        else:
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)  # [B, H, T, T]
            mask = torch.triu(torch.full((T, T), float("-inf"), device=x.device, dtype=x.dtype), diagonal=1)
            weights = torch.softmax(scores + mask, dim=-1)               # [B, H, T, T]
            head_out = weights @ v                                       # [B, H, T, d_head]

        concat = head_out.transpose(1, 2).contiguous().view(B, T, C)     # [B, T, d_model]
        out = self.w_o(concat)
        if return_weights:
            return out, weights
        return out


torch.manual_seed(0)
B_t, T_t, d_model_t, n_head_t = 2, 16, 64, 4
mha = CausalMultiHeadAttention(d_model=d_model_t, n_head=n_head_t)
x_t = torch.randn(B_t, T_t, d_model_t)

with torch.no_grad():
    out_manual, w_manual = mha(x_t, use_sdpa=False, return_weights=True)
    out_pytorch = mha(x_t, use_sdpa=True)

n_params = sum(p.numel() for p in mha.parameters())
max_diff_mha = (out_manual - out_pytorch).abs().max().item()
print(f"Input shape:   {tuple(x_t.shape)}")
print(f"Weights shape: {tuple(w_manual.shape)}  (B, n_head, T, T)")
print(f"Output shape:  {tuple(out_manual.shape)}")
print(f"Parameters:    {n_params:,d}  (= 4 * {d_model_t}^2 + 4 * {d_model_t} = {4 * d_model_t**2 + 4 * d_model_t:,d})")
print(f"Max abs diff vs F.scaled_dot_product_attention: {max_diff_mha:.2e}")

# Also verify single-head (n_head = 1) has the exact same parameter count:
mha_1 = CausalMultiHeadAttention(d_model=d_model_t, n_head=1)
print(f"Single-head (n_head=1) parameters: {sum(p.numel() for p in mha_1.parameters()):,d}")

# %% [markdown]
# ## 5 · Measuring the `T²` wall: naive attention time and memory vs sequence length `T`
#
# In naive attention, `Q @ Kᵀ` materialises a `[B, n_head, T, T]` score matrix and softmax
# materialises a second `[B, n_head, T, T]` weight matrix of the same size. Doubling `T` quadruples
# both memory and compute.
#
# Below we measure `T = 128, 256, 512, 1024, 2048, 4096` with `B = 1, n_head = 4, d_head = 64`
# (`float32`, 4 bytes per value) on every available device. On GPU (`mps` / `cuda`) we measure the
# actual extra memory allocated during naive attention; on all devices we also record the exact
# size of one `[B, n_head, T, T]` `float32` matrix (`B × n_head × T² × 4` bytes, with
# `1 MB = 10⁶ bytes`).

# %%
T_VALUES = [128, 256, 512, 1024, 2048, 4096]
BENCH_B, BENCH_H, BENCH_D = 1, 4, 64

machine_name = (
    torch.cuda.get_device_name(0)
    if torch.cuda.is_available()
    else f"{platform.system()} {platform.machine()}"
)


def measure_naive_attention(T, device, warmup=5):
    repeats = 5 if T >= 2048 else 15
    torch.manual_seed(0)
    q = torch.randn(BENCH_B, BENCH_H, T, BENCH_D, device=device)
    k = torch.randn(BENCH_B, BENCH_H, T, BENCH_D, device=device)
    v = torch.randn(BENCH_B, BENCH_H, T, BENCH_D, device=device)
    mask = torch.triu(torch.full((T, T), float("-inf"), device=device), diagonal=1)
    scale = math.sqrt(BENCH_D)

    def run_once():
        scores = (q @ k.transpose(-2, -1)) / scale + mask
        weights = torch.softmax(scores, dim=-1)
        out = weights @ v
        return scores, weights, out

    # Warm-up
    for _ in range(warmup):
        s, w, o = run_once()
        del s, w, o
    sync(device)

    # Measure peak extra GPU memory while naive intermediates (scores, weights, out) are live
    measured_mb = None
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        s, w, o = run_once()
        sync(device)
        measured_mb = (torch.cuda.max_memory_allocated() - base) / 1e6
        del s, w, o
    elif device == "mps":
        sync(device)
        base = torch.mps.current_allocated_memory()
        s, w, o = run_once()
        sync(device)
        measured_mb = (torch.mps.current_allocated_memory() - base) / 1e6
        del s, w, o
    sync(device)

    times_ms = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        s, w, o = run_once()
        sync(device)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        del s, w, o
    times_ms.sort()
    med_ms = times_ms[len(times_ms) // 2]

    # Exact size of one [B, H, T, T] float32 matrix (scores) and two matrices (scores + weights)
    one_mat_mb = (BENCH_B * BENCH_H * T * T * 4) / 1e6
    two_mat_mb = 2.0 * one_mat_mb
    return med_ms, one_mat_mb, two_mat_mb, measured_mb


scaling_time_rows = []
print(f"Benchmark: B={BENCH_B}, n_head={BENCH_H}, d_head={BENCH_D}, float32 ({machine_name})")
print("  device |    T |  med_ms | 1_mat_MB | 2_mat_MB | gpu_alloc_MB")
print("  -------+------+---------+----------+----------+-------------")
for dev in DEVICES:
    for T in T_VALUES:
        med_ms, one_mb, two_mb, gpu_mb = measure_naive_attention(T, dev)
        row = {
            "machine": machine_name,
            "device": dev,
            "T": T,
            "B": BENCH_B,
            "n_head": BENCH_H,
            "d_head": BENCH_D,
            "ms": round(med_ms, 3),
            "one_matrix_mb": round(one_mb, 3),
            "two_matrices_mb": round(two_mb, 3),
            "gpu_alloc_mb": "" if gpu_mb is None else round(gpu_mb, 3),
        }
        scaling_time_rows.append(row)
        gpu_str = f"{gpu_mb:12.2f}" if gpu_mb is not None else "         n/a"
        print(f"  {dev:6s} | {T:4d} | {med_ms:7.2f} | {one_mb:8.2f} | {two_mb:8.2f} | {gpu_str}")

scaling_time_csv = out_dir() / "attention-scaling.csv"
with scaling_time_csv.open("w", newline="") as f:
    w = csv.DictWriter(
        f,
        fieldnames=["machine", "device", "T", "B", "n_head", "d_head", "ms", "one_matrix_mb", "two_matrices_mb", "gpu_alloc_mb"],
        lineterminator="\n",
    )
    w.writeheader()
    w.writerows(scaling_time_rows)
print("saved", scaling_time_csv)

# Print exact float16 attention-matrix bytes for Ch 3.1's back-of-envelope table (1 MB = 10^6 B, 1 GB = 10^9 B):
print("\nExact float16 (2 bytes/element) single-head T×T matrix size:")
for T_ref in (1024, 8192):
    elems = T_ref * T_ref
    bytes_1 = elems * 2
    print(f"  T={T_ref:5,d}: {elems:11,d} entries × 2 B = {bytes_1:12,d} B ({bytes_1/1e6:6.2f} MB per head)")

# %%
try:
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4))
    for dev in DEVICES:
        sub = [r for r in scaling_time_rows if r["device"] == dev]
        ts = [r["T"] for r in sub]
        ms = [r["ms"] for r in sub]
        ax1.plot(ts, ms, marker="o", label=dev)
    ax1.set_xscale("log", base=2); ax1.set_yscale("log")
    ax1.set_xticks(T_VALUES); ax1.set_xticklabels([str(t) for t in T_VALUES])
    ax1.set_xlabel("sequence length T"); ax1.set_ylabel("median time (ms)")
    ax1.set_title("Naive attention runtime vs T (log-log)")
    ax1.legend()

    cpu_sub = [r for r in scaling_time_rows if r["device"] == "cpu"]
    ts = [r["T"] for r in cpu_sub]
    two_mbs = [r["two_matrices_mb"] for r in cpu_sub]
    ax2.plot(ts, two_mbs, marker="o", label="scores + weights (exact 2×T²)")
    gpu_devs = [d for d in DEVICES if d != "cpu"]
    if gpu_devs:
        g_sub = [r for r in scaling_time_rows if r["device"] == gpu_devs[0]]
        ax2.plot(ts, [r["gpu_alloc_mb"] for r in g_sub], marker="s", linestyle="--", label=f"measured {gpu_devs[0]} alloc")
    ax2.set_xscale("log", base=2); ax2.set_yscale("log")
    ax2.set_xticks(T_VALUES); ax2.set_xticklabels([str(t) for t in T_VALUES])
    ax2.set_xlabel("sequence length T"); ax2.set_ylabel("memory (MB)")
    ax2.set_title("Naive attention matrix memory vs T")
    ax2.legend()
    plt.tight_layout(); plt.show()
except ImportError:
    print("matplotlib not installed: skip the plot")

# %% [markdown]
# ## 6 · Visualising one attention head on an 8-token sentence (and exporting JSON)
#
# To see what an attention matrix looks like on a full sentence, we build a 4-dimensional head
# (`d_k = 4`, so `√d_k = 2.0` exactly) on the 8-token sentence:
# `["The", "river", "rose", "and", "flooded", "the", "muddy", "bank"]`.
#
# Its four dimensions correspond loosely to `[water, subject/noun, action/verb, function/modifier]`.
# We compute both the **causal** and **unmasked** attention matrices, plot the causal heatmap, and
# save the tokens, `Q`, `K`, raw dot-product scores `Q Kᵀ`, and weights to
# `data/lab-3-1-attention/attention-weights.json` for Ch 3.1's interactive explorer.

# %%
SENTENCE_8 = ["The", "river", "rose", "and", "flooded", "the", "muddy", "bank"]
D_K_8 = 4
SCALE_8 = math.sqrt(D_K_8)  # 2.0 exactly

# Dimensions: [water, noun/subject, verb/action, function/modifier]
Q_8 = torch.tensor([
    [0.0, 1.6, 0.0, 0.8],  # "The"     -> looks for a noun
    [1.2, 0.8, 1.4, 0.0],  # "river"   -> attends to itself / water-verbs
    [1.0, 1.8, 0.4, 0.0],  # "rose"    -> verb looks back for its subject
    [0.2, 0.2, 1.6, 0.4],  # "and"     -> links actions
    [1.4, 1.4, 0.8, 0.0],  # "flooded" -> looks for subject + water
    [0.0, 1.8, 0.0, 0.6],  # "the"     -> determiner looks for a noun
    [1.2, 1.4, 0.2, 0.4],  # "muddy"   -> adjective looks for water/noun
    [2.2, 0.4, 0.4, 0.2],  # "bank"    -> resolves meaning from water cues
], dtype=torch.float32)

K_8 = torch.tensor([
    [0.0, 0.2, 0.0, 1.0],  # "The"
    [2.4, 2.0, 0.2, 0.0],  # "river"   (strong water + subject noun)
    [0.6, 0.2, 2.0, 0.0],  # "rose"    (action verb)
    [0.0, 0.0, 0.3, 1.0],  # "and"     (connector)
    [2.0, 0.2, 2.2, 0.0],  # "flooded" (water + action verb)
    [0.0, 0.2, 0.0, 1.0],  # "the"
    [1.4, 0.4, 0.2, 1.2],  # "muddy"   (water modifier)
    [1.2, 2.2, 0.0, 0.2],  # "bank"    (noun + mild water)
], dtype=torch.float32)

scores_8_raw = Q_8 @ K_8.T
mask_8 = torch.triu(torch.full((8, 8), float("-inf")), diagonal=1)
weights_8_causal = torch.softmax(scores_8_raw / SCALE_8 + mask_8, dim=-1)
weights_8_unmasked = torch.softmax(scores_8_raw / SCALE_8, dim=-1)

print_matrix("8-token causal attention weights (scale = √4 = 2.0)", weights_8_causal, SENTENCE_8, SENTENCE_8)
print("\nSelected highlights:")
print(f'  "rose"    -> "river":   {weights_8_causal[2, 1].item():.4f}')
print(f'  "flooded" -> "river":   {weights_8_causal[4, 1].item():.4f}')
print(f'  "bank"    -> "river":   {weights_8_causal[7, 1].item():.4f}, "flooded": {weights_8_causal[7, 4].item():.4f}, "muddy": {weights_8_causal[7, 6].item():.4f}, "bank": {weights_8_causal[7, 7].item():.4f}')
print(f'  "the" (pos 5) -> "bank" (pos 7): causal={weights_8_causal[5, 7].item():.4f}, unmasked={weights_8_unmasked[5, 7].item():.4f}')

explorer_payload = {
    "tokens": SENTENCE_8,
    "d_k": D_K_8,
    "default_scale": SCALE_8,
    "dimensions": ["water", "noun/subject", "verb/action", "function/modifier"],
    "Q": [[round(v, 4) for v in row] for row in Q_8.tolist()],
    "K": [[round(v, 4) for v in row] for row in K_8.tolist()],
    "scores_raw": [[round(v, 4) for v in row] for row in scores_8_raw.tolist()],
    "weights_causal": [[round(v, 4) for v in row] for row in weights_8_causal.tolist()],
    "weights_unmasked": [[round(v, 4) for v in row] for row in weights_8_unmasked.tolist()],
}
weights_json = out_dir() / "attention-weights.json"
weights_json.write_text(json.dumps(explorer_payload, indent=2) + "\n")
print("saved", weights_json)

# %%
try:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(weights_8_causal.numpy(), vmin=0.0, vmax=1.0, cmap="Blues")
    ax.set_xticks(range(8)); ax.set_xticklabels(SENTENCE_8, rotation=35, ha="right")
    ax.set_yticks(range(8)); ax.set_yticklabels(SENTENCE_8)
    ax.set_xlabel("key position (attended to)")
    ax.set_ylabel("query position (attending from)")
    ax.set_title("Causal attention weights (d_k = 4, scale = 2.0)")
    for i in range(8):
        for j in range(8):
            val = weights_8_causal[i, j].item()
            if j <= i:
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        color="white" if val > 0.5 else "black", fontsize=8)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout(); plt.show()
except ImportError:
    print("matplotlib not installed: skip the plot")

# %% [markdown]
# ## 7 · Checkpoint
#
# Compare your outputs against the book's reference run (the last digit can differ across PyTorch
# versions and hardware; benchmark times depend on your machine):
#
# - **4-token worked example (`["the", "river", "near", "bank"]`):**
#   - `"bank"` weights: `[0.0526, 0.6246, 0.1066, 0.2162]` (row sums all `1.0`)
#   - `"bank"` output vector: `[1.7064, 0.3754]`
#   - Max abs difference vs `F.scaled_dot_product_attention`: `1.19e-07`
# - **Variance scaling (`seed = 0`, 2,000 random pairs per `d_k`):**
#
# ```text
#   d_k |  √d_k  | std(q·k) | std(q·k/√d_k) | max_w(raw) | max_w(scaled)
#     2 |   1.41 |    1.355 |         0.958 |     0.2864 |        0.2117
#    64 |   8.00 |    8.048 |         1.006 |     0.8532 |        0.2503
#   512 |  22.63 |   22.707 |         1.004 |     0.9485 |        0.2607
# ```
#
# - **Multi-head attention (`d_model = 64, n_head = 4`):** `16,640` parameters (same as `n_head = 1`),
#   matching `F.scaled_dot_product_attention` with max abs diff `1.34e-07`.
# - **`T²` scaling (`B = 1, n_head = 4, d_head = 64, float32`):** every doubling of `T` from `128`
#   to `4,096` multiplies score-matrix memory by `4×` (one matrix: `0.26 → 1.05 → 4.19 → 16.78 →
#   67.11 → 268.44 MB`; two matrices: `0.52` to `536.87 MB`), and runtime grows roughly `4×` per
#   doubling once `T` is large enough to saturate the processor.
# - **8-token sentence (`["The", "river", "rose", "and", "flooded", "the", "muddy", "bank"]`):**
#   `"bank"` attends `0.3979` to `"river"` and `0.2667` to `"flooded"`; `"the"` (pos 5) puts `0.0000`
#   on `"bank"` with the causal mask and `0.3377` without it.

# %% [markdown]
# ## 8 · Explore
#
# Change one knob at a time and write one sentence on what changed and why.
#
# | Knob | Try | Question |
# | --- | --- | --- |
# | `d_k` | run Section 3's loop with `d_k = 1024` and `2048` | How close does `mean_max_weight_raw` get to `1.0`, and does `std(q·k / √d_k)` still stay near `1.0`? |
# | `n_head` | instantiate `CausalMultiHeadAttention(d_model=64, n_head=h)` for `h = 1, 2, 4, 8, 16` | Does total parameter count change? How does the shape of `weights` (`[B, n_head, T, T]`) change, and what does that mean for memory? |
# | `T` | add `T = 8192` on CPU or GPU (watch memory: one `[1, 4, 8192, 8192]` float32 matrix is `1.07 GB`!) | Does runtime still quadruple from `4,096` to `8,192`, or do you hit memory bandwidth / out-of-memory limits first? |
# | causal mask | set `is_causal=False` in Section 2's 4-token example | Which token's output vector changes the most when earlier tokens can look ahead to `"river"` and `"bank"`? |

# %%
# your experiments here

# %% [markdown]
# ## 9 · Failure playground
#
# Three attention implementations below are broken in the three ways attention code most often
# fails. For each: run it, read the symptom, find the cause, and fix it. Hints are in Review 3.1;
# answers are not.

# %% [markdown]
# ### 9a · Missing causal mask: loss collapses suspiciously fast
#
# A colleague builds a tiny next-token language model on **uniformly random token sequences**
# (`V = 16`, `T = 12`, freshly sampled each batch). Because each next token is an independent
# random draw from 16 choices, no honest causal model can beat `log 16 = 2.7726` (accuracy `6.25 %`).
# Watch what happens with the causal mask on, and then with it accidentally omitted.

# %%
V_FP, T_FP, D_FP = 16, 12, 32


class TinyAttnLM(nn.Module):
    def __init__(self, vocab, max_t, d, causal=True):
        super().__init__()
        self.causal = causal
        self.tok = nn.Embedding(vocab, d)
        # Position embedding so each slot knows its index (Ch 3.2 teaches position embeddings in full)
        self.pos = nn.Embedding(max_t, d)
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.head = nn.Linear(d, vocab)

    def forward(self, idx):
        B, T = idx.shape
        h = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        q, k, v = self.wq(h), self.wk(h), self.wv(h)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
        if self.causal:
            mask = torch.triu(torch.full((T, T), float("-inf"), device=idx.device), diagonal=1)
            scores = scores + mask
        weights = torch.softmax(scores, dim=-1)
        return self.head(weights @ v)


print(f"Chance baseline on uniform random tokens (V={V_FP}): log({V_FP}) = {math.log(V_FP):.4f}, acc = {100/V_FP:.2f}%")
for causal_flag, label in [(True, "with causal mask"), (False, "NO causal mask (broken)")]:
    torch.manual_seed(7)
    gen = torch.Generator().manual_seed(123)
    model_a = TinyAttnLM(V_FP, T_FP, D_FP, causal=causal_flag)
    opt_a = torch.optim.Adam(model_a.parameters(), lr=0.02)
    print(f"\n9a · {label}:")
    for step in range(201):
        # Fresh random sequences every step: impossible to predict honestly!
        seqs = torch.randint(0, V_FP, (64, T_FP + 1), generator=gen)
        x_in, y_tgt = seqs[:, :-1], seqs[:, 1:]
        logits = model_a(x_in)
        # Score positions 0..T-2 (where y_tgt[t] = x_in[t+1] is inside x_in)
        loss_a = F.cross_entropy(logits[:, :-1, :].reshape(-1, V_FP), y_tgt[:, :-1].reshape(-1))
        if step in (0, 50, 100, 200):
            acc_a = (logits[:, :-1, :].argmax(dim=-1) == y_tgt[:, :-1]).float().mean().item()
            print(f"  step {step:3d}  loss {loss_a.item():.4f}  acc {acc_a * 100:5.1f}%")
        if step < 200:
            opt_a.zero_grad()
            loss_a.backward()
            opt_a.step()

# %% [markdown]
# Symptom: on completely random, unpredictable tokens, the unmasked model's loss plunges far below
# `log 16 = 2.7726` — straight toward `0.00`, with near-`100 %` accuracy — even on brand-new random
# batches it has never seen before. Where did it get the answer from, and what will happen the
# moment you try to generate text one token at a time?

# %% [markdown]
# ### 9b · Missing `√d_k` scaling at large `d_k`: softmax saturates and gradients turn erratic
#
# A colleague forgets to divide `Q @ Kᵀ` by `√d_k` with `d_k = 512` and `T = 16`. Compare the
# largest attention weight and the gradient norm reaching the query vector `q` with and without
# scaling.

# %%
T_B, D_B = 16, 512
mask_b = torch.triu(torch.full((T_B, T_B), float("-inf")), diagonal=1)

print(f"9b · Comparing scaled vs unscaled attention at d_k={D_B}, T={T_B}:")
for use_scale, label in [(True, "scaled (÷ √d_k)"), (False, "UNSCALED (broken)")]:
    torch.manual_seed(42)
    q_b = torch.randn(T_B, D_B, requires_grad=True)
    k_b = torch.randn(T_B, D_B)
    v_b = torch.randn(T_B, D_B)
    scores_b = q_b @ k_b.T
    if use_scale:
        scores_b = scores_b / math.sqrt(D_B)
    w_b = torch.softmax(scores_b + mask_b, dim=-1)
    out_b = w_b @ v_b
    loss_b = (out_b[-1] ** 2).mean()
    loss_b.backward()

    mean_max_w = w_b[1:].max(dim=-1).values.mean().item()
    last_max_w = w_b[-1].max().item()
    grad_norm_q = q_b.grad[-1].norm().item()
    print(f"  {label:20s}  mean_max_w={mean_max_w:.6f}  last_row_max_w={last_max_w:.6f}  ||dL/dq_last||={grad_norm_q:.3e}")

# %% [markdown]
# Symptom: without `1 / √d_k`, the attention weights collapse onto a single position (`max_w`
# approaches `1.000000`) and the gradient norm `||∂L/∂q||` can shrink by many orders of magnitude.
# This run uses ONE seed (42). Change the seed and the unscaled gradient changes a lot: over 500
# seeds at `d_k = 512` it was often tiny but sometimes larger than the scaled one. Why does a
# near-one-hot softmax kill the gradient flowing back into `Q` and `K` for that row? (Hint: connect
# this to temperature `T → 0` in Ch 2.3 and flat tails in Ch 1.1.) Try a loop over seeds to see the spread.

# %% [markdown]
# ### 9c · Causal mask applied *after* softmax (zeros instead of `−∞`)
#
# Instead of adding `−∞` to future scores before softmax, a colleague runs softmax first and then
# zeroes out the upper triangle with `weights.tril()`.

# %%
scores_c = (Q @ K.T) / math.sqrt(d_k_4)
weights_c_bad = torch.softmax(scores_c, dim=-1).tril()
row_sums_c = weights_c_bad.sum(dim=-1)

print_matrix("9c · Broken weights (softmax first, then zero upper triangle)", weights_c_bad, TOKENS_4, TOKENS_4)
print("Row sums (should all be 1.0000):", [round(s, 4) for s in row_sums_c.tolist()])
out_c_bad = weights_c_bad @ V
print_matrix("9c · Broken output = broken_weights @ V", out_c_bad, TOKENS_4, ["o0", "o1"])
print(f"Max abs diff vs true causal output: {(out_c_bad - out_mat).abs().max().item():.4f}")

# %% [markdown]
# Symptom: the upper triangle is zero, so no future *value* vector `v_j` is added directly — yet
# rows `0`, `1`, and `2` no longer sum to `1` (row 0 drops far below `1.0`). Even if you divided
# each row by its sum afterwards to renormalise, wait: *would* renormalising after zeroing give the
# same answer as adding `−∞` before softmax, or why does `−∞` before softmax also prevent future
# scores from leaking into the denominator? Check both algebraically!

# %%
print(
    "Versions tested:",
    f"Python {platform.python_version()},",
    f"PyTorch {torch.__version__},",
    end=" ",
)
try:
    import matplotlib
    print(f"matplotlib {matplotlib.__version__},", end=" ")
except ImportError:
    pass
print(f"{platform.system()} {platform.machine()} ({', '.join(DEVICES)})")
