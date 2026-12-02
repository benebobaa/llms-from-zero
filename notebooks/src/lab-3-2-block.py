# %% [markdown]
# # Lab 3.2 · The Transformer Block
#
# **Goal:** build a pre-norm GPT-2 Transformer block in PyTorch from `nn.Linear` pieces (no
# `nn.Transformer`), verify LayerNorm by hand on a 4-number vector, measure how layer-1 gradients
# behave from 2 to 32 blocks with and without residual connections and LayerNorm, test order
# blindness and 2-D rotary position embeddings (RoPE), verify GPT-2 small's exact parameter count
# (`124,439,808`), and diagnose three deliberate block failures.
#
# **Runs on:** any laptop (CPU, plus Apple `mps` or NVIDIA `cuda` when present); also Kaggle or
# Colab. Install locally with `uv run --with torch --with matplotlib`.
#
# **Versions tested:** printed by the last cell.

# %%
import csv
import math
import pathlib
import platform

import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICES = ["cpu"]
if torch.cuda.is_available():
    DEVICES.append("cuda")
elif torch.backends.mps.is_available():
    DEVICES.append("mps")

print("PyTorch", torch.__version__, "| devices available:", DEVICES)


def out_dir():
    for candidate in (pathlib.Path("data"), pathlib.Path("../data")):
        if candidate.is_dir():
            d = candidate / "lab-3-2-block"
            d.mkdir(parents=True, exist_ok=True)
            return d
    return pathlib.Path(".")


# %% [markdown]
# ## 1 · Predict first
#
# Before running the cells below, write down your answers:
#
# 1. Take the 4-number vector `x = [3, 9, 11, 17]`. Compute its mean `μ`, population variance `σ²`,
#    standard deviation `σ`, and normalized values `(x − μ) / σ` by hand. What happens to the
#    normalized output if you multiply every entry by 10 (`[30, 90, 110, 170]`) or add 100
#    (`[103, 109, 111, 117]`)?
# 2. Stack `L = 2, 8, 32` Transformer blocks (`d_model = 64`, `n_head = 4`) and run one backward
#    pass from a next-token cross-entropy loss. Predict how layer 1's gradient norm will behave as
#    `L` grows to 32 in four cases: (a) residuals + LayerNorm, (b) residuals removed, (c) LayerNorm
#    removed, and (d) both removed.
# 3. Pass the two 3-token sequences `"dog bites man"` and `"man bites dog"` through a Transformer
#    block with **no** position embeddings and no causal mask. How will the output vector of `"bites"`
#    (and of `"dog"` and `"man"`) compare between the two sentences?
# 4. In one GPT-2 small block (`d_model = 768`, `n_head = 12`, MLP width `4 × d_model = 3,072`),
#    which sublayer holds more parameters — multi-head attention or the two-layer MLP — and roughly
#    what fraction of the block does each take?

# %% [markdown]
# ## 2 · LayerNorm by hand vs `nn.LayerNorm`
#
# LayerNorm normalises **each token's feature vector independently** across its last dimension
# (`dim = -1`): subtract the mean across features, divide by `sqrt(var + eps)` (using the population
# variance `unbiased=False`), then apply a learnable per-feature scale `gamma` (init `1`) and shift
# `beta` (init `0`).

# %%
def layer_norm_by_hand(x, gamma, beta, eps=1e-5):
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, unbiased=False, keepdim=True)
    x_hat = (x - mean) / torch.sqrt(var + eps)
    return gamma * x_hat + beta


x_vec = torch.tensor([3.0, 9.0, 11.0, 17.0])
gamma_1 = torch.ones(4)
beta_0 = torch.zeros(4)

mu = x_vec.mean().item()
var = x_vec.var(unbiased=False).item()
std_eps = math.sqrt(var + 1e-5)
y_hand = layer_norm_by_hand(x_vec, gamma_1, beta_0, eps=1e-5)

ln_torch = nn.LayerNorm(4, eps=1e-5)
with torch.no_grad():
    y_torch = ln_torch(x_vec)

print(f"x        = {x_vec.tolist()}")
print(f"mean     = {mu:.4f},  var = {var:.4f},  sqrt(var + 1e-5) = {std_eps:.6f}")
print(f"by hand  = {[round(v, 6) for v in y_hand.tolist()]}")
print(f"PyTorch  = {[round(v, 6) for v in y_torch.tolist()]}")
print(f"max abs diff (hand vs nn.LayerNorm): {(y_hand - y_torch).abs().max().item():.2e}")
print(f"output mean = {y_hand.mean().item():+.6f},  output var = {y_hand.var(unbiased=False).item():.6f}")

# Scale and shift invariance: 10*x and x + 100 map to the same normalized vector
y_scaled = ln_torch(10.0 * x_vec)
y_shifted = ln_torch(x_vec + 100.0)
print(f"max diff on 10*x    : {(y_scaled - y_torch).abs().max().item():.2e}")
print(f"max diff on x + 100 : {(y_shifted - y_torch).abs().max().item():.2e}")

# Learnable gamma and beta restore any per-feature scale and offset the layer needs
gamma_custom = torch.tensor([2.0, 0.5, 1.0, 1.5])
beta_custom = torch.tensor([0.0, 1.0, -0.5, 0.25])
y_affine = layer_norm_by_hand(x_vec, gamma_custom, beta_custom, eps=1e-5)
print(f"with gamma={gamma_custom.tolist()}, beta={beta_custom.tolist()}:")
print(f"  output = {[round(v, 4) for v in y_affine.tolist()]}")

# %% [markdown]
# ## 3 · Build the Transformer block from `nn.Linear` pieces
#
# A pre-norm GPT-2 block runs two sublayers around an unobstructed **residual stream**:
#
# ```text
# x = x + MultiHeadAttention(LayerNorm(x))
# x = x + MLP(LayerNorm(x))
# ```
#
# We build every piece from `nn.Linear` and `nn.LayerNorm` — no `nn.Transformer` or
# `nn.MultiheadAttention` — and trace the tensor shape at every step.

# %%
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_head, causal=True):
        super().__init__()
        assert d_model % n_head == 0, "d_model must be divisible by n_head"
        self.d_model = d_model
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.causal = causal
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

    def forward(self, x, trace=False):
        B, T, C = x.shape
        q = self.w_q(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # [B, H, T, d_h]
        k = self.w_k(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.w_v(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)            # [B, H, T, T]
        if self.causal:
            mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask, float("-inf"))
        weights = F.softmax(scores, dim=-1)                                      # [B, H, T, T]
        out = weights @ v                                                        # [B, H, T, d_h]
        concat = out.transpose(1, 2).contiguous().view(B, T, C)                  # [B, T, C]
        proj = self.w_o(concat)                                                  # [B, T, C]
        if trace:
            print(f"    attn: Q/K/V {tuple(q.shape)} -> scores {tuple(scores.shape)} -> "
                  f"concat {tuple(concat.shape)} -> proj {tuple(proj.shape)}")
        return proj


class FeedForward(nn.Module):
    def __init__(self, d_model, expansion=4):
        super().__init__()
        self.fc1 = nn.Linear(d_model, expansion * d_model)
        self.fc2 = nn.Linear(expansion * d_model, d_model)

    def forward(self, x, trace=False):
        h = self.fc1(x)
        h_act = F.gelu(h)
        out = self.fc2(h_act)
        if trace:
            print(f"    mlp : fc1 {tuple(h.shape)} -> GELU {tuple(h_act.shape)} -> fc2 {tuple(out.shape)}")
        return out


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_head, causal=True, use_residual=True, norm_mode="pre"):
        super().__init__()
        self.use_residual = use_residual
        self.norm_mode = norm_mode
        self.ln1 = nn.LayerNorm(d_model) if norm_mode != "none" else nn.Identity()
        self.attn = MultiHeadAttention(d_model, n_head, causal=causal)
        self.ln2 = nn.LayerNorm(d_model) if norm_mode != "none" else nn.Identity()
        self.mlp = FeedForward(d_model, expansion=4)

    def forward(self, x, trace=False):
        if trace:
            print(f"  input x            : {tuple(x.shape)}")
        if self.norm_mode == "pre":
            h1 = self.ln1(x)
            a = self.attn(h1, trace=trace)
            x = x + a if self.use_residual else a
            if trace:
                print(f"  after attn + res   : {tuple(x.shape)}")
            h2 = self.ln2(x)
            m = self.mlp(h2, trace=trace)
            x = x + m if self.use_residual else m
            if trace:
                print(f"  after mlp + res    : {tuple(x.shape)}")
        elif self.norm_mode == "post":
            a = self.attn(x, trace=trace)
            x = self.ln1(x + a if self.use_residual else a)
            m = self.mlp(x, trace=trace)
            x = self.ln2(x + m if self.use_residual else m)
        else:
            a = self.attn(x, trace=trace)
            x = x + a if self.use_residual else a
            m = self.mlp(x, trace=trace)
            x = x + m if self.use_residual else m
        return x


def count_params(module):
    return sum(p.numel() for p in module.parameters())


torch.manual_seed(0)
demo_block = TransformerBlock(d_model=64, n_head=4, causal=True)
x_demo = torch.randn(2, 8, 64)
print("Shape trace through one TransformerBlock (B=2, T=8, d_model=64, n_head=4):")
y_demo = demo_block(x_demo, trace=True)
print(f"Output shape matches input shape: {tuple(y_demo.shape) == tuple(x_demo.shape)}")
print(f"Parameters in this d_model=64 block: {count_params(demo_block):,d}")
print(f"  formula 12*d^2 + 13*d = {12 * 64**2 + 13 * 64:,d}")

# %% [markdown]
# ## 4 · Residual connections as a gradient highway: gradient norm vs depth
#
# Stack `L = 2, 4, 8, 16, 32` blocks (`d_model = 64`, `n_head = 4`, batch `4`, sequence length `16`),
# predict next tokens over a 100-token toy vocabulary with cross-entropy, and run one backward pass.
# We measure four ablations:
#
# 1. **`res_and_ln`**: the real pre-norm Transformer block (residual + LayerNorm).
# 2. **`no_res_with_ln`**: residual connections removed, LayerNorm kept.
# 3. **`res_no_ln`**: residuals kept, LayerNorm removed.
# 4. **`no_res_no_ln`**: neither residuals nor LayerNorm.
#
# For each depth and ablation we record the final activation standard deviation `act_std`, the
# gradient norm reaching the stack input `||dL/dx||`, layer 1's attention query weight gradient
# `||dL/dW_q0||`, layer 1's total parameter gradient norm `||dL/dblock_0||`, and the last layer's
# total parameter gradient norm `||dL/dblock_L||`.

# %%
DEPTHS = [2, 4, 8, 16, 32]
VARIANTS = [
    ("res_and_ln",     True,  "pre"),
    ("no_res_with_ln", False, "pre"),
    ("res_no_ln",      True,  "none"),
    ("no_res_no_ln",   False, "none"),
]


def measure_stack(depth, use_residual, norm_mode, d_model=64, n_head=4, vocab_size=100, seed=0):
    torch.manual_seed(seed)
    blocks = nn.ModuleList([
        TransformerBlock(d_model, n_head, causal=True, use_residual=use_residual, norm_mode=norm_mode)
        for _ in range(depth)
    ])
    # NOTE: the final LayerNorm (ln_f) exists only for "pre". The two "no LayerNorm" variants
    # (norm_mode="none") therefore also lose ln_f, not only the per-block LayerNorms. A rerun with
    # ln_f kept shrinks res_no_ln's layer-1 gradient growth at depth 32 from about 76x to about 3x.
    ln_f = nn.LayerNorm(d_model) if norm_mode == "pre" else nn.Identity()
    head = nn.Linear(d_model, vocab_size, bias=False)

    x = torch.randn(4, 16, d_model, requires_grad=True)
    targets = torch.randint(0, vocab_size, (4, 16))

    h = x
    for blk in blocks:
        h = blk(h)
    act_std = h.std().item()

    logits = head(ln_f(h))
    loss = F.cross_entropy(logits.view(-1, vocab_size), targets.view(-1))
    loss.backward()

    grad_input = x.grad.norm().item()
    grad_wq0 = blocks[0].attn.w_q.weight.grad.norm().item()
    grad_block0 = math.sqrt(sum(p.grad.pow(2).sum().item() for p in blocks[0].parameters()))
    grad_blockL = math.sqrt(sum(p.grad.pow(2).sum().item() for p in blocks[-1].parameters()))
    return {
        "variant": "",
        "depth": depth,
        "act_std": act_std,
        "grad_input": grad_input,
        "grad_wq0": grad_wq0,
        "grad_block0": grad_block0,
        "grad_blockL": grad_blockL,
    }


grad_rows = []
print(f"{'variant':15s} {'L':>3s} {'act_std':>10s} {'||dx||':>10s} {'||dw_q0||':>10s} {'||gb0||':>10s} {'||gbL||':>10s}")
print("-" * 74)
for name, use_res, norm_mode in VARIANTS:
    for L in DEPTHS:
        row = measure_stack(L, use_res, norm_mode)
        row["variant"] = name
        grad_rows.append(row)
        print(
            f"{name:15s} {L:3d} {row['act_std']:10.3e} {row['grad_input']:10.3e} "
            f"{row['grad_wq0']:10.3e} {row['grad_block0']:10.3e} {row['grad_blockL']:10.3e}"
        )

grad_csv = out_dir() / "grad-vs-depth.csv"
with grad_csv.open("w", newline="") as f:
    w = csv.DictWriter(
        f,
        fieldnames=["variant", "depth", "act_std", "grad_input", "grad_wq0", "grad_block0", "grad_blockL"],
        lineterminator="\n",
    )
    w.writeheader()
    for r in grad_rows:
        w.writerow({
            "variant": r["variant"],
            "depth": r["depth"],
            "act_std": f"{r['act_std']:.6e}",
            "grad_input": f"{r['grad_input']:.6e}",
            "grad_wq0": f"{r['grad_wq0']:.6e}",
            "grad_block0": f"{r['grad_block0']:.6e}",
            "grad_blockL": f"{r['grad_blockL']:.6e}",
        })
print("\nsaved", grad_csv)

# %%
try:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    metrics = [
        ("grad_wq0", "Layer-1 attention ||dL/dW_q0||", True),
        ("grad_input", "Input ||dL/dx||", True),
        ("act_std", "Final activation std", True),
    ]
    for ax, (key, title, logy) in zip(axes, metrics):
        for name, _, _ in VARIANTS:
            sub = [r for r in grad_rows if r["variant"] == name]
            xs = [r["depth"] for r in sub]
            # Floor literal 0.0 at 1e-24 for log plotting only (labeled on axis)
            ys = [max(r[key], 1e-24) if logy else r[key] for r in sub]
            ax.plot(xs, ys, marker="o", label=name)
        ax.set_xscale("log", base=2)
        ax.set_xticks(DEPTHS)
        ax.set_xticklabels([str(d) for d in DEPTHS])
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel("depth (number of blocks)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    plt.show()
except ImportError:
    print("matplotlib not installed: skip the plot")

# %% [markdown]
# ## 5 · Position information: permutation test, learned embeddings and 2-D RoPE
#
# ### 5a · Permutation test (with and without position embeddings)
#
# Without position embeddings, an unmasked Transformer block treats its input sequence as an
# unordered set: permuting the input tokens permutes the output vectors identically. Adding learned
# position embeddings breaks that symmetry immediately. Even with a **causal** mask enabled, a
# single block without position embeddings still produces the exact same output at the final token
# `"."` for `"dog bites man ."` and `"man bites dog ."`, because both prefixes contain the same set
# of earlier tokens.

# %%
torch.manual_seed(7)
VOCAB = {"dog": 0, "bites": 1, "man": 2, ".": 3}
d_toy = 16
wte_toy = nn.Embedding(len(VOCAB), d_toy)
wpe_toy = nn.Embedding(8, d_toy)

blk_bidir = TransformerBlock(d_model=d_toy, n_head=4, causal=False)
blk_causal = TransformerBlock(d_model=d_toy, n_head=4, causal=True)

ids_a = torch.tensor([[VOCAB["dog"], VOCAB["bites"], VOCAB["man"]]])   # [1, 3]
ids_b = torch.tensor([[VOCAB["man"], VOCAB["bites"], VOCAB["dog"]]])   # perm [2, 1, 0]
perm = [2, 1, 0]

with torch.no_grad():
    # Unmasked block, NO position embeddings
    out_a_nopos = blk_bidir(wte_toy(ids_a))
    out_b_nopos = blk_bidir(wte_toy(ids_b))
    diff_bidir_nopos = (out_b_nopos - out_a_nopos[:, perm, :]).abs().max().item()

    # Unmasked block, WITH learned position embeddings
    pos3 = torch.arange(3).unsqueeze(0)
    out_a_pos = blk_bidir(wte_toy(ids_a) + wpe_toy(pos3))
    out_b_pos = blk_bidir(wte_toy(ids_b) + wpe_toy(pos3))
    diff_bidir_pos = (out_b_pos - out_a_pos[:, perm, :]).abs().max().item()

    # Causal block on "dog bites man ." vs "man bites dog ." at final position "."
    ids_ca = torch.tensor([[VOCAB["dog"], VOCAB["bites"], VOCAB["man"], VOCAB["."]]])
    ids_cb = torch.tensor([[VOCAB["man"], VOCAB["bites"], VOCAB["dog"], VOCAB["."]]])
    pos4 = torch.arange(4).unsqueeze(0)
    out_ca_nopos = blk_causal(wte_toy(ids_ca))
    out_cb_nopos = blk_causal(wte_toy(ids_cb))
    diff_causal_nopos = (out_ca_nopos[0, 3] - out_cb_nopos[0, 3]).abs().max().item()

    out_ca_pos = blk_causal(wte_toy(ids_ca) + wpe_toy(pos4))
    out_cb_pos = blk_causal(wte_toy(ids_cb) + wpe_toy(pos4))
    diff_causal_pos = (out_ca_pos[0, 3] - out_cb_pos[0, 3]).abs().max().item()

print("Unmasked block ('dog bites man' vs 'man bites dog', compared after un-permuting [2,1,0]):")
print(f"  without position embeddings : max abs diff = {diff_bidir_nopos:.2e}")
print(f"  with position embeddings    : max abs diff = {diff_bidir_pos:.4f}")
print("\nCausal block ('dog bites man .' vs 'man bites dog .', final token '.' output):")
print(f"  without position embeddings : max abs diff = {diff_causal_nopos:.2e}")
print(f"  with position embeddings    : max abs diff = {diff_causal_pos:.4f}")

# %% [markdown]
# ### 5b · Rotary Position Embeddings (RoPE) in 2-D and `d_head` dimensions
#
# Instead of adding a learned vector to `x`, **RoPE** rotates each 2-D pair of coordinates in `Q`
# and `K` by an angle proportional to its token position `m`. Because rotating both vectors by the
# same extra angle leaves their dot product unchanged, `q_rot(m) · k_rot(n)` depends only on the
# **relative distance** `m − n`.

# %%
def rotate_2d(vec, angle_rad):
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    x0, x1 = vec[0].item(), vec[1].item()
    return torch.tensor([x0 * c - x1 * s, x0 * s + x1 * c])


theta_deg = 30.0
theta = math.radians(theta_deg)

# Worked 2-D example: q = [1, 0], k = [1, 0]
q0 = torch.tensor([1.0, 0.0])
k0 = torch.tensor([1.0, 0.0])
print(f"Worked 2-D RoPE (theta = {theta_deg:.0f} deg, q = [1, 0], k = [1, 0]):")
for m, n in [(3, 1), (5, 3), (10, 8)]:
    qm = rotate_2d(q0, m * theta)
    kn = rotate_2d(k0, n * theta)
    dot = torch.dot(qm, kn).item()
    print(f"  m={m:2d} ({m*theta_deg:3.0f} deg), n={n:2d} ({n*theta_deg:3.0f} deg), m-n={m-n} | "
          f"q_rot={[round(v, 4) for v in qm.tolist()]}  k_rot={[round(v, 4) for v in kn.tolist()]}  "
          f"dot = {dot:.4f}")

# Same invariance holds for arbitrary non-unit vectors q = [2, 1], k = [1, 3]
q_arb = torch.tensor([2.0, 1.0])
k_arb = torch.tensor([1.0, 3.0])
dots_arb = [torch.dot(rotate_2d(q_arb, m * theta), rotate_2d(k_arb, n * theta)).item()
            for m, n in [(3, 1), (5, 3), (10, 8)]]
print(f"\nArbitrary vectors q=[2, 1], k=[1, 3] at (3,1), (5,3), (10,8):")
print(f"  dot products = {[round(d, 6) for d in dots_arb]}  (spread = {max(dots_arb) - min(dots_arb):.2e})")


# General d_head RoPE (pairs of coordinates with frequencies 10000^(-2i / d_head))
def apply_rope(x, positions, base=10000.0):
    # x: [T, d_head], positions: [T]
    d = x.shape[-1]
    i = torch.arange(0, d, 2, dtype=x.dtype, device=x.device)
    freqs = base ** (-i / d)                              # [d/2]
    angles = positions.to(x.dtype).unsqueeze(-1) * freqs  # [T, d/2]
    cos_a, sin_a = torch.cos(angles), torch.sin(angles)
    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    out_even = x_even * cos_a - x_odd * sin_a
    out_odd = x_even * sin_a + x_odd * cos_a
    return torch.stack([out_even, out_odd], dim=-1).flatten(-2)


torch.manual_seed(0)
q_hd = torch.randn(1, 16)
k_hd = torch.randn(1, 16)
dot_pos_3_1 = (apply_rope(q_hd, torch.tensor([3])) * apply_rope(k_hd, torch.tensor([1]))).sum().item()
dot_pos_17_15 = (apply_rope(q_hd, torch.tensor([17])) * apply_rope(k_hd, torch.tensor([15]))).sum().item()
print(f"\nFull d_head=16 RoPE (distance m-n = 2):")
print(f"  dot(m=3, n=1)   = {dot_pos_3_1:.6f}")
print(f"  dot(m=17, n=15) = {dot_pos_17_15:.6f}")
print(f"  abs diff        = {abs(dot_pos_3_1 - dot_pos_17_15):.2e}")

# %% [markdown]
# ## 6 · Parameter count of GPT-2 small (`124,439,808`)
#
# Assemble a GPT-2-small-sized model (`vocab_size = 50,257`, `max_seq_len = 1,024`,
# `d_model = 768`, `n_head = 12`, `n_layer = 12`, weight-tied output head) on PyTorch's `meta`
# device (zero RAM allocated, exact parameter shapes and counts), verify every component against the
# closed-form formulas, and save the breakdown to CSV.

# %%
class GPT2Architecture(nn.Module):
    def __init__(self, vocab_size=50257, max_seq_len=1024, d_model=768, n_head=12, n_layer=12):
        super().__init__()
        self.wte = nn.Embedding(vocab_size, d_model)
        self.wpe = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_head, causal=True) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        # Weight tying: share the token embedding table with the output projection
        self.lm_head.weight = self.wte.weight


V, T_MAX, D, H, L = 50257, 1024, 768, 12, 12

with torch.device("meta"):
    gpt2_small = GPT2Architecture(V, T_MAX, D, H, L)

blk0 = gpt2_small.blocks[0]
p_attn = count_params(blk0.attn)
p_mlp = count_params(blk0.mlp)
p_lns = count_params(blk0.ln1) + count_params(blk0.ln2)
p_block = count_params(blk0)
p_blocks_all = count_params(gpt2_small.blocks)
p_wte = count_params(gpt2_small.wte)
p_wpe = count_params(gpt2_small.wpe)
p_ln_f = count_params(gpt2_small.ln_f)
p_total = count_params(gpt2_small)  # PyTorch deduplicates the tied lm_head.weight automatically

# Closed-form formulas
f_attn = 4 * D * D + 4 * D
f_mlp = 8 * D * D + 5 * D
f_lns = 4 * D
f_block = f_attn + f_mlp + f_lns
f_total = V * D + T_MAX * D + L * f_block + 2 * D

assert p_attn == f_attn and p_mlp == f_mlp and p_lns == f_lns and p_block == f_block
assert p_total == f_total == 124_439_808

print("One GPT-2 small block (d_model=768, n_head=12):")
print(f"  Multi-head attention (4d^2 + 4d) : {p_attn:10,d}  ({100*p_attn/p_block:5.2f}% of block)")
print(f"  MLP (8d^2 + 5d)                  : {p_mlp:10,d}  ({100*p_mlp/p_block:5.2f}% of block)")
print(f"  Two LayerNorms (4d)              : {p_lns:10,d}  ({100*p_lns/p_block:5.2f}% of block)")
print(f"  One block total (12d^2 + 13d)    : {p_block:10,d}")

print("\nFull GPT-2 small (12 blocks, V=50,257, T=1,024, tied output head):")
print(f"  Token embeddings (wte, tied)     : {p_wte:11,d}  ({100*p_wte/p_total:5.2f}%)")
print(f"  Position embeddings (wpe)        : {p_wpe:11,d}  ({100*p_wpe/p_total:5.2f}%)")
print(f"  12 Transformer blocks            : {p_blocks_all:11,d}  ({100*p_blocks_all/p_total:5.2f}%)")
print(f"  Final LayerNorm (ln_f)           : {p_ln_f:11,d}  ({100*p_ln_f/p_total:5.3f}%)")
print(f"  Total (our PyTorch model)        : {p_total:11,d}")
print(f"  Published GPT-2 small total      : {124_439_808:11,d}  (diff = {p_total - 124_439_808})")

try:
    from transformers import GPT2Config, GPT2LMHeadModel
    with torch.device("meta"):
        hf_model = GPT2LMHeadModel(GPT2Config())
    p_hf = count_params(hf_model)
    print(f"  Hugging Face GPT2LMHeadModel     : {p_hf:11,d}  (diff = {p_hf - p_total})")
except ImportError:
    print("  Verification note: transformers not installed in this environment; verified with our PyTorch model + closed-form formula.")

param_rows = [
    {"scope": "block", "component": "attention",     "formula": "4*d^2 + 4*d", "params": p_attn,       "pct": round(100 * p_attn / p_block, 2)},
    {"scope": "block", "component": "mlp",           "formula": "8*d^2 + 5*d", "params": p_mlp,        "pct": round(100 * p_mlp / p_block, 2)},
    {"scope": "block", "component": "layernorms",    "formula": "4*d",         "params": p_lns,        "pct": round(100 * p_lns / p_block, 2)},
    {"scope": "model", "component": "12_blocks",     "formula": "12*(12*d^2+13*d)", "params": p_blocks_all, "pct": round(100 * p_blocks_all / p_total, 2)},
    {"scope": "model", "component": "token_emb_wte", "formula": "V*d",         "params": p_wte,        "pct": round(100 * p_wte / p_total, 2)},
    {"scope": "model", "component": "pos_emb_wpe",   "formula": "T_max*d",     "params": p_wpe,        "pct": round(100 * p_wpe / p_total, 2)},
    {"scope": "model", "component": "final_ln",      "formula": "2*d",         "params": p_ln_f,       "pct": round(100 * p_ln_f / p_total, 3)},
]
param_csv = out_dir() / "param-breakdown.csv"
with param_csv.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["scope", "component", "formula", "params", "pct"], lineterminator="\n")
    w.writeheader()
    w.writerows(param_rows)
print("\nsaved", param_csv)

# %% [markdown]
# ## 7 · Checkpoint
#
# Compare your outputs against the book's reference run (the last digit can differ across PyTorch
# versions and hardware):
#
# - **LayerNorm by hand on `[3, 9, 11, 17]`:** mean `10.0000`, variance `25.0000`,
#   `sqrt(var + 1e-5) = 5.000001`, output `[-1.4, -0.2, 0.2, 1.4]`, max abs diff vs
#   `nn.LayerNorm(4)` `1.19e-07`.
# - **Transformer block (`B=2, T=8, d_model=64, n_head=4`):** output shape `(2, 8, 64)`,
#   `49,984` parameters (`12 × 64² + 13 × 64`).
# - **Gradient norm vs depth (`L = 2, 8, 32`):**
#
# ```text
# res_and_ln        2  act_std=1.096e+00  ||dx||=7.045e-02  ||dw_q0||=4.593e-02  ||gb0||=4.844e-01
# res_and_ln        8  act_std=1.307e+00  ||dx||=7.283e-02  ||dw_q0||=3.523e-02  ||gb0||=5.428e-01
# res_and_ln       32  act_std=1.993e+00  ||dx||=6.701e-02  ||dw_q0||=3.606e-02  ||gb0||=5.473e-01
# no_res_with_ln   32  act_std=2.105e-01  ||dx||=9.217e-03  ||dw_q0||=4.538e-10  ||gb0||=4.629e-01
# res_no_ln        32  act_std=1.065e+01  ||dx||=4.368e+00  ||dw_q0||=2.524e+00  ||gb0||=4.324e+01
# no_res_no_ln     32  act_std=4.454e-02  ||dx||=0.000e+00  ||dw_q0||=0.000e+00  ||gb0||=0.000e+00
# ```
#
# - **Permutation test (`seed = 7`):** without position embeddings, unmasked max diff `1.19e-07`
#   and causal final token `"."` max diff `5.96e-08`; with position embeddings, `2.0076` (unmasked)
#   and `0.1442` (causal).
# - **2-D RoPE (`θ = 30°`, `q = k = [1, 0]`):** dot product `0.5000` at `(3, 1)`, `(5, 3)`, and
#   `(10, 8)`. Arbitrary `q = [2, 1], k = [1, 3]`: `6.830127` at all three pairs.
# - **GPT-2 small parameters:** `7,087,872` per block (`2,362,368` attention = `33.33%`,
#   `4,722,432` MLP = `66.63%`, `3,072` LayerNorms = `0.04%`) and `124,439,808` total (`85,054,464`
#   in 12 blocks = `68.35%`, `38,597,376` token embeddings = `31.02%`, `786,432` position
#   embeddings = `0.63%`, `1,536` final LayerNorm = `0.001%`).

# %% [markdown]
# ## 8 · Explore
#
# Change one knob at a time and write one sentence on what changed and why.
#
# | Knob | Try | Question |
# | --- | --- | --- |
# | norm placement | run `measure_stack` with `norm_mode="post"` at `L = 2, 8, 32` | How do `act_std` and the ratio `||gb0|| / ||gbL||` compare against `norm_mode="pre"`? |
# | MLP expansion | change `expansion=4` to `2` and `8` in `FeedForward` at `d_model = 768` | How does the MLP's share of a block's parameters change? |
# | RoPE base | compare `base=10_000` vs `base=500_000` in `apply_rope` (`d_head = 64`) | How many positions does the slowest coordinate pair take to complete one full rotation under each base? |
# | weight tying | delete `self.lm_head.weight = self.wte.weight` in `GPT2Architecture` | How many parameters are added to GPT-2 small, and what percentage increase is that? |
# | residual init scaling | scale `w_o.weight` and `fc2.weight` by `1 / sqrt(2 * L)` in `measure_stack` (`res_and_ln`, `L = 32`) | What happens to `act_std` at depth 32? (GPT-2 uses this exact scaling.) |

# %%
# your experiments here

# %% [markdown]
# ## 9 · Failure playground
#
# Three blocks below are broken in ways that silently ruin real Transformer implementations. For
# each: run it, read the symptom, diagnose the cause, and fix it. Hints are in Review 3.2; answers
# are not.

# %% [markdown]
# ### 9a · Residual connections removed in a 32-block stack
#
# A colleague simplifies `TransformerBlock.forward` by dropping `x +` from both sublayers
# ("the network is cleaner without skip wires") and stacks 32 blocks.

# %%
res_on = measure_stack(depth=32, use_residual=True, norm_mode="pre")
res_off_ln = measure_stack(depth=32, use_residual=False, norm_mode="pre")
res_off_noln = measure_stack(depth=32, use_residual=False, norm_mode="none")

print("9a (32-block stack, layer 1 vs layer 32 gradients):")
for label, r in [
    ("with residuals + LN ", res_on),
    ("NO residuals (+ LN) ", res_off_ln),
    ("NO residuals, NO LN ", res_off_noln),
]:
    print(f"  {label}: ||dx||={r['grad_input']:.3e}  ||dw_q0||={r['grad_wq0']:.3e}  "
          f"||gb0||={r['grad_block0']:.3e}  ||gb32||={r['grad_blockL']:.3e}")

# %% [markdown]
# Symptom: with residuals removed, layer 1's attention query gradient `||dw_q0||` collapses by
# roughly **eight orders of magnitude** even when LayerNorm stays on, and without LayerNorm every
# layer-1 gradient underflows to exact `0.0` while layer 32's gradient is still normal. Why does
# adding `x +` keep layer 1's gradient healthy at depth 32? Check the backward rule for addition
# from Ch 1.2.

# %% [markdown]
# ### 9b · LayerNorm over the wrong dimension (batch instead of features)
#
# A colleague writes a custom normalisation layer and averages over `dim = 0` (the batch dimension)
# instead of `dim = -1` (the feature dimension).

# %%
class WrongDimNorm(nn.Module):
    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x):
        # BUG: normalises across dim=0 (batch) instead of dim=-1 (features)
        mean = x.mean(dim=0, keepdim=True)
        var = x.var(dim=0, unbiased=False, keepdim=True)
        return self.gamma * (x - mean) / torch.sqrt(var + self.eps) + self.beta


torch.manual_seed(3)
x_batch = torch.randn(16, 8, 32) * 3.0 + 5.0

wrong_norm = WrongDimNorm(32)
right_norm = nn.LayerNorm(32)

with torch.no_grad():
    out_wrong_train = wrong_norm(x_batch)         # training batch (B = 16)
    out_wrong_eval = wrong_norm(x_batch[:1])      # single-example eval/inference (B = 1)
    mismatch_wrong = (out_wrong_train[0] - out_wrong_eval[0]).abs().max().item()

    # Also corrupt examples 1..15 and see whether example 0 changes!
    x_perturbed = x_batch.clone()
    x_perturbed[1:] = x_perturbed[1:] + 50.0
    leak_wrong = (wrong_norm(x_perturbed)[0] - out_wrong_train[0]).abs().max().item()

    out_right_train = right_norm(x_batch)
    out_right_eval = right_norm(x_batch[:1])
    mismatch_right = (out_right_train[0] - out_right_eval[0]).abs().max().item()
    leak_right = (right_norm(x_perturbed)[0] - out_right_train[0]).abs().max().item()

print("9b (wrong-dim norm over batch dim=0 vs true LayerNorm over feature dim=-1):")
print(f"  WrongDimNorm on batch B=16 : mean={out_wrong_train.mean().item():+.4f}, std={out_wrong_train.std().item():.4f}")
print(f"  WrongDimNorm on single B=1 : max |output| = {out_wrong_eval.abs().max().item():.2e}  (collapsed!)")
print(f"  WrongDimNorm train vs eval mismatch (example 0) : {mismatch_wrong:.4f}")
print(f"  WrongDimNorm cross-example leak on example 0    : {leak_wrong:.4f}")
print(f"  nn.LayerNorm train vs eval mismatch (example 0) : {mismatch_right:.2e}")
print(f"  nn.LayerNorm cross-example leak on example 0    : {leak_right:.2e}")

# PyTorch's BatchNorm1d also breaks on batch size 1 if left in train mode:
bn = nn.BatchNorm1d(32)
try:
    _ = bn(x_batch[:1, 0, :])  # [1, 32]
except ValueError as e:
    print(f"  nn.BatchNorm1d in train mode with B=1 raised ValueError: {e}")

# %% [markdown]
# Symptom: on a training batch of `B = 16`, `WrongDimNorm` prints normal-looking numbers (mean 0,
# std 1). Move to single-example evaluation (`B = 1`) and the output collapses to exact zeros, with
# a huge mismatch against example 0's training output — and modifying *other* sentences in the batch
# alters sentence 0! Why does normalising over `dim = -1` eliminate both the train/eval mismatch and
# cross-example leakage?

# %% [markdown]
# ### 9c · Position embeddings missing ("dog bites man" vs "man bites dog")
#
# A colleague forgets to add position embeddings before the Transformer block and tests whether the
# model distinguishes `"dog bites man"` from `"man bites dog"`.

# %%
torch.manual_seed(11)
emb_9c = nn.Embedding(4, 16)
blk_9c_unmasked = TransformerBlock(d_model=16, n_head=4, causal=False)
blk_9c_causal = TransformerBlock(d_model=16, n_head=4, causal=True)

s1 = torch.tensor([[0, 1, 2]])     # dog bites man
s2 = torch.tensor([[2, 1, 0]])     # man bites dog
s1_dot = torch.tensor([[0, 1, 2, 3]])  # dog bites man .
s2_dot = torch.tensor([[2, 1, 0, 3]])  # man bites dog .

with torch.no_grad():
    y1 = blk_9c_unmasked(emb_9c(s1))[0]   # [3, 16]
    y2 = blk_9c_unmasked(emb_9c(s2))[0]   # [3, 16]
    diff_dog = (y1[0] - y2[2]).abs().max().item()
    diff_bites = (y1[1] - y2[1]).abs().max().item()
    diff_man = (y1[2] - y2[0]).abs().max().item()

    yc1 = blk_9c_causal(emb_9c(s1_dot))[0]  # [4, 16]
    yc2 = blk_9c_causal(emb_9c(s2_dot))[0]  # [4, 16]
    diff_dot_causal = (yc1[3] - yc2[3]).abs().max().item()

print("9c (missing position embeddings):")
print("  Unmasked block, first 4 coords of 'bites' (pos 1):")
print(f"    'dog bites man': {[round(v, 5) for v in y1[1, :4].tolist()]}")
print(f"    'man bites dog': {[round(v, 5) for v in y2[1, :4].tolist()]}")
print(f"  Max abs diff: dog(0 vs 2)={diff_dog:.2e}, bites(1 vs 1)={diff_bites:.2e}, man(2 vs 0)={diff_man:.2e}")
print("  Causal block, first 4 coords of final '.' (pos 3):")
print(f"    'dog bites man .': {[round(v, 5) for v in yc1[3, :4].tolist()]}")
print(f"    'man bites dog .': {[round(v, 5) for v in yc2[3, :4].tolist()]}")
print(f"  Max abs diff at final '.' (causal): {diff_dot_causal:.2e}")

# %% [markdown]
# Symptom: without position embeddings, every token in `"dog bites man"` receives the exact same
# output vector as the matching token in `"man bites dog"` (merely in swapped slots) in an unmasked
# block — and even with a causal mask on, a single block gives the final token `"."` the **identical**
# vector for both sentences. (Stack two or more causal blocks and the outputs differ: later blocks
# can read some order off the mask. Try it.) Why does every operation inside the block (attention, LayerNorm, MLP, residual
# add) fail to notice the swap, and what are the two standard ways to fix it?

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
