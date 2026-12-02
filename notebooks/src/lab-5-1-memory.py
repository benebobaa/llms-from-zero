# %% [markdown]
# # Lab 5.1 · Training Memory, Mixed Precision, Accumulation and Checkpointing
#
# **Goal:** measure where GPU memory actually goes during GPT training (weights, gradients,
# optimizer state, activations), compare pure `fp32` against `bf16` mixed precision, gradient
# accumulation, and activation checkpointing on both peak memory and step time, find the largest
# batch size that fits for each, verify gradient accumulation numerically, and diagnose three
# classic large-scale training failures.
#
# **Runs on:** an NVIDIA GPU (free Kaggle or Colab T4, or any RTX/data-centre card; the book's
# numbers come from an RTX 3060 12 GB). Without CUDA, every cell still runs on CPU (or Apple
# `mps`) using a smaller GPT config and skips the CUDA VRAM allocator sweeps gracefully so you can
# study the code, precision arithmetic, accumulation equivalence, and failure playgrounds on any
# laptop.
#
# **Versions tested:** printed by the last cell.

# %%
import csv
import gc
import math
import os
import pathlib
import platform
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"
DEVICE = os.environ.get("LAB_DEVICE", DEVICE)  # e.g. LAB_DEVICE=cpu to force the CPU quick path
ON_GPU = DEVICE == "cuda"
BF16_OK = ON_GPU and torch.cuda.is_bf16_supported()  # note: pre-Ampere GPUs (e.g. T4) may report True but have no native bf16 speed-up

MACHINE = (
    torch.cuda.get_device_name(0)
    if ON_GPU
    else f"{platform.system()} {platform.machine()} ({DEVICE})"
)
print(f"PyTorch {torch.__version__} | device: {DEVICE} | machine: {MACHINE}")
if ON_GPU:
    props = torch.cuda.get_device_properties(0)
    print(
        f"Compute capability: {props.major}.{props.minor} | "
        f"VRAM: {props.total_memory / 1024**3:.2f} GiB ({props.total_memory / 1e9:.2f} GB) | "
        f"bf16 supported: {BF16_OK}"
    )


def sync(device=DEVICE):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def clear_mem():
    gc.collect()
    if ON_GPU:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def out_dir():
    forced = os.environ.get("LAB_OUT_DIR")
    if forced:
        d = pathlib.Path(forced)
        d.mkdir(parents=True, exist_ok=True)
        return d
    for candidate in (pathlib.Path("data"), pathlib.Path("../data")):
        if candidate.is_dir():
            d = candidate / "lab-5-1-memory"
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


# Reference model config: scaled-up Ch 3.3 GPT on GPU, smaller quick config on CPU/MPS
if ON_GPU:
    CFG = dict(vocab_size=8192, seq_len=512, d_model=512, n_layer=8, n_head=8)
else:
    CFG = dict(vocab_size=512, seq_len=64, d_model=128, n_layer=4, n_head=4)
print("Model config:", CFG)

# %% [markdown]
# ## 1 · Predict first
#
# Write down your estimates before running the cells below:
#
# 1. **Static memory per parameter.** Our GPU GPT has about **29.7 million parameters**. In 16-bit
#    inference, its weights take about `29.7M × 2 B ≈ 59 MB`. When trained with AdamW in `fp32`,
#    how many bytes per parameter do weights, gradients, and optimizer states take together, and
#    how many MB is that in total?
# 2. **Activations vs model state.** At batch size `B = 16`, sequence length `T = 512` in `fp32`,
#    will the activations stored for backpropagation be smaller than, roughly equal to, or several
#    times larger than the static model state?
# 3. **Mixed precision (`bf16` autocast).** Switching from `fp32` to `bf16` autocast (keeping
#    `fp32` master weights) changes both peak memory and step time. Which one drops more: static
#    model memory or activation memory? Roughly how much faster do you expect each step to run on
#    an RTX 3060?
# 4. **Gradient accumulation.** Replacing one batch of `16` with `4` micro-batches of `4` (dividing
#    each micro-batch loss by `4`): how close do you expect the final parameter gradients to be in
#    `fp32` (`10^-2`, `10^-4`, or `10^-7`)?
# 5. **Activation checkpointing.** Recomputation discards intermediate activations inside each
#    transformer block and recomputes them during backward. Roughly what percentage slower do you
#    expect each step to be (10 %, 30 %, or 100 %), and by roughly what factor will the maximum
#    batch size on 12 GB grow?

# %% [markdown]
# ## 2 · Build by hand: the GPT model, the memory formula, and 16-bit arithmetic
#
# First we define the Ch 3.3 GPT architecture (pre-norm transformer blocks with tied token
# embeddings and output head) with two switches we will measure:
#
# - `grad_checkpoint=True`: wraps each transformer block in `torch.utils.checkpoint.checkpoint`,
#   discarding its internal activations on the forward pass and recomputing them during backward.
# - `eager=True`: materialises the full `[B, H, T, T]` attention score and probability matrices
#   instead of calling PyTorch's fused `F.scaled_dot_product_attention` (SDPA), so we can measure
#   quadratic `T²` activation growth directly.

# %%
class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_head, eager=False):
        super().__init__()
        assert d_model % n_head == 0
        self.n_head = n_head
        self.d_head = d_model // n_head
        self.eager = eager
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        q = q.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        if self.eager:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.d_head))
            mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
            att = F.softmax(att.masked_fill(mask, float("-inf")), dim=-1)
            y = att @ v
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))


class Block(nn.Module):
    def __init__(self, d_model, n_head, eager=False):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_head, eager=eager)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, 4 * d_model)
        self.fc2 = nn.Linear(4 * d_model, d_model)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


class SmallGPT(nn.Module):
    def __init__(self, vocab_size=8192, seq_len=512, d_model=512, n_layer=8, n_head=8,
                 grad_checkpoint=False, eager=False):
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.grad_checkpoint = grad_checkpoint
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_head, eager=eager) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying (Ch 2.3 / Ch 3.3)
        self._init_weights(n_layer)

    def _init_weights(self, n_layer):
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Linear):
                std = 0.02 / math.sqrt(2 * n_layer) if (name.endswith("proj") or name.endswith("fc2")) else 0.02
                nn.init.normal_(mod.weight, mean=0.0, std=std)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)

    def forward(self, idx):
        B, T = idx.shape
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
        for blk in self.blocks:
            if self.grad_checkpoint:
                x = checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return self.lm_head(self.ln_f(x))


def count_params(model):
    return sum(p.numel() for p in model.parameters())


demo_model = SmallGPT(**CFG)
N_PARAMS = count_params(demo_model)
block_params = count_params(demo_model.blocks[0])
print(f"Total parameters: {N_PARAMS:,} ({N_PARAMS / 1e6:.2f} M)")
print(f"  tok_emb (tied): {demo_model.tok_emb.weight.numel():,}")
print(f"  pos_emb       : {demo_model.pos_emb.weight.numel():,}")
print(f"  1 block       : {block_params:,}  (x {CFG['n_layer']} = {block_params * CFG['n_layer']:,})")
print(f"  ln_f          : {count_params(demo_model.ln_f):,}")
del demo_model

# %% [markdown]
# ### Hand-built training memory estimator
#
# Every byte of training memory falls into two buckets:
#
# 1. **Static model state** (independent of batch size and sequence length):
#    - **Weights:** `4N` in `fp32` (or `2N` in 16-bit + `4N` fp32 master copy in ZeRO's accounting).
#    - **Gradients:** `4N` in `fp32` (`torch.amp.autocast` keeps fp32 params and grads; ZeRO keeps
#      `2N` 16-bit grads alongside the `4N` master copy).
#    - **Optimizer state:** `8N` for AdamW (two `fp32` buffers: first moment `m` and second moment
#      `v`), `4N` for SGD with momentum, `0` for plain SGD.
#    - Notice that with AdamW, **both** pure `fp32` (`4 + 4 + 8`) and ZeRO mixed precision
#      (`2 + 2 + 4 + 8`) total **16 bytes per parameter** — 8× the `2 B/param` of 16-bit inference!
# 2. **Activations** (scale linearly with `B × T × L × d` when using FlashAttention / SDPA, plus
#    the `[B, T, V]` logits and their gradients in `fp32`, and plus `L × B × H × T²` if eager
#    attention materialises the attention probability matrix).

# %%
def estimate_memory_bytes(
    n_params,
    n_layer,
    d_model,
    batch_size,
    seq_len,
    vocab_size=0,
    n_head=8,
    precision="bf16_autocast",  # "fp32" | "bf16_autocast" | "zero_mixed" | "bf16_inference"
    optimizer="adamw",          # "adamw" | "sgd_momentum" | "sgd" | "none"
    checkpointing=False,
    eager_attn=False,
    block_act_mult=19.0,        # 16 saved elements per (L * B * T * d) counted by hand + ~3 fitted for temporaries;
                                # within ~3 % of the measurement at T = 1,024 but up to ~50 % high at T = 128
):
    if precision == "bf16_inference":
        weights = 2 * n_params
        grads = 0
        opt_bytes = 0
        act_bytes = 0
    else:
        if precision == "fp32":
            weights, grads, master, b_act = 4 * n_params, 4 * n_params, 0, 4
        elif precision == "bf16_autocast":
            # PyTorch autocast: model params stay fp32 (they ARE the master weights); grads are fp32
            weights, grads, master, b_act = 4 * n_params, 4 * n_params, 0, 2
        elif precision == "zero_mixed":
            # ZeRO / DeepSpeed mixed precision: 16-bit weights & grads + fp32 master copy in optimizer
            weights, grads, master, b_act = 2 * n_params, 2 * n_params, 4 * n_params, 2
        else:
            raise ValueError(precision)

        if optimizer == "adamw":
            opt_state = 8 * n_params
        elif optimizer == "sgd_momentum":
            opt_state = 4 * n_params
        elif optimizer == "sgd":
            opt_state = 0
        else:
            raise ValueError(optimizer)
        opt_bytes = master + opt_state

        # Block activations (estimate): ~19 * B * T * d elements per layer without checkpointing;
        # with per-block checkpointing: L boundary tensors + 1 recomputed block.
        if checkpointing:
            block_elems = (n_layer + block_act_mult) * batch_size * seq_len * d_model
        else:
            block_elems = n_layer * block_act_mult * batch_size * seq_len * d_model
        act_bytes = int(block_elems * b_act)

        if eager_attn:
            # Post-softmax attention matrix [B, H, T, T] saved per layer (or 1 layer if checkpointed)
            attn_layers = 1 if checkpointing else n_layer
            act_bytes += attn_layers * batch_size * n_head * seq_len * seq_len * b_act

        if vocab_size > 0:
            # F.cross_entropy upcasts logits to fp32 (logits + grad_logits = 8 B/elem; +2 B in bf16)
            logits_b = 8 if b_act == 4 else 10
            act_bytes += batch_size * seq_len * vocab_size * logits_b

    return {
        "weights": weights,
        "grads": grads,
        "optimizer": opt_bytes,
        "activations": act_bytes,
        "total": weights + grads + opt_bytes + act_bytes,
    }


print("Static memory bill (1 GB = 10^9 bytes, AdamW mixed precision vs 16-bit inference):")
for label, n_p in [("Our GPU GPT (29.7M)", 29_676_544), ("GPT-2 small (124M)", 124_439_808),
                   ("7B model", 7_000_000_000), ("70B model", 70_000_000_000)]:
    inf = estimate_memory_bytes(n_p, 1, 1, 1, 1, precision="bf16_inference")
    trn = estimate_memory_bytes(n_p, 1, 1, 1, 1, precision="zero_mixed", optimizer="adamw")
    print(f"  {label:20s}: 16-bit inference {inf['weights']/1e9:6.2f} GB  |  "
          f"AdamW training static { (trn['weights']+trn['grads']+trn['optimizer'])/1e9:7.2f} GB "
          f"(W {trn['weights']/1e9:.2f} + G {trn['grads']/1e9:.2f} + Opt+Master {trn['optimizer']/1e9:.2f})")

# %% [markdown]
# ### Floating-point formats (`fp32`, `bf16`, `fp16`) and why master weights matter
#
# Inspect the exact representable range and spacing (ULP at `1.0`) of all three formats, then run
# a 10-line experiment: nudge a weight starting at `w = 1.0` by `-1e-4` for 1,000 steps in pure
# `bf16`, pure `fp16`, and with an `fp32` master weight.

# %%
print(f"{'dtype':10s} {'bits':>4s} {'max':>12s} {'min_normal':>12s} {'min_subnorm':>12s} {'eps (ULP@1)':>12s}")
for dt in (torch.float32, torch.bfloat16, torch.float16):
    fi = torch.finfo(dt)
    sub = torch.nextafter(torch.tensor(0.0, dtype=dt), torch.tensor(1.0, dtype=dt)).item()
    print(f"{str(dt).split('.')[1]:10s} {fi.bits:4d} {fi.max:12.3e} {fi.tiny:12.3e} {sub:12.3e} {fi.eps:12.3e}")

print("\nWeight-update stall without fp32 master weights (start w = 1.0, 1000 steps of -1e-4):")
step_delta = 1e-4
for name, dt in [("pure bf16", torch.bfloat16), ("pure fp16", torch.float16), ("fp32 master", torch.float32)]:
    w = torch.tensor(1.0, dtype=dt)
    delta = torch.tensor(step_delta, dtype=dt)
    for _ in range(1000):
        w = w - delta
    print(f"  {name:12s}: final w = {w.item():.6f}  (expected 0.900000)")

# %% [markdown]
# ## 3 · Measure on the GPU (or run the CPU quick path)
#
# ### 3a · Static memory breakdown: weights, gradients, and AdamW states
#
# Measure `torch.cuda.memory_allocated()` after each stage of creating a training step: (1) model
# weights on GPU, (2) after `.backward()` (weights + gradients, once activations are freed), and
# (3) after `optimizer.step()` (weights + gradients + AdamW's `m` and `v`).

# %%
if ON_GPU:
    clear_mem()
    torch.manual_seed(0)
    m_stat = SmallGPT(**CFG).to(DEVICE)
    n_p = count_params(m_stat)
    mem_w = torch.cuda.memory_allocated()

    x_s = torch.randint(0, CFG["vocab_size"], (2, CFG["seq_len"]), device=DEVICE)
    y_s = torch.randint(0, CFG["vocab_size"], (2, CFG["seq_len"]), device=DEVICE)
    loss_s = F.cross_entropy(m_stat(x_s).reshape(-1, CFG["vocab_size"]), y_s.reshape(-1))
    loss_s.backward()
    del loss_s, x_s, y_s
    gc.collect()
    mem_wg = torch.cuda.memory_allocated()

    opt_s = torch.optim.AdamW(m_stat.parameters(), lr=3e-4)
    opt_s.step()
    mem_wgo = torch.cuda.memory_allocated()

    comp_rows = [
        {"component": "weights_fp32", "formula_bytes": 4 * n_p, "measured_bytes": mem_w,
         "formula_mb": round(4 * n_p / 1e6, 2), "measured_mb": round(mem_w / 1e6, 2),
         "measured_b_per_param": round(mem_w / n_p, 3)},
        {"component": "gradients_fp32", "formula_bytes": 4 * n_p, "measured_bytes": mem_wg - mem_w,
         "formula_mb": round(4 * n_p / 1e6, 2), "measured_mb": round((mem_wg - mem_w) / 1e6, 2),
         "measured_b_per_param": round((mem_wg - mem_w) / n_p, 3)},
        {"component": "adamw_states_fp32", "formula_bytes": 8 * n_p, "measured_bytes": mem_wgo - mem_wg,
         "formula_mb": round(8 * n_p / 1e6, 2), "measured_mb": round((mem_wgo - mem_wg) / 1e6, 2),
         "measured_b_per_param": round((mem_wgo - mem_wg) / n_p, 3)},
        {"component": "total_static", "formula_bytes": 16 * n_p, "measured_bytes": mem_wgo,
         "formula_mb": round(16 * n_p / 1e6, 2), "measured_mb": round(mem_wgo / 1e6, 2),
         "measured_b_per_param": round(mem_wgo / n_p, 3)},
    ]
    print(f"Static memory breakdown for SmallGPT (N = {n_p:,}):")
    for r in comp_rows:
        print(f"  {r['component']:18s}  formula {r['formula_mb']:6.2f} MB  |  "
              f"measured {r['measured_mb']:6.2f} MB  ({r['measured_b_per_param']:.3f} B/param)")
    save_csv("components.csv", comp_rows)
    del m_stat, opt_s
    clear_mem()
else:
    print(f"Skipping CUDA allocator breakdown on {DEVICE} (no CUDA GPU present).")
    print(f"Exact formula for this CPU model (N = {N_PARAMS:,}): "
          f"weights {4*N_PARAMS/1e6:.2f} MB, grads {4*N_PARAMS/1e6:.2f} MB, "
          f"AdamW {8*N_PARAMS/1e6:.2f} MB, total {16*N_PARAMS/1e6:.2f} MB (16.0 B/param).")

# %% [markdown]
# ### 3b · Activation memory growth with sequence length `T`
#
# Measure peak activation memory (`peak_allocated - static`) at fixed batch size `B = 4` as sequence
# length doubles from `T = 128` to `1,024`, comparing PyTorch's fused SDPA (linear in `T`) against
# eager `Q @ K^T` attention (which materialises `[B, H, T, T]` and grows quadratically).

# %%
def measure_step_cuda(batch_size, seq_len, accum_steps=1, use_bf16=False,
                      grad_checkpoint=False, eager=False, warmup=2, repeats=7):
    clear_mem()
    torch.manual_seed(0)
    cfg = dict(CFG, seq_len=seq_len)
    model = SmallGPT(**cfg, grad_checkpoint=grad_checkpoint, eager=eager).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    micro_bs = batch_size // accum_steps
    assert batch_size % accum_steps == 0

    x = torch.randint(0, cfg["vocab_size"], (accum_steps, micro_bs, seq_len), device=DEVICE)
    y = torch.randint(0, cfg["vocab_size"], (accum_steps, micro_bs, seq_len), device=DEVICE)

    def one_step():
        opt.zero_grad(set_to_none=True)
        for m in range(accum_steps):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(x[m])
                loss = F.cross_entropy(logits.reshape(-1, cfg["vocab_size"]), y[m].reshape(-1)) / accum_steps
            loss.backward()
        opt.step()

    for _ in range(warmup):
        one_step()
    torch.cuda.synchronize()
    static_bytes = torch.cuda.memory_allocated()

    torch.cuda.reset_peak_memory_stats()
    times_ms = []
    for _ in range(repeats):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        one_step()
        ev1.record()
        ev1.synchronize()
        times_ms.append(ev0.elapsed_time(ev1))

    peak_alloc = torch.cuda.max_memory_allocated()
    peak_res = torch.cuda.max_memory_reserved()
    times_ms.sort()
    med_ms = times_ms[len(times_ms) // 2]
    n_p = count_params(model)

    del model, opt, x, y
    clear_mem()
    return {
        "params": n_p,
        "static_mb": round(static_bytes / 1e6, 2),
        "peak_alloc_mb": round(peak_alloc / 1e6, 2),
        "peak_reserved_mb": round(peak_res / 1e6, 2),
        "activations_mb": round((peak_alloc - static_bytes) / 1e6, 2),
        "ms_per_step": round(med_ms, 2),
        "tokens_per_s": round((batch_size * seq_len) / (med_ms / 1000.0), 1),
    }


if ON_GPU:
    act_rows = []
    print(f"{'attn':6s} {'prec':4s} {'T':>5s} | {'peak MB':>9s} {'act MB':>9s} {'est act MB':>10s} | {'ms/step':>8s}")
    print("-" * 66)
    for eager, prec, use_bf16 in [(True, "fp32", False), (False, "fp32", False), (False, "bf16", True)]:
        attn_name = "eager" if eager else "sdpa"
        for T in (128, 256, 512, 1024):
            r = measure_step_cuda(batch_size=4, seq_len=T, use_bf16=use_bf16, eager=eager, warmup=2, repeats=5)
            est = estimate_memory_bytes(
                r["params"], CFG["n_layer"], CFG["d_model"], 4, T,
                vocab_size=CFG["vocab_size"], n_head=CFG["n_head"],
                precision="bf16_autocast" if use_bf16 else "fp32",
                eager_attn=eager,
            )
            est_act_mb = round(est["activations"] / 1e6, 2)
            row = {
                "machine": MACHINE, "attention": attn_name, "precision": prec,
                "batch_size": 4, "seq_len": T,
                "static_mb": r["static_mb"], "peak_alloc_mb": r["peak_alloc_mb"],
                "activations_mb": r["activations_mb"], "est_activations_mb": est_act_mb,
                "ms_per_step": r["ms_per_step"],
            }
            act_rows.append(row)
            print(f"{attn_name:6s} {prec:4s} {T:5d} | {r['peak_alloc_mb']:9.2f} {r['activations_mb']:9.2f} "
                  f"{est_act_mb:10.2f} | {r['ms_per_step']:8.2f}")
    save_csv("activation-growth.csv", act_rows)
else:
    print(f"Skipping CUDA activation-growth sweep on {DEVICE}.")

# %% [markdown]
# ### 3c · Comparing the four training tricks at a fixed effective batch (`B_eff = 16, T = 512`)
#
# Every row below processes the **exact same 8,192 tokens per optimizer step** (`B_eff = 16`,
# `T = 512`) on the same 29.7 M-parameter GPT. Compare peak VRAM, activation memory, step time,
# and throughput as we turn on `bf16` autocast, gradient accumulation (`4 × 4`), and activation
# checkpointing.

# %%
if ON_GPU:
    CONFIG_SPECS = [
        ("fp32",                16, 1, False, False),
        ("fp32 + ckpt",         16, 1, False, True),
        ("bf16",                16, 1, True,  False),
        ("bf16 + accum (4x4)",  16, 4, True,  False),
        ("bf16 + ckpt",         16, 1, True,  True),
        ("bf16 + accum + ckpt", 16, 4, True,  True),
    ]
    cfg_rows = []
    print(f"{'config':20s} | {'micro':>5s} {'acc':>3s} | {'static':>7s} {'act':>8s} {'peak':>8s} | {'ms':>7s} {'tok/s':>9s}")
    print("-" * 82)
    for label, eff_bs, acc, use_bf16, ckpt in CONFIG_SPECS:
        r = measure_step_cuda(batch_size=eff_bs, seq_len=CFG["seq_len"], accum_steps=acc,
                              use_bf16=use_bf16, grad_checkpoint=ckpt, warmup=2, repeats=7)
        row = {
            "machine": MACHINE, "config": label,
            "eff_batch": eff_bs, "micro_batch": eff_bs // acc, "accum_steps": acc,
            "seq_len": CFG["seq_len"], "precision": "bf16" if use_bf16 else "fp32",
            "checkpointing": ckpt, **r,
        }
        cfg_rows.append(row)
        print(f"{label:20s} | {eff_bs//acc:5d} {acc:3d} | {r['static_mb']:7.1f} {r['activations_mb']:8.1f} "
              f"{r['peak_alloc_mb']:8.1f} | {r['ms_per_step']:7.2f} {r['tokens_per_s']:9,.1f}")
    save_csv("configs.csv", cfg_rows)
else:
    # Quick CPU/MPS timing check of fp32 vs fp32 + checkpointing (bf16 CUDA autocast skipped)
    print(f"Running quick {DEVICE} timing comparison (B=8, T={CFG['seq_len']}):")
    for ckpt in (False, True):
        torch.manual_seed(0)
        m_q = SmallGPT(**CFG, grad_checkpoint=ckpt).to(DEVICE)
        opt_q = torch.optim.AdamW(m_q.parameters(), lr=3e-4)
        xq = torch.randint(0, CFG["vocab_size"], (8, CFG["seq_len"]), device=DEVICE)
        yq = torch.randint(0, CFG["vocab_size"], (8, CFG["seq_len"]), device=DEVICE)
        for _ in range(2):
            opt_q.zero_grad(set_to_none=True)
            F.cross_entropy(m_q(xq).reshape(-1, CFG["vocab_size"]), yq.reshape(-1)).backward()
            opt_q.step()
        sync()
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            opt_q.zero_grad(set_to_none=True)
            F.cross_entropy(m_q(xq).reshape(-1, CFG["vocab_size"]), yq.reshape(-1)).backward()
            opt_q.step()
            sync()
            ts.append((time.perf_counter() - t0) * 1000.0)
        ts.sort()
        print(f"  fp32 checkpointing={str(ckpt):5s}: median {ts[len(ts)//2]:.2f} ms/step")

# %% [markdown]
# ### 3d · Largest batch size that fits on the GPU
#
# Binary search for the exact largest micro-batch size `B` (at `T = 512`) that completes two full
# AdamW training steps without raising `torch.OutOfMemoryError`. With gradient accumulation, the
# *effective* batch size `micro_batch × K` has no VRAM ceiling at all.

# %%
if ON_GPU:
    def try_measure(bs, use_bf16, ckpt):
        try:
            return measure_step_cuda(
                batch_size=bs, seq_len=CFG["seq_len"], use_bf16=use_bf16,
                grad_checkpoint=ckpt, warmup=1, repeats=3,
            )
        except torch.OutOfMemoryError:
            return None

    max_rows = []
    print(f"{'config':14s} | {'max B':>5s} {'OOM B':>5s} | {'peak MB':>9s} {'res MB':>9s} | {'ms/step':>8s} {'tok/s':>10s}")
    print("-" * 74)
    for label, use_bf16, ckpt in [
        ("fp32", False, False),
        ("bf16", True, False),
        ("fp32 + ckpt", False, True),
        ("bf16 + ckpt", True, True),
    ]:
        lo, hi = 1, 512
        best_r = None
        b = 1
        while b <= 512:
            r = try_measure(b, use_bf16, ckpt)
            clear_mem()
            if r is not None:
                lo, best_r = b, r
                b *= 2
            else:
                hi = b
                break
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            r = try_measure(mid, use_bf16, ckpt)
            clear_mem()
            if r is not None:
                lo, best_r = mid, r
            else:
                hi = mid
        row = {
            "machine": MACHINE, "config": label, "seq_len": CFG["seq_len"],
            "max_batch": lo, "oom_batch": hi,
            "peak_alloc_mb": best_r["peak_alloc_mb"], "peak_reserved_mb": best_r["peak_reserved_mb"],
            "ms_per_step": best_r["ms_per_step"], "tokens_per_s": best_r["tokens_per_s"],
        }
        max_rows.append(row)
        print(f"{label:14s} | {lo:5d} {hi:5d} | {best_r['peak_alloc_mb']:9.1f} {best_r['peak_reserved_mb']:9.1f} | "
              f"{best_r['ms_per_step']:8.2f} {best_r['tokens_per_s']:10,.1f}")
    save_csv("max-batch.csv", max_rows)
else:
    print(f"Skipping 12 GB max-batch binary search on {DEVICE}.")

# %% [markdown]
# ### 3e · Gradient accumulation equivalence check
#
# In Ch 1.2 and Ch 1.3 you learned that **gradients add**. Here we verify numerically that one
# batch of `16` sequences and `4` accumulated micro-batches of `4` sequences (each loss divided by
# `4`) produce identical parameter gradients up to floating-point rounding — in both `fp32` and
# `bf16`. (This runs on both GPU and CPU.)

# %%
eq_cfg = dict(CFG, seq_len=min(CFG["seq_len"], 128))
eq_rows = []
modes = [("fp32", False)] + ([("bf16", True)] if BF16_OK else [])

for prec_name, use_bf16 in modes:
    clear_mem()
    torch.manual_seed(42)
    x_full = torch.randint(0, eq_cfg["vocab_size"], (16, eq_cfg["seq_len"]), device=DEVICE)
    y_full = torch.randint(0, eq_cfg["vocab_size"], (16, eq_cfg["seq_len"]), device=DEVICE)

    torch.manual_seed(0)
    m_big = SmallGPT(**eq_cfg).to(DEVICE)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        l_big = F.cross_entropy(m_big(x_full).reshape(-1, eq_cfg["vocab_size"]), y_full.reshape(-1))
    l_big.backward()
    g_big = [p.grad.detach().clone() for p in m_big.parameters()]

    torch.manual_seed(0)
    m_acc = SmallGPT(**eq_cfg).to(DEVICE)
    loss_acc_sum = 0.0
    for k in range(4):
        sl = slice(k * 4, (k + 1) * 4)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            l_micro = F.cross_entropy(m_acc(x_full[sl]).reshape(-1, eq_cfg["vocab_size"]), y_full[sl].reshape(-1)) / 4
        loss_acc_sum += l_micro.item()
        l_micro.backward()
    g_acc = [p.grad.detach().clone() for p in m_acc.parameters()]

    max_abs = max((a - b).abs().max().item() for a, b in zip(g_big, g_acc))
    max_g = max(a.abs().max().item() for a in g_big)
    rel = max_abs / max_g
    row = {
        "machine": MACHINE, "precision": prec_name, "eff_batch": 16, "accum_steps": 4,
        "loss_big": round(l_big.item(), 6), "loss_accum": round(loss_acc_sum, 6),
        "max_abs_diff": f"{max_abs:.3e}", "max_grad": f"{max_g:.3e}", "rel_diff": f"{rel:.3e}",
    }
    eq_rows.append(row)
    print(f"Accumulation check ({prec_name:4s}): loss_big={l_big.item():.6f}, loss_accum={loss_acc_sum:.6f}, "
          f"max_abs_diff={max_abs:.3e}, rel_diff={rel:.3e}")
    del m_big, m_acc, g_big, g_acc, x_full, y_full
    clear_mem()

if ON_GPU:
    save_csv("accum-equiv.csv", eq_rows)

# %% [markdown]
# ## 4 · Plots
#
# Plot (1) peak memory vs step time across the six training configurations at `B_eff = 16, T = 512`,
# and (2) activation memory growth vs sequence length `T` (SDPA vs eager attention).

# %%
try:
    import matplotlib.pyplot as plt

    if ON_GPU:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))

        labels = [r["config"] for r in cfg_rows]
        peaks = [r["peak_alloc_mb"] / 1000.0 for r in cfg_rows]
        times = [r["ms_per_step"] for r in cfg_rows]
        x_pos = range(len(labels))
        ax1.bar(x_pos, peaks, alpha=0.75, label="Peak allocated (GB)")
        ax1.set_xticks(list(x_pos))
        ax1.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)
        ax1.set_ylabel("Peak VRAM (GB)")
        ax1.set_title("B_eff = 16, T = 512: peak VRAM and step time")
        ax1_t = ax1.twinx()
        ax1_t.plot(list(x_pos), times, color="black", marker="o", linewidth=1.8, label="Step time (ms)")
        ax1_t.set_ylabel("Step time (ms)")

        for attn_name, prec, style in [("eager", "fp32", "s--"), ("sdpa", "fp32", "o-"), ("sdpa", "bf16", "^-")]:
            sub = [r for r in act_rows if r["attention"] == attn_name and r["precision"] == prec]
            ax2.plot([r["seq_len"] for r in sub], [r["activations_mb"] / 1000.0 for r in sub],
                     style, label=f"{attn_name} ({prec})")
        ax2.set_xlabel("Sequence length T (B = 4)")
        ax2.set_ylabel("Activation memory (GB)")
        ax2.set_title("Activation growth: linear (SDPA) vs quadratic (eager)")
        ax2.legend()
        plt.tight_layout()
        plt.show()
    else:
        print("GPU sweep plots skipped on non-CUDA device.")
except ImportError:
    print("matplotlib not installed: skip the plot")

# %% [markdown]
# ## 5 · Checkpoint
#
# Compare your GPU outputs against the book's RTX 3060 12 GB reference run (exact times and peak
# MB depend on your GPU and PyTorch version; the *relations* hold on any NVIDIA GPU):
#
# - **Static memory breakdown (`N = 29,676,544`):** weights `119.75 MB` (`4.035 B/param`),
#   gradients `120.80 MB` (`4.071 B/param`), AdamW states `242.66 MB` (`8.177 B/param`), total
#   `483.21 MB` (`16.283 B/param` measured vs `16.000 B/param` = `474.82 MB` formula).
# - **Master-weights demo:** pure `bf16` and pure `fp16` both finish at `1.000000` (zero movement
#   after 1,000 updates of `-1e-4`), while `fp32` master reaches `0.899983` (expected `0.900000`).
# - **Fixed effective batch `B_eff = 16, T = 512`:**
#   - `fp32`: peak `3,622.6 MB`, `290.24 ms/step` (`28,224.8 tok/s`).
#   - `bf16`: peak `2,472.4 MB` (−31.8 %), `107.19 ms/step` (**2.71× faster**).
#   - `bf16 + accum (4×4)`: peak `1,058.8 MB` (−70.8 % vs `fp32`), `123.46 ms/step`.
#   - `bf16 + ckpt`: peak `1,331.5 MB` (−46.1 % vs `bf16`), `127.68 ms/step` (+19.1 % vs `bf16`).
#   - `bf16 + accum + ckpt`: peak `734.5 MB` (**4.93× less** than `fp32`), `147.48 ms/step` (still
#     **1.97× faster** than `fp32`).
# - **Largest batch on 12 GB (`T = 512`):** `fp32` max `54`, `bf16` max `82`, `fp32 + ckpt` max
#   `140`, `bf16 + ckpt` max `185`.
# - **Accumulation equivalence (`B = 16` vs `4×4`, `T = 128`):** `max_abs_diff = 9.499e-08` in
#   `fp32` and `7.706e-04` in `bf16`.

# %% [markdown]
# ## 6 · Explore
#
# Change one knob at a time and write one sentence on what changed and why.
#
# | Knob | Try | Question |
# | --- | --- | --- |
# | optimizer | swap `torch.optim.AdamW` for `torch.optim.SGD(..., momentum=0.9)` and plain `SGD` in section 3a | How many bytes per parameter drop out of the static memory bill, and what does that do to peak VRAM at `B = 16`? |
# | vocabulary size | change `vocab_size` from `8192` to `50257` (GPT-2's vocabulary) in `measure_step_cuda` at `B = 16, T = 512` | Why does activation checkpointing save a *smaller* fraction of peak VRAM when `V = 50,257`? (Callback: Ch 2.3.) |
# | selective checkpointing | checkpoint only the first 4 of the 8 blocks (`i < 4`) instead of all 8 | Where does selective checkpointing sit on the memory-vs-time curve between no checkpointing and full checkpointing? |
# | accumulation steps `K` | keep `B_eff = 16` and sweep `accum_steps = 1, 2, 4, 8, 16` in `bf16` | Why does step time rise slightly at `K = 16` (`micro_batch = 1`) even though total tokens are unchanged? (Callback: Ch 4.1's roofline & launch overhead.) |
# | sequence length `T` | double `T` to `1024` and halve `B` to `8` (same `8,192` tokens/step) with SDPA vs eager attention | Why does peak memory stay nearly constant for SDPA but jump sharply for eager attention? |

# %%
# your experiments here

# %% [markdown]
# ## 7 · Failure playground
#
# Three training loops below are broken in the exact ways real large-scale runs fail. For each:
# run it, read the symptom, diagnose the cause, and fix it. Hints are in Review 5.1; answers are
# not.

# %% [markdown]
# ### 7a · `fp16` without loss scaling: silent gradient underflow
#
# A colleague trains the GPT on a small patterned sequence for 80 steps (loss falls below `0.05`,
# like mid-to-late training when predictions become confident), then switches to `float16` autocast
# **without** `torch.amp.GradScaler`. Compare the fraction of exact-zero gradients in the
# transformer blocks across `fp32`, `bf16`, and unscaled `fp16`.

# %%
clear_mem()
torch.manual_seed(0)
fp_cfg = dict(CFG)
m_fp = SmallGPT(**fp_cfg).to(DEVICE)
opt_fp = torch.optim.AdamW(m_fp.parameters(), lr=3e-4)

# Structured repeating pattern so the model learns quickly to low loss (< 0.05)
pat_len = fp_cfg["seq_len"] + 1
base_seq = torch.arange(pat_len, device=DEVICE) % min(64, fp_cfg["vocab_size"])
x_pat = base_seq[:-1].unsqueeze(0).repeat(4, 1)
y_pat = base_seq[1:].unsqueeze(0).repeat(4, 1)

for _ in range(80):
    opt_fp.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=BF16_OK):
        l_tr = F.cross_entropy(m_fp(x_pat).reshape(-1, fp_cfg["vocab_size"]), y_pat.reshape(-1))
    l_tr.backward()
    opt_fp.step()
sync()
print(f"7a trained checkpoint loss: {l_tr.item():.5f}")

block_total = sum(p.numel() for p in m_fp.blocks.parameters())

# 1. fp32 reference
m_fp.zero_grad(set_to_none=True)
F.cross_entropy(m_fp(x_pat).reshape(-1, fp_cfg["vocab_size"]), y_pat.reshape(-1)).backward()
z_fp32 = sum((p.grad == 0).sum().item() for p in m_fp.blocks.parameters())
below_norm = sum((p.grad.abs() < 2**-14).sum().item() for p in m_fp.blocks.parameters())
below_sub = sum((p.grad.abs() < 2**-24).sum().item() for p in m_fp.blocks.parameters())

# 2. BROKEN: fp16 without GradScaler
m_broken = SmallGPT(**fp_cfg).to(DEVICE)
m_broken.load_state_dict(m_fp.state_dict())
if ON_GPU:
    with torch.amp.autocast("cuda", dtype=torch.float16):
        l_b = F.cross_entropy(m_broken(x_pat).reshape(-1, fp_cfg["vocab_size"]), y_pat.reshape(-1))
    l_b.backward()
else:
    # CPU fallback: pure float16 weights/activations to show the same fp16 underflow cliff
    m_broken = m_broken.half()
    l_b = F.cross_entropy(m_broken(x_pat).reshape(-1, fp_cfg["vocab_size"]).float(), y_pat.reshape(-1))
    l_b.backward()
z_fp16_noscale = sum((p.grad == 0).sum().item() for p in m_broken.blocks.parameters())

print(f"7a block parameters: {block_total:,}")
print(f"  fp32 reference          : {z_fp32:10,d} exact-zero grads ({100*z_fp32/block_total:5.2f} %)")
print(f"  fp32 |grad| < 2^-14     : {below_norm:10,d} ({100*below_norm/block_total:5.2f} %)  [below fp16 smallest normal]")
print(f"  fp32 |grad| < 2^-24     : {below_sub:10,d} ({100*below_sub/block_total:5.2f} %)  [below fp16 smallest subnormal]")
print(f"  fp16 WITHOUT GradScaler : {z_fp16_noscale:10,d} exact-zero grads ({100*z_fp16_noscale/block_total:5.2f} %)")

if BF16_OK:
    m_bf = SmallGPT(**fp_cfg).to(DEVICE)
    m_bf.load_state_dict(m_fp.state_dict())
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        l_bf = F.cross_entropy(m_bf(x_pat).reshape(-1, fp_cfg["vocab_size"]), y_pat.reshape(-1))
    l_bf.backward()
    z_bf16 = sum((p.grad == 0).sum().item() for p in m_bf.blocks.parameters())
    print(f"  bf16 WITHOUT GradScaler : {z_bf16:10,d} exact-zero grads ({100*z_bf16/block_total:5.2f} %)")
    del m_bf

del m_fp, opt_fp, m_broken, x_pat, y_pat
clear_mem()

# %% [markdown]
# Symptom: zero errors, no `NaN`, yet a large share of the transformer's gradients silently turned
# into exact `0.0` in unscaled `fp16` — even more than the fraction of reference gradients below
# `2^-24`. Why is the zero fraction in `fp16` *higher* than the fraction of final `fp32` gradients
# below `2^-24`? Why does `bf16` need no scaler on the exact same batch? Fix the broken cell using
# `torch.amp.GradScaler` and verify that the zero-gradient fraction drops back to `0.00 %`.

# %% [markdown]
# ### 7b · Gradient accumulation without dividing the loss by `K`
#
# A colleague splits an effective batch of `16` into `K = 8` micro-batches of `2` and calls
# `loss.backward()` on each micro-batch, forgetting to divide `loss` by `8`.

# %%
clear_mem()
torch.manual_seed(7)
tiny_cfg = dict(vocab_size=128, seq_len=64, d_model=128, n_layer=4, n_head=4)
# Learnable synthetic task: repeating token pattern with slight per-sequence offset
x_7b = torch.stack([(torch.arange(64, device=DEVICE) + i) % 32 for i in range(16)])
y_7b = torch.roll(x_7b, -1, dims=1)

for mode in ("full_batch_16", "accum_8_scaled", "accum_8_UNSCALED"):
    torch.manual_seed(0)
    m_7b = SmallGPT(**tiny_cfg).to(DEVICE)
    opt_7b = torch.optim.SGD(m_7b.parameters(), lr=0.08)
    snaps = {}
    g0 = 0.0
    for step in range(26):
        opt_7b.zero_grad(set_to_none=True)
        if mode == "full_batch_16":
            loss = F.cross_entropy(m_7b(x_7b).reshape(-1, 128), y_7b.reshape(-1))
            loss.backward()
            step_loss = loss.item()
        else:
            step_loss = 0.0
            for k in range(8):
                sl = slice(k * 2, (k + 1) * 2)
                l = F.cross_entropy(m_7b(x_7b[sl]).reshape(-1, 128), y_7b[sl].reshape(-1))
                step_loss += l.item() / 8.0
                if mode == "accum_8_scaled":
                    (l / 8.0).backward()
                else:
                    l.backward()  # BUG: forgot to divide by K = 8
        gnorm = math.sqrt(sum(p.grad.pow(2).sum().item() for p in m_7b.parameters()))
        if step == 0:
            g0 = gnorm
        if step in (0, 5, 10, 15, 25):
            snaps[step] = step_loss
        opt_7b.step()
    print(f"7b {mode:17s} | step 0 |g|={g0:6.3f} | "
          f"loss@0={snaps[0]:.4f}  @5={snaps[5]:.4f}  @10={snaps[10]:.4f}  @15={snaps[15]:.4f}  @25={snaps[25]:.4f}")
    del m_7b, opt_7b

del x_7b, y_7b
clear_mem()

# %% [markdown]
# Symptom: `full_batch_16` and `accum_8_scaled` match to four decimal places, while
# `accum_8_UNSCALED` has a gradient norm `8×` larger and its loss is unstable: it spikes (about `9.8`
# around step 8), is still far above the correct run at step 10, and ends well behind it at step 25.
# Even the correct run is bumpy at `lr = 0.08`, so look at the whole trace, not one step.
# Why did forgetting `/ 8` act like multiplying `lr` by `8` under SGD? Now ask a subtler question:
# if you swap `SGD` for `AdamW`, does the bug disappear, or does it merely *hide*? Try it with and
# without `clip_grad_norm_(..., 1.0)` and compare both the losses and the printed norm. And is
# AdamW's weight decay affected at all? Test it.

# %% [markdown]
# ### 7c · Out of Memory (OOM): read the error and find the component that broke the budget
#
# Run our 29.7 M-parameter GPT in `fp32` at `B = 64, T = 512` on a 12 GB GPU. PyTorch raises
# `torch.OutOfMemoryError` and prints the exact allocation that failed.

# %%
if ON_GPU:
    clear_mem()
    try:
        m_oom = SmallGPT(**CFG).to(DEVICE)
        opt_oom = torch.optim.AdamW(m_oom.parameters(), lr=3e-4)
        x_oom = torch.randint(0, CFG["vocab_size"], (64, CFG["seq_len"]), device=DEVICE)
        y_oom = torch.randint(0, CFG["vocab_size"], (64, CFG["seq_len"]), device=DEVICE)
        loss_oom = F.cross_entropy(m_oom(x_oom).reshape(-1, CFG["vocab_size"]), y_oom.reshape(-1))
        loss_oom.backward()
        opt_oom.step()
        print("7c unexpectedly fit on this GPU (VRAM > 12 GB); increase batch_size to trigger OOM.")
    except torch.OutOfMemoryError as e:
        print("7c OutOfMemoryError:\n", e)
    finally:
        for name in ("m_oom", "opt_oom", "x_oom", "y_oom", "loss_oom"):
            if name in globals():
                del globals()[name]
        clear_mem()
else:
    print("7c (no CUDA GPU here; showing the book's RTX 3060 12 GB OOM message for fp32, B=64, T=512):")
    print(
        "  CUDA out of memory. Tried to allocate 1024.00 MiB. GPU 0 has a total capacity of 11.63 GiB "
        "of which 856.88 MiB is free. Including non-PyTorch memory, this process has 10.79 GiB memory "
        "in use. Of the allocated memory 10.40 GiB is allocated by PyTorch, and 246.47 MiB is "
        "reserved by PyTorch but unallocated."
    )

est_oom = estimate_memory_bytes(
    29_676_544, 8, 512, 64, 512, vocab_size=8192, n_head=8, precision="fp32", optimizer="adamw"
)
print("\n7c budget estimate for SmallGPT (29.7M, fp32, AdamW, B=64, T=512):")
for k in ("weights", "grads", "optimizer", "activations", "total"):
    print(f"  {k:12s}: {est_oom[k]/1e9:6.2f} GB ({est_oom[k]/1024**3:5.2f} GiB)")

# %% [markdown]
# Symptom: `Tried to allocate 1024.00 MiB` when `10.40 GiB` of `11.63 GiB` was already allocated.
# Using the model dimensions (`N = 29,676,544`, `B = 64`, `T = 512`, `d = 512`, `L = 8`,
# `V = 8,192`, `fp32`):
#
# 1. Which bucket (weights, gradients, optimizer state, or activations) consumed over 95 % of VRAM?
# 2. Several tensors in the forward/backward pass have size **exactly `1,024.00 MiB`**
#    (`1,073,741,824` bytes). Name them, and argue which one most likely failed (use the
#    `10.40 GiB` already allocated).
# 3. Name two different changes — neither changing the effective batch size of `64` nor shrinking
#    the model — that make this step fit with gigabytes to spare.

# %%
print(
    "Versions tested:",
    f"Python {platform.python_version()},",
    f"PyTorch {torch.__version__},",
    end=" ",
)
if ON_GPU:
    props = torch.cuda.get_device_properties(0)
    print(f"CUDA {torch.version.cuda}, {props.name} (cc {props.major}.{props.minor}),", end=" ")
try:
    import matplotlib
    print(f"matplotlib {matplotlib.__version__},", end=" ")
except ImportError:
    pass
print(f"{platform.system()} {platform.machine()} ({DEVICE})")
