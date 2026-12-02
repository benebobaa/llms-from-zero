# %% [markdown]
# # Lab 5.2 · A Scaling Law of Your Own
#
# **Goal:** train the Lab 3.3 GPT at six sizes, each for the same number of tokens, record the
# final validation loss, fit a straight line to the points on log-log axes with plain least
# squares, use that line to predict the loss of a size you have not trained yet, then train that
# size and see how wrong you were. On the way you check the `6 · N · D` rule against a real FLOP
# count, test what "tokens per parameter" means on your own grid of runs, and break the method
# three ways.
#
# **Runs on:** two settings. `reference` (the book's numbers): about 40 minutes of an RTX 3060 for
# the whole grid of 43 training runs. `quick`: a smaller sweep for a laptop CPU, five tiny sizes
# and a short context; the notebook prints how long it expects to take before it starts. Choose
# with `SCALING_SETTING` (`quick`, the default, or `reference`) and the device with
# `TINYGPT_DEVICE` (`cpu`, `mps`, `cuda`; default: the fastest one present). Install with
# `uv run --with torch --with tiktoken --with matplotlib jupyter lab`. The notebook downloads 120 MB
# of TinyStories itself (needs internet once), exactly like Lab 3.3.
#
# **Versions tested:** printed by the last cell.
#
# The model, the data and the training loop are Lab 3.3's, copied here so that this notebook runs
# on its own: the same GPT (tied output layer, pre-LayerNorm blocks), the same TinyStories slice
# (random 98 % / 2 % split of the stories, GPT-2 tokens renumbered to the ones that occur, `V = 19,040`),
# the same AdamW and cosine schedule. What changes is the *size* of the model and the *length*
# of the run. The cells that you do not need to read twice are marked "same as Lab 3.3".

# %%
import csv
import json
import math
import os
import pathlib
import platform
import time
import urllib.request
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as F

SETTING = os.environ.get("SCALING_SETTING", "quick")
assert SETTING in ("quick", "reference"), "SCALING_SETTING must be quick or reference"
SMOKE = os.environ.get("SCALING_SMOKE") == "1"                       # a 2-step dry run: checks the code, not the science
DEVICES = ["cpu"]
if torch.cuda.is_available():
    DEVICES.append("cuda")
if torch.backends.mps.is_available():
    DEVICES.append("mps")
DEVICE = os.environ.get("TINYGPT_DEVICE") or ("cuda" if "cuda" in DEVICES else "mps" if "mps" in DEVICES else "cpu")
if DEVICE == "cpu":
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
MACHINE = os.environ.get("TINYGPT_MACHINE") or (
    torch.cuda.get_device_name(0) if DEVICE == "cuda" else f"{platform.system()} {platform.machine()}")
print(f"PyTorch {torch.__version__} | tiktoken {tiktoken.__version__} | devices {DEVICES}")
print(f"setting = {SETTING}{' (SMOKE TEST)' if SMOKE else ''} | training device = {DEVICE} | machine = {MACHINE}")


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def out_dir():
    if SMOKE:                                                        # a dry run never touches the real CSVs
        d = pathlib.Path(".work") / "smoke"
        d.mkdir(parents=True, exist_ok=True)
        return d
    for candidate in (pathlib.Path("data"), pathlib.Path("../data")):
        if candidate.is_dir():
            d = candidate / "lab-5-2-scaling"
            d.mkdir(parents=True, exist_ok=True)
            return d
    return pathlib.Path(".")


def cache_dir():
    for candidate in (pathlib.Path(".work"), pathlib.Path("../.work")):
        if candidate.is_dir():
            return candidate
    return pathlib.Path(".")


def save_csv(name, fieldnames, rows):
    if SETTING == "quick":                                           # the two settings never overwrite each other's files
        name = name.replace(".csv", "-quick.csv")
    path = out_dir() / name
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("saved", path)

# %% [markdown]
# ## 1 · Predict first
#
# Write down your answers before running anything.
#
# 1. **The 6.** A transformer's training step does, per token, a forward pass, a backward pass
#    and an optimiser update. Ch 1.2 said the backward pass costs about twice the forward pass.
#    If the forward pass of one weight costs 2 operations per token (one multiply, one add),
#    how many operations per weight per token does a training step cost? Then: for `N`
#    weights and `D` training tokens, what is the compute `C`?
# 2. **Counting `N`.** One block has `12d² + 13d` weights (Lab 3.3). A model with `d = 64` and
#    2 blocks has how many *block* weights? The vocabulary here is `V = 19,040`: how many
#    weights does the token embedding (which is also the output layer) add? Which is bigger?
#    What does that do to `6 · N · D` if `N` counts only the block weights?
# 3. **The line.** You will train six sizes for the same `D` and plot validation loss against
#    `N` on log-log axes. If doubling `N` lowers the loss by 8 %, what is the slope of the
#    straight line, as a number (`log` of the loss ratio over `log` of 2)?
# 4. **Where it bends.** Do you expect the points to stay on one straight line from 0.1 million
#    to 10 million weights when `D` is the same for all sizes? Which end of the line do you
#    expect to bend first, and why? (Hint: what limits the *small* model, and what limits the
#    *big* one when the data is the same?)
# 5. **The prediction.** Name the size ratio at which you would still trust a prediction made
#    from the five smaller sizes: 2x, 10x or 100x beyond the largest you trained?
#
# ## 2 · The data (same as Lab 3.3)
#
# The first 120 MB of the TinyStories training file, cut into GPT-2 tokens, a random 98 % of the
# stories for training and the other 2 % for validation, tokens renumbered to the `V = 19,040`
# that occur. If you have run Lab 3.3 in this folder, the files are already in `.work/` and
# nothing is downloaded.

# %%
DATA_MB = 120
URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt"
RAW = cache_dir() / f"tinystories-train-head-{DATA_MB}mb.txt"
enc = tiktoken.get_encoding("gpt2")
EOT = enc.eot_token                                                  # 50256

TRAIN_BIN = cache_dir() / f"tinystories-{DATA_MB}mb-rsplit-train.uint16.bin"
VAL_BIN = cache_dir() / f"tinystories-{DATA_MB}mb-rsplit-val.uint16.bin"
VOCAB_JSON = cache_dir() / f"tinystories-{DATA_MB}mb-rsplit-vocab.json"
if not (TRAIN_BIN.exists() and VAL_BIN.exists() and VOCAB_JSON.exists()):
    if not RAW.exists():
        req = urllib.request.Request(URL, headers={"Range": f"bytes=0-{DATA_MB * 1_000_000 - 1}"})
        with urllib.request.urlopen(req, timeout=300) as r:
            RAW.write_bytes(r.read())
    text = RAW.read_bytes().decode("utf-8", errors="ignore")
    stories = [s.strip() for s in text.split("<|endoftext|>")][:-1]  # the last one is cut off
    del text
    cut = int(len(stories) * 0.98)
    order = np.random.default_rng(0).permutation(len(stories))      # a random split: the file's order is not random
    train_stories, val_stories = [stories[i] for i in order[:cut]], [stories[i] for i in order[cut:]]
    t0 = time.time()

    def to_array(story_list):                                        # GPT-2 ids, <eot> after every story
        parts = []
        for k in range(0, len(story_list), 20_000):                 # in chunks: Python lists of ints are big
            for p in enc.encode_ordinary_batch(story_list[k:k + 20_000], num_threads=8):
                parts.append(np.array(p + [EOT], dtype=np.uint16))
        return np.concatenate(parts)

    train_raw, val_raw = to_array(train_stories), to_array(val_stories)
    used = np.unique(np.concatenate([train_raw, val_raw]))           # the GPT-2 ids that occur, sorted
    remap = np.zeros(enc.n_vocab, dtype=np.uint16)
    remap[used] = np.arange(len(used), dtype=np.uint16)
    remap[train_raw].tofile(TRAIN_BIN)
    remap[val_raw].tofile(VAL_BIN)
    VOCAB_JSON.write_text(json.dumps({"stories": len(stories), "train_stories": cut, "gpt2_ids": used.tolist()}))
    print(f"tokenised {len(stories):,} stories in {time.time() - t0:.1f} s")
    del stories, train_stories, val_stories, train_raw, val_raw

train_data = np.fromfile(TRAIN_BIN, dtype=np.uint16)
val_data = np.fromfile(VAL_BIN, dtype=np.uint16)
meta = json.loads(VOCAB_JSON.read_text())
V = len(meta["gpt2_ids"])
print(f"train tokens {len(train_data):,}   validation tokens {len(val_data):,}   vocabulary used V = {V:,} (of 50,257)")
print(f"log V = {math.log(V):.4f}")

# %% [markdown]
# ## 3 · The model (same as Lab 3.3), now with a size knob
#
# Same GPT as Lab 3.3. The only new thing is how a size is described: a pair `(d_model, n_layer)`,
# with the number of heads set so that every head is 32 numbers wide (`n_head = d_model / 32`, but at
# least 2). Two ways of counting its weights matter in this lab:
#
# - `N`, the **non-embedding** parameters: the weights inside the blocks, `L · (12d² + 13d)`.
#   This is what Kaplan et al. (2020) count, and it is the `N` of `6 · N · D`.
# - `N_total`, all weights, including the token embedding (`V · d`, shared with the output layer),
#   the position embedding (`T · d`) and the last LayerNorm.
#
# With `V = 19,040` the embedding is huge next to a small model. Keep an eye on it.

# %%
@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 256
    n_layer: int = 4
    n_head: int = 4
    d_model: int = 128
    dropout: float = 0.0


class CausalSelfAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n_head = c.n_head
        self.qkv = nn.Linear(c.d_model, 3 * c.d_model)
        self.proj = nn.Linear(c.d_model, c.d_model)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.drop(self.proj(y.transpose(1, 2).reshape(B, T, C)))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(c.d_model), CausalSelfAttention(c)
        self.ln2 = nn.LayerNorm(c.d_model)
        self.mlp = nn.Sequential(nn.Linear(c.d_model, 4 * c.d_model), nn.GELU(),
                                 nn.Linear(4 * c.d_model, c.d_model), nn.Dropout(c.dropout))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.wte = nn.Embedding(c.vocab_size, c.d_model)
        self.wpe = nn.Embedding(c.block_size, c.d_model)
        self.drop = nn.Dropout(c.dropout)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.n_layer)])
        self.ln_f = nn.LayerNorm(c.d_model)
        self.lm_head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight                        # weight tying: one matrix, two jobs
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith("attn.proj.weight") or name.endswith("mlp.2.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * c.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.drop(self.wte(idx) + self.wpe(torch.arange(T, device=idx.device)))
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))
        loss = None if targets is None else F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss


def count_params(model):
    return sum(p.numel() for p in model.parameters())                # tied weights are counted once


def config_for(d, n_layer, T):
    return GPTConfig(vocab_size=V, block_size=T, n_layer=n_layer, n_head=max(2, d // 32), d_model=d)


def n_nonembedding(d, n_layer):
    return n_layer * (12 * d * d + 13 * d)


# %% [markdown]
# ## 4 · The sweep: sizes, budgets, learning rates
#
# Every run uses the same recipe as Lab 3.3: AdamW, `betas = (0.9, 0.95)`, weight decay 0.1 on
# matrices, gradient clipping at 1.0, linear warm-up then cosine decay to a tenth of the peak.
# The cosine decay always ends exactly at the last step, so **each token budget is its own run**:
# you cannot read "the loss after fewer tokens" off the middle of a longer run (Ch 5.2 explains why).
#
# - `SIZES`: the sizes you fit. `TEST`: the size you hold back and predict.
# - `FRACTIONS`: token budgets as fractions of the full budget `D`. The main sweep uses the full
#   budget (`D`) for every size. The other fractions are used for the learning-rate probe and for
#   the "tokens per parameter" grid in section 8.
# - **Learning rate.** A fixed learning rate would favour some sizes: small models like a larger
#   one. So for every size the notebook first tries several peak rates on the shortest budget
#   and keeps the best one for the longer runs. This is an honest cost: it is a few percent
#   extra compute, and it is not perfect (the best rate for a short run need not be the best
#   for a long one).
# - **Seeds.** The full-budget runs are repeated with a second seed. The gap between the two
#   seeds is the noise floor of the whole experiment: a difference between sizes smaller than
#   that tells you nothing.
# - **Sampling.** A batch is 64 windows that start at random positions, drawn with replacement. The full
#   budget is 0.87 times the number of training tokens, but it is not a clean pass: about 42 % of the training
#   tokens are never read and about 22 % are read twice or more (`data/lab-5-2-scaling/reruns/sampling_coverage.py`).
# - **Evaluation.** The final validation loss is measured on non-overlapping windows covering the
#   validation set (the same windows for every run), not on a sample.

# %%
REFERENCE = dict(T=256, batch=64, base_steps=1500, fractions=[0.25, 0.5, 1.0],
                 lrs=[1e-3, 2e-3, 4e-3, 8e-3], seeds=[1337, 1338],
                 sizes=[(64, 2), (96, 3), (128, 4), (192, 5), (256, 6)], test=(320, 8), eval_windows=None)
QUICK = dict(T=128, batch=16, base_steps=500, fractions=[0.25, 1.0],
             lrs=[3e-3], seeds=[1337],
             sizes=[(32, 2), (48, 2), (64, 2), (96, 2)], test=(128, 3), eval_windows=600)
CFG = REFERENCE if SETTING == "reference" else QUICK
T, BATCH = CFG["T"], CFG["batch"]
if SMOKE:
    CFG = dict(CFG, base_steps=8, fractions=[0.25, 1.0], lrs=CFG["lrs"][:1], seeds=CFG["seeds"][:1], eval_windows=16)
STEPS_FULL = CFG["base_steps"]
D_FULL = STEPS_FULL * BATCH * T                                      # tokens in the full budget
ALL_SIZES = CFG["sizes"] + [CFG["test"]]
WEIGHT_DECAY, GRAD_CLIP, MIN_LR_RATIO = 0.1, 1.0, 0.1

print(f"context T = {T}, batch = {BATCH} windows = {BATCH * T:,} tokens per step")
print(f"full budget D = {STEPS_FULL} steps = {D_FULL:,} tokens = {D_FULL / len(train_data):.2f} passes over the training set")
print(f"{'size (d, L)':>12} {'N (blocks)':>12} {'N_total':>12} {'6·N·D (FLOP)':>14}")
for d_, L_ in ALL_SIZES:
    m_ = GPT(config_for(d_, L_, T))
    print(f"{f'({d_}, {L_})':>12} {n_nonembedding(d_, L_):>12,} {count_params(m_):>12,} {6 * n_nonembedding(d_, L_) * D_FULL:>14.3e}")
    assert count_params(m_) == V * d_ + T * d_ + n_nonembedding(d_, L_) + 2 * d_
del m_

# %% [markdown]
# ### Where do the FLOPs go? Checking `6 · N · D`
#
# `6 · N · D` is a rule of thumb. Before we build a law on it, count the real thing:
# PyTorch's `FlopCounterMode` counts the operations of every matrix product in one forward and
# backward pass (`2·m·n·k` for an `m×k` times `k×n` product, attention included). We compare it
# per token with four candidates: `6 N` (blocks only), `6 (N + V·d)` (add the output matrix, a
# real matrix product), and the same plus the attention scores `12 · L · d · T`. The counter's own
# content is `6 (12 L d² + V d) + 14 L d T`: it charges attention 14 (the fused backward recomputes the
# scores), skips the biases and LayerNorm weights, and ignores the causal mask. So the match with the
# last column is within about 1 % partly because two small differences cancel
# (`data/lab-5-2-scaling/reruns/flop_structure.py`).

# %%
from torch.utils.flop_counter import FlopCounterMode


def counted_flops_per_token(d, n_layer):
    torch.manual_seed(0)
    m = GPT(config_for(d, n_layer, T))
    x = torch.randint(0, V, (2, T))
    with FlopCounterMode(display=False) as fc:
        _, loss = m(x, x)
        loss.backward()
    return fc.get_total_flops() / (2 * T)


flop_rows = []
COUNTED = {}
print(f"{'size':>10} {'counted':>12} {'6N':>12} {'6(N+Vd)':>12} {'+attention':>12} {'counted / 6N':>13}")
for d_, L_ in ALL_SIZES:
    n_ = n_nonembedding(d_, L_)
    counted = counted_flops_per_token(d_, L_)
    COUNTED[(d_, L_)] = counted
    six_n, six_nv = 6 * n_, 6 * (n_ + V * d_)
    full = six_nv + 12 * L_ * d_ * T
    flop_rows.append({"d_model": d_, "n_layer": L_, "n_blocks": n_, "counted_per_token": counted, "six_n": six_n,
                      "six_n_plus_head": six_nv, "six_n_plus_head_plus_attention": full,
                      "counted_over_six_n": round(counted / six_n, 4)})
    print(f"{f'({d_}, {L_})':>10} {counted:>12,.0f} {six_n:>12,} {six_nv:>12,} {full:>12,} {counted / six_n:>13.2f}")
save_csv("flop-check.csv", list(flop_rows[0]), flop_rows)

# %% [markdown]
# ## 5 · Build: one training run, as a function
#
# `train_run(d, n_layer, steps, lr, seed)` builds the model from the same seed, trains for
# `steps` steps and returns the numbers a scaling study needs: the final validation loss on the
# whole validation set, the training loss on 256 fixed training windows, the number of tokens
# seen and the time. Results are appended to a CSV as they arrive, and a run that is already in
# the CSV is skipped, so a crashed or interrupted sweep resumes where it stopped.

# %%
def autocast_for(device):                                            # bf16 on the GPU, float32 elsewhere
    return torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()


def lr_at(step, max_lr, warmup, total):
    if step < warmup:
        return max_lr * (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return max_lr * (MIN_LR_RATIO + (1 - MIN_LR_RATIO) * 0.5 * (1 + math.cos(math.pi * p)))


def get_batch(data, batch, gen, device):
    ix = torch.randint(0, len(data) - T - 1, (batch,), generator=gen).tolist()
    x = torch.from_numpy(np.stack([data[i:i + T] for i in ix]).astype(np.int64))
    y = torch.from_numpy(np.stack([data[i + 1:i + 1 + T] for i in ix]).astype(np.int64))
    return x.to(device), y.to(device)


def eval_windows(data, n=None, seed=22):
    """n=None: every non-overlapping window of the set; else n random windows with a fixed seed."""
    if n is None:
        starts = np.arange(0, len(data) - T - 1, T)
    else:
        g = torch.Generator().manual_seed(seed)
        starts = torch.randint(0, len(data) - T - 1, (n,), generator=g).numpy()
    x = torch.from_numpy(np.stack([data[i:i + T] for i in starts]).astype(np.int64))
    y = torch.from_numpy(np.stack([data[i + 1:i + 1 + T] for i in starts]).astype(np.int64))
    return x, y


@torch.no_grad()
def eval_loss(model, xy, device, chunk=64):
    model.eval()
    x, y = xy
    total = 0.0
    for i in range(0, len(x), chunk):
        with autocast_for(device):
            _, loss = model(x[i:i + chunk].to(device), y[i:i + chunk].to(device))
        total += loss.item() * len(x[i:i + chunk])
    model.train()
    return total / len(x)


EV_VAL = eval_windows(val_data, CFG["eval_windows"])
EV_TRAIN = eval_windows(train_data, 256, seed=11)
print(f"validation windows: {len(EV_VAL[0]):,} of {T} tokens = {len(EV_VAL[0]) * T:,} tokens (all of the validation set when not reduced)")

RUN_FIELDS = ["setting", "d_model", "n_layer", "n_head", "n_blocks", "n_total", "steps", "batch", "context", "tokens_D",
              "fraction", "max_lr", "seed", "flops_6nd", "val_loss", "train_loss", "diverged", "train_s", "tokens_per_s",
              "device", "machine"]
RUNS_CSV = out_dir() / f"runs-{SETTING}.csv"


def load_runs():
    if RUNS_CSV.exists():
        with RUNS_CSV.open() as f:
            return list(csv.DictReader(f))
    return []


def run_key(d, n_layer, steps, lr, seed):
    return (int(d), int(n_layer), int(steps), f"{float(lr):.0e}", int(seed))


def train_run(d, n_layer, steps, lr, seed, device=DEVICE):
    cached = {run_key(r["d_model"], r["n_layer"], r["steps"], r["max_lr"], r["seed"]): r for r in load_runs()}
    key = run_key(d, n_layer, steps, lr, seed)
    if key in cached:
        return {k: (float(v) if k in ("val_loss", "train_loss") else v) for k, v in cached[key].items()}
    torch.manual_seed(seed)
    cfg = config_for(d, n_layer, T)
    model = GPT(cfg).to(device)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": WEIGHT_DECAY}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=lr, betas=(0.9, 0.95))
    gen = torch.Generator().manual_seed(seed)
    warmup = max(10, int(0.04 * steps))
    diverged = False
    sync(device)
    t0 = time.time()
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, lr, warmup, steps)
        x, y = get_batch(train_data, BATCH, gen, device)
        with autocast_for(device):
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()
        if step % 50 == 0 and not math.isfinite(loss.item()):
            diverged = True
            break
    sync(device)
    train_s = time.time() - t0
    val = eval_loss(model, EV_VAL, device)
    trn = eval_loss(model, EV_TRAIN, device)
    n_ = n_nonembedding(d, n_layer)
    tokens = steps * BATCH * T
    row = {"setting": SETTING, "d_model": d, "n_layer": n_layer, "n_head": cfg.n_head, "n_blocks": n_, "n_total": count_params(model),
           "steps": steps, "batch": BATCH, "context": T, "tokens_D": tokens, "fraction": round(steps / STEPS_FULL, 4),
           "max_lr": f"{lr:.0e}", "seed": seed, "flops_6nd": 6 * n_ * tokens, "val_loss": round(val, 5) if math.isfinite(val) else "nan",
           "train_loss": round(trn, 5) if math.isfinite(trn) else "nan", "diverged": int(diverged or not math.isfinite(val)),
           "train_s": round(train_s, 1), "tokens_per_s": round(tokens / train_s), "device": device, "machine": MACHINE}
    new = not RUNS_CSV.exists()
    with RUNS_CSV.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RUN_FIELDS, lineterminator="\n")
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"  ({d:3d},{n_layer}) steps {steps:5d} lr {lr:.0e} seed {seed}: val {val:.4f} train {trn:.4f}  {train_s:6.1f} s  {tokens / train_s:,.0f} tok/s")
    return {**row, "val_loss": val, "train_loss": trn}

# %% [markdown]
# ### Check the run function once
#
# Before the sweep, one cheap run: a few steps of the smallest size must start near `log V`
# (Lab 3.3) and a longer run must end well below it. A sweep built on a broken run function
# would produce a beautiful, wrong line.

# %%
d0, L0 = CFG["sizes"][0]
probe_steps = 40 if not SMOKE else 4
t_chk = time.time()
quick_check = train_run(d0, L0, probe_steps, CFG["lrs"][0], 0)
print(f"{probe_steps} steps of ({d0}, {L0}): val loss {quick_check['val_loss']:.4f}   (log V = {math.log(V):.4f})   "
      f"{time.time() - t_chk:.1f} s")
assert quick_check["val_loss"] < math.log(V), "a trained model must beat the uniform guess"

# %% [markdown]
# ### Learning-rate probe
#
# For each size, the shortest budget (a quarter of `D`) with each candidate peak learning rate.
# The best one per size is used for all longer runs of that size. A rate at the edge of the
# range (the smallest or the largest) means the true optimum may lie outside it: the notebook says so.

# %%
FR = CFG["fractions"]
steps_of = {f: max(2, int(round(STEPS_FULL * f))) for f in FR}
probe_f = FR[0]
print(f"learning-rate probe: {len(CFG['lrs'])} rates x {len(ALL_SIZES)} sizes x {steps_of[probe_f]} steps")
best_lr = {}
probe_rows = []
for d_, L_ in ALL_SIZES:
    results = []
    for lr in CFG["lrs"]:
        r = train_run(d_, L_, steps_of[probe_f], lr, CFG["seeds"][0])
        loss = r["val_loss"] if math.isfinite(r["val_loss"]) and not int(r["diverged"]) else float("inf")
        results.append((loss, lr))
        probe_rows.append({"d_model": d_, "n_layer": L_, "max_lr": lr, "steps": steps_of[probe_f],
                           "val_loss": "nan" if loss == float("inf") else round(loss, 5)})
    best_lr[(d_, L_)] = min(results)[1]
    edge = " (EDGE of the range)" if len(CFG["lrs"]) > 1 and best_lr[(d_, L_)] in (CFG["lrs"][0], CFG["lrs"][-1]) else ""
    print(f"({d_:3d}, {L_}): best peak lr {best_lr[(d_, L_)]:.0e}{edge}")
save_csv("lr-probe.csv", ["d_model", "n_layer", "max_lr", "steps", "val_loss"], probe_rows)

# %% [markdown]
# ### The sweep
#
# Now the main runs: every size (including the held-back test size) at the budgets in `FRACTIONS`,
# each with its best learning rate; the full budget with every seed. The test size is trained
# in the same loop but **not used in any fit** until section 7.

# %%
t_sweep = time.time()
for d_, L_ in ALL_SIZES:
    for f in FR:
        for seed in (CFG["seeds"] if f == FR[-1] else CFG["seeds"][:1]):
            train_run(d_, L_, steps_of[f], best_lr[(d_, L_)], seed)
print(f"sweep done in {time.time() - t_sweep:.0f} s (cached runs cost nothing)")

all_runs = []
for r in load_runs():
    r = dict(r)
    for k in ("d_model", "n_layer", "n_blocks", "n_total", "steps", "tokens_D", "seed", "diverged"):
        r[k] = int(r[k])
    for k in ("fraction", "max_lr", "val_loss", "train_loss", "flops_6nd", "train_s"):
        r[k] = float(r[k])
    all_runs.append(r)

# %% [markdown]
# ## 6 · The table, and the law
#
# One row per size at the full budget: the mean over seeds of the final validation loss, and
# the gap between seeds. Then the fit. The method is the one you can do on paper:
# take the logarithm of both axes; if the points lie on a line, `log L = log a − α · log N`,
# i.e. `L = a · N^(−α)`. Least squares on the logs is one call to `np.linalg.lstsq`.

# %%
def full_budget_rows(size):
    return [r for r in all_runs if (r["d_model"], r["n_layer"]) == size and r["steps"] == STEPS_FULL
            and f"{r['max_lr']:.0e}" == f"{best_lr[size]:.0e}" and not r["diverged"]]


table = []
for size in ALL_SIZES:
    rs = full_budget_rows(size)
    vals = [r["val_loss"] for r in rs]
    table.append({"d_model": size[0], "n_layer": size[1], "n_blocks": n_nonembedding(*size), "n_total": rs[0]["n_total"],
                  "tokens_D": rs[0]["tokens_D"], "flops_6nd": rs[0]["flops_6nd"],
                  "flops_counted": COUNTED[size] * rs[0]["tokens_D"], "best_lr": f"{best_lr[size]:.0e}",
                  "n_seeds": len(vals), "val_loss": float(np.mean(vals)),
                  "seed_gap": float(max(vals) - min(vals)) if len(vals) > 1 else float("nan"),
                  "is_test": int(size == CFG["test"])})
print(f"{'size':>10} {'N blocks':>10} {'N total':>10} {'D tokens':>12} {'6·N·D':>11} {'counted':>11} {'lr':>6} {'val loss':>9} {'seed gap':>9}")
for r in table:
    print(f"{f'({r['d_model']},{r['n_layer']})':>10} {r['n_blocks']:>10,} {r['n_total']:>10,} {r['tokens_D']:>12,} "
          f"{r['flops_6nd']:>11.3e} {r['flops_counted']:>11.3e} {r['best_lr']:>6} {r['val_loss']:>9.4f} {r['seed_gap']:>9.4f}"
          f"{'   <- held back' if r['is_test'] else ''}")
save_csv("sweep.csv", list(table[0]), [{**r, "val_loss": round(r["val_loss"], 5),
                                         "seed_gap": "" if math.isnan(r["seed_gap"]) else round(r["seed_gap"], 5)} for r in table])

train_rows = [r for r in table if not r["is_test"]]
test_row = next(r for r in table if r["is_test"])


def fit_power_law(n, loss):
    """least squares on the logs: log L = intercept + slope * log N  ->  L = exp(intercept) * N**slope"""
    A = np.column_stack([np.log(n), np.ones(len(n))])
    (slope, intercept), *_ = np.linalg.lstsq(A, np.log(loss), rcond=None)
    pred_log = A @ np.array([slope, intercept])
    ss_res = float(np.sum((np.log(loss) - pred_log) ** 2))
    ss_tot = float(np.sum((np.log(loss) - np.log(loss).mean()) ** 2))
    return float(slope), float(intercept), 1 - ss_res / ss_tot


def predict(slope, intercept, n):
    return float(np.exp(intercept) * np.asarray(n, dtype=float) ** slope)


fits = {}
for label, key in (("N (blocks only)", "n_blocks"), ("N_total (all weights)", "n_total"), ("compute, counted FLOPs", "flops_counted")):
    n_fit = np.array([r[key] for r in train_rows], float)
    l_fit = np.array([r["val_loss"] for r in train_rows], float)
    slope, intercept, r2 = fit_power_law(n_fit, l_fit)
    fits[key] = (slope, intercept, r2)
    print(f"fit L = a · x^slope on {label:<24}: slope {slope:+.4f}  a = {math.exp(intercept):.4f}  R² (log space) = {r2:.4f}")

# %% [markdown]
# ## 7 · Predict, then check
#
# Use the line fitted on the five smaller sizes to predict the loss of the size we held back,
# before looking at its measured loss. Then compare: the error in nats, in percent, and
# next to the seed gap (the noise).

# %%
pred_rows = []
for label, key in (("N (blocks only)", "n_blocks"), ("N_total (all weights)", "n_total"), ("compute, counted FLOPs", "flops_counted")):
    slope, intercept, r2 = fits[key]
    pred = predict(slope, intercept, test_row[key])
    err = pred - test_row["val_loss"]
    largest = max(r[key] for r in train_rows)
    pred_rows.append({"fitted_on": label, "slope": round(slope, 5), "r2_log": round(r2, 5), "x_test": test_row[key],
                      "x_over_largest_fit": round(test_row[key] / largest, 3), "predicted_loss": round(pred, 5),
                      "measured_loss": round(test_row["val_loss"], 5), "error_nats": round(err, 5),
                      "error_percent": round(100 * err / test_row["val_loss"], 3)})
    print(f"{label:<23}: predicted {pred:.4f}  measured {test_row['val_loss']:.4f}  error {err:+.4f} nats "
          f"({100 * err / test_row['val_loss']:+.2f} %)   test size is {test_row[key] / largest:.2f}x the largest fitted")
print(f"seed gap at the largest fitted sizes: {[round(r['seed_gap'], 4) for r in train_rows[-2:]]}   "
      f"at the test size: {test_row['seed_gap']:.4f}")
save_csv("prediction.csv", list(pred_rows[0]), pred_rows)

# %% [markdown]
# ### Is it really a power law? The residuals
#
# A straight line on log-log axes can hide a bend. Print how far each *fitted* point sits from
# the line (in percent of the fitted line: `(measured - line) / line`; the prediction error above divides by the
# measured loss instead). A pattern (positive, then negative, then positive)
# is a bend; random signs of the size of the seed gap are noise.

# %%
slope, intercept, r2 = fits["n_blocks"]
res_rows = []
for r in table:
    pred = predict(slope, intercept, r["n_blocks"])
    res_rows.append({"d_model": r["d_model"], "n_layer": r["n_layer"], "n_blocks": r["n_blocks"], "val_loss": round(r["val_loss"], 5),
                     "line": round(pred, 5), "residual_percent": round(100 * (r["val_loss"] - pred) / pred, 3), "is_test": r["is_test"]})
    print(f"({r['d_model']:3d},{r['n_layer']}) N {r['n_blocks']:>10,}  measured {r['val_loss']:.4f}  line {pred:.4f}  "
          f"{100 * (r['val_loss'] - pred) / pred:+6.2f} %{'  (test, not fitted)' if r['is_test'] else ''}")
save_csv("residuals.csv", list(res_rows[0]), res_rows)

# %% [markdown]
# ### How much did the learning-rate probe matter?
#
# The probe tries rates a factor of two apart, and loss is not smooth in the learning rate (at a
# rate that is too high, a run can collapse). Redo the fit with **one** rate for every size (the
# second rate of the list, `FIXED_LR`) and compare it with the tuned fit. Both use only the first
# seed, so that the comparison is like for like.

# %%
FIXED_LR = CFG["lrs"][1] if len(CFG["lrs"]) > 1 else CFG["lrs"][0]
fixed_rows = []
for size in ALL_SIZES:
    tuned = train_run(*size, STEPS_FULL, best_lr[size], CFG["seeds"][0])
    fixed = train_run(*size, STEPS_FULL, FIXED_LR, CFG["seeds"][0])
    fixed_rows.append({"d_model": size[0], "n_layer": size[1], "n_blocks": n_nonembedding(*size), "tuned_lr": f"{best_lr[size]:.0e}",
                       "tuned_loss": round(float(tuned["val_loss"]), 5), "fixed_lr": f"{FIXED_LR:.0e}", "fixed_loss": round(float(fixed["val_loss"]), 5)})
cmp_rows = []
for label, key in (("tuned rate per size", "tuned_loss"), (f"one rate ({FIXED_LR:.0e})", "fixed_loss")):
    n_f = np.array([r["n_blocks"] for r in fixed_rows[:-1]], float)
    l_f = np.array([r[key] for r in fixed_rows[:-1]], float)
    sl, ic, r2_ = fit_power_law(n_f, l_f)
    pr = predict(sl, ic, fixed_rows[-1]["n_blocks"])
    ms = fixed_rows[-1][key]
    cmp_rows.append({"rates": label, "slope": round(sl, 4), "r2_log": round(r2_, 4), "predicted_test": round(pr, 4),
                     "measured_test": ms, "error_percent": round(100 * (pr - ms) / ms, 2)})
    print(f"{label:<22}: slope {sl:+.4f}  R² {r2_:.4f}  predicted {pr:.4f}  measured {ms:.4f}  error {100 * (pr - ms) / ms:+.2f} %")
print("loss per size, tuned vs one rate:", [(r["tuned_lr"], r["tuned_loss"], r["fixed_loss"]) for r in fixed_rows])
save_csv("fixed-lr.csv", list(fixed_rows[0]), fixed_rows)
save_csv("fixed-lr-fit.csv", list(cmp_rows[0]), cmp_rows)

# %% [markdown]
# ## 8 · Tokens per parameter: the grid
#
# The sweep held `D` fixed, so it says how loss falls with `N` *at that D*. Chinchilla asks a
# different question: for a fixed *compute*, which `(N, D)` is best? Your grid has the answer in
# miniature: every size at every budget in `FRACTIONS`. A cell is on the **efficient frontier** if no other
# cell reaches a lower loss with no more compute. Compute here is the *counted* FLOPs of section 4
# (per-token count times `D`), because at this scale `6 · N · D` with block weights alone misses most of the work. Print the frontier with its tokens per parameter,
# `D / N` for the blocks and `D / N_total`. (This is only as good as the grid: with so few
# sizes and budgets the frontier is a coarse picture, and the learning rate was tuned on the shortest budget only.)

# %%
grid = [r for r in all_runs if f"{r['max_lr']:.0e}" == f"{best_lr[(r['d_model'], r['n_layer'])]:.0e}" and not r["diverged"]
        and r["seed"] == CFG["seeds"][0]]
for r in grid:
    r["flops_counted"] = COUNTED[(r["d_model"], r["n_layer"])] * r["tokens_D"]
grid.sort(key=lambda r: r["flops_counted"])
frontier_rows = []
best_so_far = float("inf")
for r in grid:
    on = r["val_loss"] < best_so_far
    best_so_far = min(best_so_far, r["val_loss"])
    frontier_rows.append({"d_model": r["d_model"], "n_layer": r["n_layer"], "n_blocks": r["n_blocks"], "n_total": r["n_total"],
                          "tokens_D": r["tokens_D"], "fraction": r["fraction"], "flops_6nd": r["flops_6nd"],
                          "flops_counted": r["flops_counted"], "val_loss": round(r["val_loss"], 5), "tokens_per_param_blocks": round(r["tokens_D"] / r["n_blocks"], 1),
                          "tokens_per_param_total": round(r["tokens_D"] / r["n_total"], 1), "on_frontier": int(on)})
print(f"{'size':>9} {'fraction':>8} {'counted FLOP':>12} {'val':>7} {'D/N blocks':>10} {'D/N total':>10}  frontier")
for r in frontier_rows:
    print(f"{f'({r['d_model']},{r['n_layer']})':>9} {r['fraction']:>8} {r['flops_counted']:>12.2e} {r['val_loss']:>7.4f} "
          f"{r['tokens_per_param_blocks']:>10.1f} {r['tokens_per_param_total']:>10.1f}  {'*' if r['on_frontier'] else ''}")
save_csv("grid.csv", list(frontier_rows[0]), frontier_rows)

by_budget = {}
for r in grid:
    by_budget.setdefault(r["fraction"], []).append(r)
print("\nbest size at each budget (equal tokens, NOT equal compute: a bigger model learns more from the same tokens):")
best_rows = []
for f_, rs in sorted(by_budget.items()):
    b = min(rs, key=lambda r: r["val_loss"])
    best_rows.append({"fraction": f_, "tokens_D": b["tokens_D"], "best_d_model": b["d_model"], "best_n_layer": b["n_layer"],
                      "best_n_blocks": b["n_blocks"], "val_loss": round(b["val_loss"], 5),
                      "tokens_per_param_blocks": round(b["tokens_D"] / b["n_blocks"], 1)})
    print(f"  D = {b['tokens_D']:>12,} ({f_:.2f} of full): best size ({b['d_model']},{b['n_layer']}), N = {b['n_blocks']:,}, "
          f"loss {b['val_loss']:.4f}, D/N = {b['tokens_D'] / b['n_blocks']:.1f}")
save_csv("best-size-per-budget.csv", list(best_rows[0]), best_rows)

# %% [markdown]
# ### Same compute, different split
#
# `best-size-per-budget` compares sizes at the *same number of tokens*, and there the bigger model
# is always at least as good: it learns more from each token. Chinchilla's question is about the
# *same compute*. Find every pair of cells whose counted compute is within 20 % of each other but
# whose sizes differ, and see whether the larger model on fewer tokens or the smaller model on
# more tokens has the lower loss. Within 20 % is not equal: print the compute ratio of each pair, and note
# that in most pairs the smaller model has the *larger* compute. Interpolating its loss to the bigger model's
# compute (log-log, between its neighbouring budgets) changes one verdict
# (`data/lab-5-2-scaling/reruns/csv_arithmetic.py`).

# %%
pairs = []
for i, a in enumerate(grid):
    for b in grid[i + 1:]:
        if (a["d_model"], a["n_layer"]) != (b["d_model"], b["n_layer"]) and b["flops_counted"] / a["flops_counted"] <= 1.2:
            big, small = (a, b) if a["n_blocks"] > b["n_blocks"] else (b, a)
            pairs.append({"small": f"({small['d_model']},{small['n_layer']}) f={small['fraction']}", "big": f"({big['d_model']},{big['n_layer']}) f={big['fraction']}",
                          "compute_small": f"{small['flops_counted']:.3e}", "compute_big": f"{big['flops_counted']:.3e}",
                          "tokens_small": small["tokens_D"], "tokens_big": big["tokens_D"],
                          "loss_small": round(small["val_loss"], 4), "loss_big": round(big["val_loss"], 4),
                          "winner": "small, more tokens" if small["val_loss"] < big["val_loss"] else "big, fewer tokens"})
for r in pairs:
    print(f"{r['small']:>18} loss {r['loss_small']:.4f} ({r['compute_small']})  vs  {r['big']:>18} loss {r['loss_big']:.4f} ({r['compute_big']})  -> {r['winner']}")
wins = sum(r["winner"].startswith("small") for r in pairs)
print(f"{wins} of {len(pairs)} matched-compute pairs are won by the smaller model on more tokens")
if pairs:
    save_csv("matched-compute.csv", list(pairs[0]), pairs)

# %% [markdown]
# ## Checkpoint
#
# The notebook prints the table of section 6, the fits and the prediction of section 7, and
# the frontier of section 8. Your numbers will differ in the last digits and a little more if
# your hardware or PyTorch version differs; the **shape** must be the same: loss falls steadily
# with size, the fitted slope is negative, and the prediction for the held-back size is off by a
# small fraction of the loss. Compare your values with the lab page.
#
# ## Explore
#
# | knob | try | question |
# | --- | --- | --- |
# | `fractions` | add `2.0` (needs `base_steps` and data for a second pass) | does the loss keep falling for the big sizes once they get more tokens? Which end of the line moves most? |
# | `lrs` | use one fixed rate for all sizes (`lrs=[2e-3]`) | which sizes get worse, and does the fitted slope change? |
# | `seeds` | add a third seed | how large is the noise next to the gap between neighbouring sizes? |
# | fit on `n_total` instead of `n_blocks` | compare the two slopes and the two prediction errors in section 7 | which count gives the straighter line at this scale, and why would it not at GPT-3 scale? |
# | fit only the three smallest sizes | predict the next two | how fast does the error grow with the distance to extrapolate? |
# | add a size with `d = 64`, `L = 8` (deep and thin) | where does it fall relative to the line? | is `N` alone enough to predict the loss, or does the shape matter too? |
# | `block_size` | halve it | what does the model lose, and does `6 · N · D` still count the compute? |

# %% [markdown]
# ## Failure playground
#
# Three things that go wrong in real scaling studies. Each cell below is broken on purpose. Run
# it, read the symptom, answer the questions in your notebook, then fix it. The cells use the
# measurements above (no new training), and each prints its symptom instead of raising.
#
# ### 9a · The confounded sweep
#
# *The story:* a colleague trained the small sizes for the full budget and, to save time, the large
# sizes for a quarter of it ("they converge faster anyway"), then fitted loss against `N`.
#
# **Questions:** (1) Is the fitted slope the one from section 6? Which direction did it move?
# (2) What does the line predict for the held-back size, and how wrong is it? (3) Which variable
# changed together with `N`? (4) Write the one-line rule for a sweep that fits only `N`.

# %%
small = [s for s in CFG["sizes"][:len(CFG["sizes"]) // 2 + 1]]
conf_rows = []
for size in CFG["sizes"]:
    f_ = FR[-1] if size in small else FR[0]
    rs = [r for r in grid if (r["d_model"], r["n_layer"]) == size and r["fraction"] == f_]
    conf_rows.append({"n_blocks": n_nonembedding(*size), "val_loss": rs[0]["val_loss"], "fraction": f_})
n_c = np.array([r["n_blocks"] for r in conf_rows], float)
l_c = np.array([r["val_loss"] for r in conf_rows], float)
s_c, i_c, r2_c = fit_power_law(n_c, l_c)
p_c = predict(s_c, i_c, test_row["n_blocks"])
print(f"budget fractions used per size: {[r['fraction'] for r in conf_rows]}")
print(f"confounded fit: slope {s_c:+.4f}  (clean fit: {fits['n_blocks'][0]:+.4f})   R² {r2_c:.4f}")
print(f"prediction for the held-back size: {p_c:.4f}   measured {test_row['val_loss']:.4f}   "
      f"error {p_c - test_row['val_loss']:+.4f} nats ({100 * (p_c - test_row['val_loss']) / test_row['val_loss']:+.1f} %)")
save_csv("failure-confounded.csv", ["n_blocks", "val_loss", "fraction"], conf_rows)

# %% [markdown]
# ### 9b · The straight line in linear space
#
# *The story:* a script fits `loss = a · N + b` with `np.polyfit` on the raw numbers ("it looks
# nearly straight when I plot it").
#
# **Questions:** (1) How well does it fit the points it was given? (2) What loss does it predict at
# the held-back size, and at 100 times the largest size? Is that possible for a cross-entropy
# loss? (3) Why does a power law become a straight line only on log-log axes? (4) Which end of
# the data decides this fit, and why?

# %%
n_l = np.array([r["n_blocks"] for r in train_rows], float)
l_l = np.array([r["val_loss"] for r in train_rows], float)
a_l, b_l = np.polyfit(n_l, l_l, 1)                                   # <- the bug: linear space
fitted_l = a_l * n_l + b_l
print(f"linear fit: loss = {a_l:.3e} · N + {b_l:.4f}")
print("fit to the training sizes (measured -> line):", ", ".join(f"{m:.3f}->{p:.3f}" for m, p in zip(l_l, fitted_l)))
for label, n_new in (("held-back size", test_row["n_blocks"]), ("100x the largest fitted size", 100 * n_l.max())):
    print(f"  at {label} (N = {n_new:,.0f}): linear line says {a_l * n_new + b_l:.3f}", end="")
    print(f"   measured {test_row['val_loss']:.3f}" if label == "held-back size" else "   (no measurement; log V = %.3f)" % math.log(V))
save_csv("failure-linear-space.csv", ["n_blocks", "val_loss", "linear_line"],
         [{"n_blocks": int(n), "val_loss": round(m, 5), "linear_line": round(p, 5)} for n, m, p in zip(n_l, l_l, fitted_l)])

# %% [markdown]
# ### 9c · Extrapolating too far
#
# *The story:* a plan says "fit the three smallest sizes, then predict everything bigger, up to a model
# 1,000 times larger".
#
# **Questions:** (1) How does the prediction error change as the size you predict moves
# away from the sizes you fitted? (2) Is it a *random* error or does it have a sign? What does that
# say about the shape of the real curve? (3) What would you add to the model of the curve to
# fix the sign? (4) How far past your largest size would you trust a prediction, given these numbers?
# (5) One of the three fitted sizes used a different learning rate from the others. Fit the same three
# sizes on the one-rate losses of `fixed-lr.csv`: how much of the error is still there?

# %%
ex_rows = []
n_all = np.array([r["n_blocks"] for r in table], float)
for k in range(3, len(train_rows)):                                  # fit the first k sizes
    s_k, i_k, _ = fit_power_law(n_all[:k], np.array([r["val_loss"] for r in table[:k]]))
    for j in range(k, len(table)):
        pr = predict(s_k, i_k, n_all[j])
        ex_rows.append({"fit_sizes": k, "fit_up_to_n": int(n_all[k - 1]), "target_n": int(n_all[j]),
                        "distance": round(n_all[j] / n_all[k - 1], 2), "slope": round(s_k, 4),
                        "predicted": round(pr, 4), "measured": round(table[j]["val_loss"], 4),
                        "error_percent": round(100 * (pr - table[j]["val_loss"]) / table[j]["val_loss"], 2)})
print(f"{'fit on':>7} {'target N':>10} {'distance':>9} {'predicted':>10} {'measured':>9} {'error %':>8}")
for r in ex_rows:
    print(f"{r['fit_sizes']:>7} {r['target_n']:>10,} {r['distance']:>8.1f}x {r['predicted']:>10.4f} {r['measured']:>9.4f} {r['error_percent']:>+8.2f}")
s3, i3, _ = fit_power_law(n_all[:3], np.array([r["val_loss"] for r in table[:3]]))
far = n_all[2] * 1000
print(f"\nthe three-size line at {far:,.0f} weights (1,000x its largest fitted size): loss {predict(s3, i3, far):.3f}   "
      f"(nothing to check it against)")
save_csv("failure-extrapolation.csv", list(ex_rows[0]), ex_rows)

# %% [markdown]
# ### What this lab did not test
#
# Six sizes, one data set, one context length, one seed pair per size, learning rates tuned on the shortest budget,
# a vocabulary whose embedding dwarfs the small models. The published laws (Kaplan 2020, Hoffmann 2022) used
# hundreds of runs across seven orders of magnitude and did a lot more to separate the effects. What you
# measured is the *method*; the constants are TinyStories-and-this-GPT constants.

# %%
print(
    "Versions tested:",
    f"Python {platform.python_version()},",
    f"PyTorch {torch.__version__},",
    f"tiktoken {tiktoken.__version__},",
    end=" ",
)
try:
    import matplotlib
    print(f"matplotlib {matplotlib.__version__},", end=" ")
except ImportError:
    pass
print(f"{MACHINE} ({DEVICE}), setting {SETTING}")
