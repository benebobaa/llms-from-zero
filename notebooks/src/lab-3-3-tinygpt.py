# %% [markdown]
# # Lab 3.3 · A Tiny GPT
#
# **Goal:** assemble the pieces of Ch 3.1 and Ch 3.2 (attention, the block, position embeddings)
# into a complete GPT in about 200 lines of PyTorch, train it on TinyStories, read the loss
# curves, watch its writing change from noise to short stories, measure tokens per second on every
# device you have, and break the training loop three ways.
#
# **Runs on:** any laptop. Two settings: `quick` (about 13 minutes on an M1 CPU, a bit under
# 9 of them in training steps) and `reference` (the same model on about 32 times as many tokens; the book's numbers come
# from an RTX 3060, but a laptop GPU or Apple `mps` also works, only slower). Choose with the
# environment variable `TINYGPT_SETTING` (default `quick`) and the device with `TINYGPT_DEVICE`
# (`cpu`, `mps` or `cuda`; default: the fastest one present). Install locally with
# `uv run --with torch --with tiktoken --with matplotlib jupyter lab`. The notebook downloads a
# slice of TinyStories itself (needs internet once).
#
# **Versions tested:** printed by the last cell.
#
# The data: the first 120 MB of the TinyStories *training* file (Eldan and Li, 2023; licence
# CDLA-Sharing-1.0), cut into GPT-2 tokens (Ch 2.1), a random 98 % of the stories for training and
# the other 2 % for validation. The model reads a window of 256 tokens and, at every position, must predict the next
# token (Ch 2.3). Everything is seeded.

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
from dataclasses import asdict, dataclass

import numpy as np
import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as F

SETTING = os.environ.get("TINYGPT_SETTING", "quick")
assert SETTING in ("quick", "reference"), "TINYGPT_SETTING must be quick or reference"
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
print(f"setting = {SETTING} | training device = {DEVICE} | machine = {MACHINE}")


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def load_1min():
    """Machine load (1-minute average) at the time of a measurement: other jobs distort timings."""
    try:
        return round(os.getloadavg()[0], 1)
    except (AttributeError, OSError):
        return float("nan")


def out_dir():
    for candidate in (pathlib.Path("data"), pathlib.Path("../data")):
        if candidate.is_dir():
            d = candidate / "lab-3-3-tinygpt"
            d.mkdir(parents=True, exist_ok=True)
            return d
    return pathlib.Path(".")


def cache_dir():
    for candidate in (pathlib.Path(".work"), pathlib.Path("../.work")):
        if candidate.is_dir():
            return candidate
    return pathlib.Path(".")


def save_csv(name, fieldnames, rows):
    path = out_dir() / name
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("saved", path)


def update_json(name, key, value):
    """Read-modify-write: the quick and the reference run (on two machines) share one file."""
    path = out_dir() / name
    doc = json.loads(path.read_text()) if path.exists() else {}
    doc[key] = value
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    print("saved", path, "key", repr(key))

# %% [markdown]
# ## 1 · Predict first
#
# Write down your answers before running anything.
#
# 1. The reference model has `n_layer = 4`, `n_head = 4`, `d_model = 128`, `context = 256`. One
#    block holds attention `4d² + 4d`, an MLP `8d² + 5d` and two LayerNorms `4d` weights (Ch 3.2).
#    With a vocabulary of `V` tokens and the output layer *tied* to the token embedding, how many
#    weights does the whole model have, as a formula in `V` and `d`? Which of its parts is the
#    biggest, and is it the one that does the "thinking"?
# 2. Before the first update, the model knows nothing. What loss do you expect at step 0 as a
#    function of `V` (Ch 2.3)?
# 3. A batch is 16 windows of 256 tokens. How many tokens is that? If the training text has 28
#    million tokens, how many such steps are one pass over it?
# 4. Roughly how many tokens per second do you expect on (a) an M1 CPU, (b) an M1 GPU (`mps`),
#    (c) an RTX 3060? Use Lab 0.1's matmul speeds: a training step costs about `6 ×` (weights in
#    matrix products) floating-point operations per token.
# 5. At the end of training, which is lower: the loss on the training stories or on the unseen
#    validation stories? By how much, roughly? (The quick setting makes 0.14 passes over the training
#    data, the reference setting 4.63.)
#
# ## 2 · The data: TinyStories as a uint16 array
#
# We download the first 120 MB of the training file, split it into stories (`<|endoftext|>`
# separates them), put a random 98 % of the stories in the training set and the other 2 % in the
# validation set (random, with a fixed seed: the order of stories in the file need not be random,
# and a validation set cut from its end could differ from the rest), tokenise with the GPT-2 tokenizer and write each set as one flat array of
# 16-bit integers. Training then samples random windows from the array: no padding, no batching of
# stories.
#
# The GPT-2 vocabulary has 50,257 entries, but a TinyStories slice uses only a fraction of them,
# and the output layer costs `V × d` weights and `2 V d` operations per token. As in Lab 2.2, we
# renumber the tokens that occur to `0 … V-1` and keep the table back to GPT-2 IDs. The price: a
# prompt containing a token that never occurs in the slice cannot be encoded (`encode()` raises a
# `KeyError`). What we gain is memory and speed.

# %%
DATA_MB = 120
URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt"
RAW = cache_dir() / f"tinystories-train-head-{DATA_MB}mb.txt"
if not RAW.exists():
    req = urllib.request.Request(URL, headers={"Range": f"bytes=0-{DATA_MB * 1_000_000 - 1}"})
    with urllib.request.urlopen(req, timeout=300) as r:
        RAW.write_bytes(r.read())
enc = tiktoken.get_encoding("gpt2")
EOT = enc.eot_token                                                  # 50256

TRAIN_BIN = cache_dir() / f"tinystories-{DATA_MB}mb-rsplit-train.uint16.bin"
VAL_BIN = cache_dir() / f"tinystories-{DATA_MB}mb-rsplit-val.uint16.bin"
VOCAB_JSON = cache_dir() / f"tinystories-{DATA_MB}mb-rsplit-vocab.json"
if not (TRAIN_BIN.exists() and VAL_BIN.exists() and VOCAB_JSON.exists()):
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
used = meta["gpt2_ids"]                                              # new id -> GPT-2 id
to_new = {t: i for i, t in enumerate(used)}
V = len(used)


def encode(text):                                                    # text -> ids of OUR vocabulary
    return [to_new[t] for t in enc.encode_ordinary(text)]


def decode(ids):                                                     # our ids -> text (<|endoftext|> shows an end of story)
    return enc.decode([used[i] for i in ids])


print(f"stories {meta['stories']:,} (train {meta['train_stories']:,}, validation {meta['stories'] - meta['train_stories']:,})")
print(f"train tokens {len(train_data):,}   validation tokens {len(val_data):,}   vocabulary used V = {V:,} (of 50,257)")
print(f"bytes per token: {RAW.stat().st_size / (len(train_data) + len(val_data)):.2f}")
print(f"log V = {math.log(V):.4f}")
print("first training tokens:", train_data[:12].tolist(), "->", repr(decode(train_data[:12].tolist())))
print("round trip:", decode(encode("Once upon a time, there was a little girl named Lily.")))

# %% [markdown]
# ## 3 · Build: the full GPT
#
# Read this cell top to bottom; it is the whole model. The pieces are the ones you built in Ch 3.1
# and Ch 3.2:
#
# | step | shape (`B` windows of `T` tokens) |
# | --- | --- |
# | token ids | `[B, T]` |
# | token embedding + position embedding | `[B, T, d]` |
# | `n_layer` blocks, each: LayerNorm → causal multi-head attention → add; LayerNorm → MLP (`d → 4d → d`, GELU) → add | `[B, T, d]` |
# | final LayerNorm | `[B, T, d]` |
# | output layer, the **same matrix** as the token embedding, transposed | `[B, T, V]` |
# | cross-entropy against the ids shifted left by one | scalar |
#
# Two details you did not need before: the weights start small (`std = 0.02`, and the two layers
# that write into the residual stream start smaller still, so a deep stack does not blow up at
# step 0), and `attention(..., manual=True)` is the same computation written out with a mask and a
# softmax, so that you can check the fast library kernel against it.

# %%
@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 256        # context length T
    n_layer: int = 4
    n_head: int = 4
    d_model: int = 128
    dropout: float = 0.0


class CausalSelfAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n_head = c.n_head
        self.qkv = nn.Linear(c.d_model, 3 * c.d_model)               # W_q, W_k, W_v side by side
        self.proj = nn.Linear(c.d_model, c.d_model)                  # mixes the heads back together
        self.drop = nn.Dropout(c.dropout)
        self.register_buffer("mask", torch.tril(torch.ones(c.block_size, c.block_size, dtype=torch.bool)), persistent=False)

    def forward(self, x, manual=False):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)                        # each [B, T, d]
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))  # [B, h, T, d/h]
        if manual:
            att = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))  # [B, h, T, T] scores
            att = att.masked_fill(~self.mask[:T, :T], float("-inf")).softmax(dim=-1)
            y = att @ v
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.drop(self.proj(y.transpose(1, 2).reshape(B, T, C)))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(c.d_model), CausalSelfAttention(c)
        self.ln2 = nn.LayerNorm(c.d_model)
        self.mlp = nn.Sequential(nn.Linear(c.d_model, 4 * c.d_model), nn.GELU(),
                                 nn.Linear(4 * c.d_model, c.d_model), nn.Dropout(c.dropout))

    def forward(self, x, manual=False):
        x = x + self.attn(self.ln1(x), manual=manual)                # residual stream: read, add
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.wte = nn.Embedding(c.vocab_size, c.d_model)             # token embedding   [V, d]
        self.wpe = nn.Embedding(c.block_size, c.d_model)             # position embedding [T, d]
        self.drop = nn.Dropout(c.dropout)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.n_layer)])
        self.ln_f = nn.LayerNorm(c.d_model)
        self.lm_head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight                        # weight tying: one matrix, two jobs
        self.apply(self._init)
        for name, p in self.named_parameters():                      # residual-writing layers start smaller
            if name.endswith("attn.proj.weight") or name.endswith("mlp.2.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * c.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None, manual=False):
        B, T = idx.shape
        assert T <= self.c.block_size, f"context {T} is longer than block_size {self.c.block_size}"
        x = self.drop(self.wte(idx) + self.wpe(torch.arange(T, device=idx.device)))   # [B, T, d]
        for block in self.blocks:
            x = block(x, manual=manual)
        logits = self.lm_head(self.ln_f(x))                          # [B, T, V]
        loss = None if targets is None else F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss


@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=0.8, top_k=40, seed=0):
    """Ch 0.1's loop made real: predict, sample one token, append, repeat."""
    model.eval()
    g = torch.Generator().manual_seed(seed)                          # sampling on the CPU: same on every device
    for _ in range(max_new_tokens):
        logits, _ = model(idx[:, -model.c.block_size:])
        logits = logits[:, -1, :].float() / temperature              # last position only
        if top_k:
            kth = logits.topk(top_k).values[:, -1:]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        nxt = torch.multinomial(logits.softmax(-1).cpu(), 1, generator=g).to(idx.device)
        idx = torch.cat([idx, nxt], dim=1)
    return idx


def count_params(model):
    return sum(p.numel() for p in model.parameters())                # tied weights are counted once

# %% [markdown]
# ### Checks before any training
#
# Five cheap checks catch most wiring bugs: the parameter count against your formula, the shapes,
# the step-zero loss against `log V`, the library attention against the hand-written one, and the
# causal property (changing a *future* token must not change an earlier prediction).

# %%
cfg = GPTConfig(vocab_size=V)
torch.manual_seed(0)
model = GPT(cfg)
d, L, T = cfg.d_model, cfg.n_layer, cfg.block_size
formula = V * d + T * d + L * (12 * d * d + 13 * d) + 2 * d
print(f"parameters: {count_params(model):,}   formula V·d + T·d + L·(12d² + 13d) + 2d = {formula:,}")
print(f"  token embedding (also the output layer) {V * d:,} = {100 * V * d / formula:.1f} % of the model")
print(f"  position embedding {T * d:,}   the {L} blocks {L * (12 * d * d + 13 * d):,}   final LayerNorm {2 * d}")

x0 = torch.from_numpy(train_data[None, :T + 1].astype(np.int64))
logits, loss = model(x0[:, :-1], x0[:, 1:])
print(f"shapes: ids {tuple(x0[:, :-1].shape)} -> logits {tuple(logits.shape)}")
print(f"step-zero loss {loss.item():.4f}   (log V = {math.log(V):.4f})")

with torch.no_grad():
    a, _ = model(x0[:, :-1])
    b, _ = model(x0[:, :-1], manual=True)
print(f"library attention vs hand-written attention: max abs difference of the logits {(a - b).abs().max().item():.2e}")

with torch.no_grad():
    x1 = x0[:, :-1].clone()
    x1[0, 100] = (x1[0, 100] + 1) % V                                # change one token in the middle
    c, _ = model(x1)
print(f"changing token 100: logits before position 100 differ by {(a[0, :100] - c[0, :100]).abs().max().item():.1e}, "
      f"from position 100 on by {(a[0, 100:] - c[0, 100:]).abs().max().item():.1e}")

# %% [markdown]
# ## 4 · Build: batches, the schedule, the loop
#
# **Batches.** Pick `B` random start positions; the input is `data[i : i+T]`, the target is the same
# window shifted by one, `data[i+1 : i+T+1]`. Every position of every window is a training example
# (`B × T` of them per step). A window may cross from one story into the next; the `<eot>` token
# between them tells the model that a story ended.
#
# **Learning rate.** Linear warm-up for the first steps (Adam's statistics are unreliable at the
# start), then a cosine decay from `max_lr` to `0.1 × max_lr`.
#
# **Optimiser.** AdamW (Ch 1.3's Adam with weight decay applied to the weight *matrices* only, not
# to biases and LayerNorm), `betas = (0.9, 0.95)`, gradients clipped to a total norm of 1.0.
#
# **Evaluation.** Every `eval_every` steps: the loss on 256 *fixed* windows of the training set and
# 256 fixed windows of the validation set (the same windows every time, so the curves are
# comparable), plus a checkpoint to disk. The validation windows are stories the model never saw.

# %%
PROMPTS = ["Once upon a time, there was a little girl named Lily.",
           "Tom and his dog went to the park.",
           "The sun was hot, so the little bird"]
SAMPLE_T, SAMPLE_TOP_K, SAMPLE_TOKENS = 0.8, 40, 60

# knobs of the two settings. Same model, same data, same seed; only the budget differs.
SETTINGS = {
    "quick":     dict(steps=1000, batch=16, max_lr=2e-3, warmup=30,  eval_every=50,  sample_steps=[0, 100, 400, 1000]),
    "reference": dict(steps=8000, batch=64, max_lr=2e-3, warmup=200, eval_every=250, sample_steps=[0, 500, 2000, 8000]),
}
EVAL_WINDOWS, MIN_LR_RATIO, WEIGHT_DECAY, GRAD_CLIP, SEED = 256, 0.1, 0.1, 1.0, 1337


def lr_at(step, max_lr, warmup, total, min_ratio=MIN_LR_RATIO):
    if step < warmup:
        return max_lr * (step + 1) / warmup                          # linear warm-up
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return max_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p)))   # cosine decay


def get_batch(data, batch, gen, device):
    ix = torch.randint(0, len(data) - T - 1, (batch,), generator=gen).tolist()
    x = torch.from_numpy(np.stack([data[i:i + T] for i in ix]).astype(np.int64))
    y = torch.from_numpy(np.stack([data[i + 1:i + 1 + T] for i in ix]).astype(np.int64))
    return x.to(device), y.to(device)


def fixed_windows(data, n, seed):
    g = torch.Generator().manual_seed(seed)
    ix = torch.randint(0, len(data) - T - 1, (n,), generator=g).tolist()
    x = torch.from_numpy(np.stack([data[i:i + T] for i in ix]).astype(np.int64))
    y = torch.from_numpy(np.stack([data[i + 1:i + 1 + T] for i in ix]).astype(np.int64))
    return x, y


def autocast_for(device):                                            # bf16 on the GPU, float32 elsewhere
    return torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()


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


def sample_all(model, device):
    out = []
    for k, prompt in enumerate(PROMPTS):
        idx = torch.tensor([encode(prompt)], device=device)
        with autocast_for(device):
            ids = generate(model, idx, SAMPLE_TOKENS, SAMPLE_T, SAMPLE_TOP_K, seed=k)[0].tolist()
        out.append({"prompt": prompt, "text": decode(ids)})
    model.train()
    return out


def train(cfg, data_train, data_val, steps, batch, max_lr, warmup, eval_every, device, sample_steps=(),
          seed=SEED, clip=GRAD_CLIP, tag="run", quiet=False, ckpt=None, eval_train_data=None):
    """eval_train_data / data_val: the arrays the two fixed evaluation sets are cut from."""
    torch.manual_seed(seed)
    model = GPT(cfg).to(device)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": WEIGHT_DECAY}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=max_lr, betas=(0.9, 0.95))
    gen = torch.Generator().manual_seed(seed)
    ev_train = fixed_windows(eval_train_data if eval_train_data is not None else data_train, EVAL_WINDOWS, 11)
    ev_val = fixed_windows(data_val, EVAL_WINDOWS, 22)
    rows, samples, running = [], {}, []
    train_s = 0.0
    t_start = time.time()
    model.train()
    for step in range(steps + 1):
        if step % eval_every == 0 or step == steps:
            sync(device)
            row = {"tag": tag, "step": step, "tokens_seen": step * batch * T,
                   "lr": lr_at(step, max_lr, warmup, steps) if step < steps else 0.0,
                   "train_batch_loss": sum(running) / len(running) if running else float("nan"),
                   "train_loss": eval_loss(model, ev_train, device), "val_loss": eval_loss(model, ev_val, device),
                   "train_s": round(train_s, 2), "elapsed_s": round(time.time() - t_start, 2), "load_1min": load_1min()}
            rows.append(row)
            running = []
            if ckpt:
                torch.save({"model": model.state_dict(), "config": asdict(cfg), "step": step, "vocab_gpt2_ids": used}, ckpt)
            if not quiet:
                print(f"[{tag}] step {step:5d}  lr {row['lr']:.2e}  train {row['train_loss']:.4f}  val {row['val_loss']:.4f}"
                      f"  ({row['elapsed_s']:5.0f} s)")
        if step in sample_steps:
            samples[step] = sample_all(model, device)
        if step == steps:
            break
        t0 = time.time()
        lr = lr_at(step, max_lr, warmup, steps)
        for gparam in opt.param_groups:
            gparam["lr"] = lr
        x, y = get_batch(data_train, batch, gen, device)
        with autocast_for(device):
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        running.append(loss.item())                                  # .item() also waits for the device
        train_s += time.time() - t0
    return model, rows, samples

# %% [markdown]
# ## 5 · The schedule you will train with
#
# Before spending minutes of compute, look at the learning-rate schedule as numbers. It is a
# function of the step only, so it is the same on every machine.

# %%
sched_rows = []
for name, s in SETTINGS.items():
    for step in sorted(set(list(range(0, s["steps"] + 1, 10)) + [s["warmup"] - 1, s["warmup"], s["steps"]])):
        sched_rows.append({"setting": name, "step": step, "lr": lr_at(step, s["max_lr"], s["warmup"], s["steps"])})
s = SETTINGS[SETTING]
print(f"{SETTING}: {s['steps']} steps x {s['batch']} windows x {T} tokens = {s['steps'] * s['batch'] * T:,} tokens "
      f"= {s['steps'] * s['batch'] * T / len(train_data):.2f} passes over the {len(train_data):,} training tokens")
for step in (0, s["warmup"] - 1, s["warmup"], s["steps"] // 2, s["steps"] - 1):
    print(f"  lr at step {step:5d}: {lr_at(step, s['max_lr'], s['warmup'], s['steps']):.3e}")
save_csv("lr-schedule.csv", ["setting", "step", "lr"], sched_rows)

# %% [markdown]
# ## 6 · Measure: tokens per second on every device you have
#
# A short benchmark of the real training step (forward, backward, AdamW) on each device present:
# 3 warm-up steps, then the mean of 10 timed steps. `GFLOP/s` is *estimated* with the usual
# formula, `6 × (matrix-product weights) + 12 × n_layer × d × T` operations per token (the second
# term is attention's scores and weighted sum), where the matrix-product weights are the blocks
# plus the output matrix `V × d`. Compare it with Lab 0.1's measured matmul speed: the gap is what
# everything that is *not* a big matrix product (softmax, LayerNorm, GELU, optimiser, Python
# overhead) costs. On CUDA we measure float32 and bfloat16.

# %%
def flops_per_token(c):
    n_mm = c.n_layer * (12 * c.d_model ** 2) + c.vocab_size * c.d_model
    return 6 * n_mm + 12 * c.n_layer * c.d_model * c.block_size


def bench(device, batch, dtype, warmup_steps=3, timed_steps=10):
    torch.manual_seed(0)
    m = GPT(cfg).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    gen = torch.Generator().manual_seed(0)

    def one_step():
        x, y = get_batch(train_data, batch, gen, device)
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if dtype == "bfloat16" else nullcontext()
        with ctx:
            _, loss = m(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    for _ in range(warmup_steps):
        one_step()
    sync(device)
    t0 = time.time()
    for _ in range(timed_steps):
        one_step()
    sync(device)
    dt = (time.time() - t0) / timed_steps
    tps = batch * T / dt
    return {"machine": MACHINE, "device": device, "dtype": dtype, "batch": batch, "ms_per_step": round(dt * 1000, 1),
            "tokens_per_s": round(tps), "gflops": round(tps * flops_per_token(cfg) / 1e9), "load_1min": load_1min()}


speed_rows = []
for dev in DEVICES:
    for dtype in (["float32", "bfloat16"] if dev == "cuda" else ["float32"]):
        for batch in ([16, 64] if dev == "cuda" else [16]):
            speed_rows.append(bench(dev, batch, dtype))
print(f"approximate training FLOPs per token: {flops_per_token(cfg):,.0f}")
print(f"{'device':>6} {'dtype':>9} {'batch':>5} {'ms/step':>8} {'tokens/s':>9} {'GFLOP/s':>8} {'load':>6}")
for r in speed_rows:
    print(f"{r['device']:>6} {r['dtype']:>9} {r['batch']:>5} {r['ms_per_step']:>8} {r['tokens_per_s']:>9,} {r['gflops']:>8,} {r['load_1min']:>6}")
SPEED_CSV = "tokens-per-second.csv" if DEVICE != "cuda" else "tokens-per-second-cuda.csv"
save_csv(SPEED_CSV, ["machine", "device", "dtype", "batch", "ms_per_step", "tokens_per_s", "gflops", "load_1min"], speed_rows)

# %% [markdown]
# ## 7 · Train
#
# This is the run the chapter reads. It prints a line at every evaluation; the samples at the
# checkpoints are generated from three fixed prompts with temperature 0.8 and top-k 40, with fixed
# random seeds, and printed *unedited* a few cells further down.
#
# `quick`: about 13 minutes on an M1 CPU. `reference`: about 7 minutes on an RTX 3060. Do not
# interrupt it; the checkpoint on disk is the latest evaluation, not a resumable run.

# %%
cfg_dict = asdict(cfg)
CKPT = cache_dir() / f"tinygpt-{SETTING}.pt"
model, rows, samples = train(cfg, train_data, val_data, steps=s["steps"], batch=s["batch"], max_lr=s["max_lr"],
                             warmup=s["warmup"], eval_every=s["eval_every"], device=DEVICE,
                             sample_steps=set(s["sample_steps"]), tag=SETTING, ckpt=CKPT)
for r in rows:
    r["machine"] = MACHINE
    r["device"] = DEVICE
final = rows[-1]
print(f"\nstep 0: train {rows[0]['train_loss']:.4f}  val {rows[0]['val_loss']:.4f}   (log V = {math.log(V):.4f})")
print(f"final : train {final['train_loss']:.4f}  val {final['val_loss']:.4f}   gap {final['val_loss'] - final['train_loss']:+.4f}   "
      f"perplexity {math.exp(final['val_loss']):.1f}")
tok = s["steps"] * s["batch"] * T
print(f"{tok:,} tokens in {final['train_s']:.0f} s of training steps = {tok / final['train_s']:,.0f} tokens/s "
      f"({final['elapsed_s']:.0f} s with evaluation and sampling)")
print(f"best validation loss: {min(r['val_loss'] for r in rows):.4f} at step {min(rows, key=lambda r: r['val_loss'])['step']}")
fields = ["tag", "machine", "device", "step", "tokens_seen", "lr", "train_batch_loss", "train_loss", "val_loss", "train_s", "elapsed_s", "load_1min"]
save_csv(f"loss-curves-{SETTING}.csv", fields, rows)

# %% [markdown]
# ### The stories at each checkpoint
#
# Read them as a reader, not as a statistician. At step 0 the weights are random, so the
# probabilities the model gives are almost uniform (that is what `loss ≈ log V` says). The samples
# are not uniform draws, though: top-k 40 keeps the 40 highest scores, and in an untrained model with
# tied weights these are mostly the tokens nearest the one just read, so tokens repeat ("saddle
# saddle"). A CPU check on random input found the input token itself on top at 76 % of positions
# (data/lab-3-3-tinygpt/reruns/step0_samples.py).

# %%
for step in sorted(samples):
    print(f"=== step {step} ===")
    for item in samples[step]:
        print(f"[{item['prompt']}]")
        print(item["text"], "\n")

# %%
update_json("samples.json", SETTING, {
    "machine": MACHINE, "device": DEVICE, "temperature": SAMPLE_T, "top_k": SAMPLE_TOP_K, "new_tokens": SAMPLE_TOKENS,
    "sample_seeds": list(range(len(PROMPTS))),
    "checkpoints": {str(k): v for k, v in sorted(samples.items())}})
update_json("config.json", SETTING, {
    "model": cfg_dict, "parameters": count_params(model), "tied_output": True, "seed": SEED,
    "data": {"source": URL, "bytes": DATA_MB * 1_000_000, "split": "random 98 % / 2 % of the stories (numpy seed 0)", "train_tokens": int(len(train_data)),
             "val_tokens": int(len(val_data)), "tokenizer": "tiktoken gpt2, remapped to the tokens that occur"},
    "training": {**{k: v for k, v in s.items() if k != "sample_steps"}, "optimizer": "AdamW", "betas": [0.9, 0.95],
                 "weight_decay": WEIGHT_DECAY, "grad_clip": GRAD_CLIP, "min_lr_ratio": MIN_LR_RATIO, "context": T,
                 "tokens_per_step": s["batch"] * T, "eval_windows": EVAL_WINDOWS,
                 "precision": "bfloat16 autocast" if DEVICE == "cuda" else "float32"},
    "machine": MACHINE, "device": DEVICE, "torch": torch.__version__})
if SETTING == "reference":
    (out_dir() / "vocab.json").write_text(json.dumps({"description": "our token id -> GPT-2 (tiktoken gpt2) id", "gpt2_ids": used}) + "\n")
    ck = torch.load(CKPT, map_location="cpu", weights_only=True)
    print(f"checkpoint {CKPT} is {CKPT.stat().st_size / 1e6:.1f} MB (step {ck['step']})")

# %% [markdown]
# ### How big is the gap, and is it noise?
#
# The two losses in the table are means over only 256 windows each. Before reading a difference
# between them, measure how much a mean over 256 windows wobbles: the standard error is the
# standard deviation of the per-window losses divided by `sqrt(256)`. Then evaluate on much more
# data: *every* non-overlapping window of the validation set, and 1,280 random training windows.

# %%
@torch.no_grad()
def window_losses(model, xy, device, chunk=64):
    """Mean loss of every window (one number per window)."""
    model.eval()
    x, y = xy
    out = []
    for i in range(0, len(x), chunk):
        with autocast_for(device):
            logits, _ = model(x[i:i + chunk].to(device))
        per_token = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y[i:i + chunk].to(device).reshape(-1), reduction="none")
        out.append(per_token.view(-1, T).mean(1).cpu())
    model.train()
    return torch.cat(out)


n_full = (len(val_data) - 1) // T
full_val = (torch.from_numpy(np.stack([val_data[i * T:(i + 1) * T] for i in range(n_full)]).astype(np.int64)),
            torch.from_numpy(np.stack([val_data[i * T + 1:(i + 1) * T + 1] for i in range(n_full)]).astype(np.int64)))
final_eval = []
for name, xy in (("train, the 256 fixed windows of the table", fixed_windows(train_data, EVAL_WINDOWS, 11)),
                 ("validation, the 256 fixed windows of the table", fixed_windows(val_data, EVAL_WINDOWS, 22)),
                 ("train, 1,280 random windows", fixed_windows(train_data, 1280, 33)),
                 (f"validation, all {n_full:,} windows", full_val)):
    wl = window_losses(model, xy, DEVICE)
    final_eval.append({"set": name, "windows": len(wl), "mean_loss": float(wl.mean()), "std_of_window_losses": float(wl.std()),
                       "standard_error": float(wl.std() / math.sqrt(len(wl)))})
    print(f"{name:>48}: {len(wl):5d} windows  loss {final_eval[-1]['mean_loss']:.4f} +- {final_eval[-1]['standard_error']:.4f}")
save_csv(f"final-eval-{SETTING}.csv", list(final_eval[0]), final_eval)

# %% [markdown]
# ### The two curves
#
# Plot train and validation loss against the step, with the reference line `log V` and the loss
# of a model that predicts every token from frequency alone (the *unigram* loss, Lab 2.2).

# %%
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    counts = np.bincount(train_data, minlength=V) + 1.0
    p_uni = counts / counts.sum()
    uni_val = float(-np.log(p_uni[val_data]).mean())
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot([r["step"] for r in rows], [r["train_loss"] for r in rows], label="train", marker="o", ms=3)
    ax.plot([r["step"] for r in rows], [r["val_loss"] for r in rows], label="validation", marker="s", ms=3)
    ax.axhline(math.log(V), color="grey", ls=":", label=f"log V = {math.log(V):.2f}")
    ax.axhline(uni_val, color="grey", ls="--", label=f"unigram = {uni_val:.2f}")
    ax.set_xlabel("step")
    ax.set_ylabel("loss (nats per token)")
    ax.set_ylim(0, math.log(V) + 0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(cache_dir() / f"loss-{SETTING}.png", dpi=120)
    print(f"unigram (no context) validation loss: {uni_val:.4f}")
except ImportError:
    print("matplotlib not installed; the CSV has the curves")

# %% [markdown]
# ### Generate with your own prompt
#
# `temperature` flattens (`> 1`) or sharpens (`< 1`) the distribution before sampling; `top_k` keeps
# only the `k` most likely tokens (`top_k = 1` always takes the most likely one) (Ch 2.3). Change them
# and the prompt, and run it several times with different `seed` values.

# %%
def tell(prompt, tokens=80, temperature=0.8, top_k=40, seed=0):
    idx = torch.tensor([encode(prompt)], device=DEVICE)
    with autocast_for(DEVICE):
        return decode(generate(model, idx, tokens, temperature, top_k, seed)[0].tolist())

for temperature, top_k in ((0.3, 40), (0.8, 40), (1.5, 40), (0.8, 1)):
    print(f"--- temperature {temperature}, top_k {top_k}")
    print(tell("One day, a girl named Mia found a", temperature=temperature, top_k=top_k))

# %% [markdown]
# ## 8 · Checkpoint
#
# Compare with your own run (the last digit changes with the PyTorch version and the hardware, the
# first digits should not):
#
# - the parameter count equals the formula, and the step-zero loss is close to `log V`;
# - the library attention and the hand-written attention differ by about `1e-7` or less, and changing
#   token 100 changes no logit before position 100;
# - validation loss falls from about `log V` to well below the unigram line, and the validation
#   and training curves stay close together (compare their difference with the standard errors above);
# - at step 0 the samples are random tokens, at the last checkpoint they are sentences with
#   names, places and punctuation in plausible order.

# %% [markdown]
# ## 9 · Explore
#
# Change one thing at a time and write one sentence each: *what changed, and why*. Use `quick`.
#
# | Knob | Try | Question |
# | --- | --- | --- |
# | Model size | `GPTConfig(V, n_layer=2, d_model=64)` and `n_layer=6, d_model=192` | How do the parameter count and the tokens per second change? Does validation loss at the same step count improve? |
# | Context length | `block_size=64` and `block_size=512` | What happens to the speed? Does the model lose anything on stories that are longer than the context? |
# | Steps | `steps = 150` and `1500` (keep `warmup` and the schedule in proportion) | Where does validation loss stop improving as fast as training loss? |
# | Learning rate | `max_lr = 5e-4` and `4e-3` | Which learns faster early? Which ends lower? Does it depend on the number of steps? |
# | Sampling | `temperature = 0.2, 0.8, 1.5`, `top_k = 1, 40, 0` | Which setting repeats itself? Which writes nonsense? Which would you use for a story, and which for a fact? |
# | Dropout | `dropout=0.1` | Does training loss go up? Validation loss? Why might a model with a tiny dataset want it, and why does one with lots of data not? |

# %% [markdown]
# ## 10 · Failure playground
#
# Each cell below runs a short, pre-broken training. Give the symptom, find the cause, then fix it.
# The questions are under each cell; the answers are not here.

# %% [markdown]
# ### 10a · The learning rate is far too high
#
# A colleague "speeds things up" by multiplying `max_lr` by 10, another by 100. Same model, same
# data, 200 steps of batch 8 with a short warm-up: the rate you used above, 10× and 100× that
# rate, and 100× with gradient clipping turned off.

# %%
mini = dict(steps=200, batch=8, warmup=10, eval_every=50, device=DEVICE)
pg_a = []
for label, mult, clip in (("good lr", 1, GRAD_CLIP), ("10x lr", 10, GRAD_CLIP), ("100x lr", 100, GRAD_CLIP), ("100x lr, no clipping", 100, 0)):
    _, r, _ = train(cfg, train_data, val_data, max_lr=mult * s["max_lr"], clip=clip, tag=label, quiet=True, **mini)
    pg_a += [{"run": label, "max_lr": mult * s["max_lr"], "clip": clip, "step": x["step"], "val_loss": x["val_loss"]} for x in r]
    print(f"{label:>22}: val loss at steps {', '.join(str(x['step']) for x in r)}:  " + "  ".join(f"{x['val_loss']:.2f}" for x in r))
save_csv("failure-lr.csv", ["run", "max_lr", "clip", "step", "val_loss"], pg_a)

# %% [markdown]
# Symptom: nothing crashes and no loss is `nan`, but the high-rate runs end far above the healthy
# run, and the worst ones fall only slowly (they are all still falling at step 200). Compare their final loss with the *unigram* loss printed
# further up (a model that ignores all context). What does a loss close to that value say about what
# the model has learned? Where in the curve is the damage done: at the start, or later?
# What did gradient clipping change here (one seed per run: the book's two machines disagree on
# its sign), and why is it not a licence to raise the rate? What would you
# look at first in a real run (the curve, the gradient norm, the weights)?

# ### 10b · Validating on the training data
#
# A tiny slice (about 50,000 tokens) is used for training. We evaluate the same model on windows cut
# from the same slice (what a careless "validation set" would be) and on stories it never saw. 600
# steps of batch 8 is about 25 passes over the slice.

# %%
tiny = train_data[:50_000]
_, r, _ = train(cfg, tiny, val_data, steps=600, batch=8, max_lr=s["max_lr"], warmup=20, eval_every=100,
                device=DEVICE, tag="tiny", quiet=True, eval_train_data=tiny)
# "train_loss" is measured on windows of the tiny slice (what you see if you validate on the training
# data); "val_loss" on stories the model never saw (what you should look at).
pg_b = [{"step": a["step"], "loss_on_training_slice": a["train_loss"], "loss_on_unseen_stories": a["val_loss"]} for a in r]
print(f"{'step':>5} {'training slice':>15} {'unseen stories':>15}")
for x in pg_b:
    print(f"{x['step']:>5} {x['loss_on_training_slice']:>15.4f} {x['loss_on_unseen_stories']:>15.4f}")
save_csv("failure-same-data.csv", list(pg_b[0]), pg_b)

# %% [markdown]
# Symptom: if you "validate" on the training slice, the loss keeps falling and looks excellent, while
# the writing of the model on new prompts does not get better. Which column would you be reading?
# At which step do the two columns part ways, and what does the second do after that? What does
# "validation set" have to mean for the number to be worth anything?

# %% [markdown]
# ### 10c · Generating without `no_grad` (and without `eval()`)
#
# Generation forgets `@torch.no_grad()`. Nothing crashes. We measure what the library does behind
# your back: the time of one full-context forward pass and the number of bytes PyTorch keeps for a
# backward pass that will never come. A second model with `dropout = 0.2` shows what forgetting
# `model.eval()` does.

# %%
def forward_stats(grad):
    x = torch.randint(0, V, (1, T), device=DEVICE)
    saved = [0]
    saved_weights = [0]                                              # bytes of those that are the model's own parameters
    param_ptrs = {p.data_ptr() for p in model.parameters()}

    def pack(t):
        saved[0] += t.numel() * t.element_size()
        if t.data_ptr() in param_ptrs:                               # a weight saved by reference: it is in memory anyway
            saved_weights[0] += t.numel() * t.element_size()
        return t

    ctx = nullcontext() if grad else torch.no_grad()
    model.eval()
    with ctx, torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        model(x)                                                     # warm-up
        saved[0] = 0
        sync(DEVICE)
        t0 = time.time()
        for _ in range(10):
            saved[0] = 0
            saved_weights[0] = 0
            model(x)
        sync(DEVICE)
    return (time.time() - t0) / 10 * 1000, saved[0] / 1e6, saved_weights[0] / 1e6


ms_g, mb_g, mbw_g = forward_stats(grad=True)
ms_n, mb_n, _ = forward_stats(grad=False)
print(f"one forward pass of 1 x {T} tokens: with autograd {ms_g:.1f} ms, keeps {mb_g:.1f} MB for backward;"
      f" under no_grad {ms_n:.1f} ms, keeps {mb_n:.1f} MB")
print(f"  of the {mb_g:.1f} MB, {mbw_g:.1f} MB are the model's own weights (saved by reference, in memory anyway);"
      f" the activations that only exist because grad mode is on are {mb_g - mbw_g:.1f} MB")


def generate_slow(model, idx, n):                                    # generate() without the decorator
    for _ in range(n):
        logits, _ = model(idx[:, -T:])
        idx = torch.cat([idx, logits[:, -1:, :].argmax(-1)], dim=1)
    return idx


prompt_ids = torch.tensor([encode(PROMPTS[0])], device=DEVICE)
sync(DEVICE)
t0 = time.time()
generate_slow(model, prompt_ids, 40)
sync(DEVICE)
t_slow = time.time() - t0
t0 = time.time()
with torch.no_grad():
    generate_slow(model, prompt_ids, 40)
sync(DEVICE)
t_fast = time.time() - t0
print(f"40 greedy tokens: without no_grad {t_slow:.2f} s, with no_grad {t_fast:.2f} s ({t_slow / t_fast:.2f}x)")

drop_model = GPT(GPTConfig(vocab_size=V, dropout=0.2)).to(DEVICE)
xs = torch.randint(0, V, (1, 32), device=DEVICE)
with torch.no_grad():
    drop_model.train()
    a1, a2 = drop_model(xs)[0], drop_model(xs)[0]
    drop_model.eval()
    b1, b2 = drop_model(xs)[0], drop_model(xs)[0]
print(f"same input twice, dropout 0.2: train mode differs by {(a1 - a2).abs().max().item():.3f}, eval mode by {(b1 - b2).abs().max().item():.3f}")
save_csv("failure-no-grad.csv", ["case", "ms_per_forward", "mb_kept_for_backward"],
         [{"case": "autograd on", "ms_per_forward": round(ms_g, 1), "mb_kept_for_backward": round(mb_g, 1)},
          {"case": "no_grad", "ms_per_forward": round(ms_n, 1), "mb_kept_for_backward": round(mb_n, 1)}])

# %% [markdown]
# Symptom: generation works but is slower than it should be and the process uses more memory.
# Where does the extra memory go (how much of what autograd saves is just the weights?), and how does
# it scale with the context length and the number of layers? In the first model `model.eval()` changed nothing; in the second it changed the output.
# Which layers in a network behave differently in train and eval mode, and what would a chat
# service sampling at `dropout = 0.2` in train mode look like to a user?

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
