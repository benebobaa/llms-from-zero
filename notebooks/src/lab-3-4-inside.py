# %% [markdown]
# # Lab 3.4 · What Did the Model Learn?
#
# **Goal:** open the trained TinyGPT of Lab 3.3 and look inside it with four instruments: the
# attention patterns of its 16 heads, a test that finds *induction heads* by what happens when
# the input repeats itself, linear probes that ask which layer knows a property of the text, and
# the logit lens that decodes the hidden state after every layer into a token. Then break each
# instrument on purpose: a probe that "works" on random labels, a head whose meaning you read off
# one example, and a head with a striking pattern that turns out not to matter.
#
# **Runs on:** any laptop CPU; no GPU needed (the model has 3.3 million weights and everything is
# a forward pass). About 5 to 10 minutes on an M1 CPU for the whole notebook. Install locally with
# `uv run --with torch --with tiktoken --with numpy --with matplotlib jupyter lab`.
#
# **Needs two things from Lab 3.3:** the trained reference checkpoint
# `data/lab-3-3-tinygpt/tinygpt-reference.pt` (13 MB, in the book's repository; the vocabulary
# table is stored inside it) and the TinyStories text. The notebook downloads the same 120 MB slice
# itself once, and only uses the 2 % of its stories that Lab 3.3 set aside for validation, so every
# story you probe is one the model never trained on. **If you do not have the checkpoint**, run
# Lab 3.3 with `TINYGPT_SETTING=quick` (about 13 minutes on an M1 CPU) and set the environment
# variable `TINYGPT_CKPT` to the `tinygpt-quick.pt` it writes; the model will be weaker and every
# number below will differ, but the instruments work the same way and you should expect weaker
# effects.
#
# **Versions tested:** printed by the last cell.
#
# Everything here is measured on this one 3.3 M-parameter model. Nothing in this notebook says
# what a model with 100 times as many layers does.

# %%
import csv
import json
import math
import os
import pathlib
import platform
import time
import urllib.request
from dataclasses import dataclass

import matplotlib
import numpy as np
import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as F

if not os.environ.get("DISPLAY") and platform.system() != "Darwin":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_num_threads(max(1, min(4, torch.get_num_threads())))     # modest on a shared laptop
T0 = time.time()
print(f"PyTorch {torch.__version__} | tiktoken {tiktoken.__version__} | device cpu | threads {torch.get_num_threads()}")


def out_dir():
    for candidate in (pathlib.Path("data"), pathlib.Path("../data")):
        if candidate.is_dir():
            d = candidate / "lab-3-4-inside"
            d.mkdir(parents=True, exist_ok=True)
            return d
    return pathlib.Path(".")


def cache_dir():
    for candidate in (pathlib.Path(".work"), pathlib.Path("../.work")):
        if candidate.is_dir():
            return candidate
    return pathlib.Path(".")


def find_file(rel):
    for base in (".", ".."):
        p = pathlib.Path(base) / rel
        if p.exists():
            return p
    return None


def save_csv(name, fieldnames, rows):
    path = out_dir() / name
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("saved", path)


def save_json(name, obj):
    path = out_dir() / name
    path.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n")
    print("saved", path)


# %% [markdown]
# ## 1 · Predict first
#
# Write down your answers before you run anything.
#
# 1. The model has 4 layers of 4 heads each: 16 heads. In a model trained only to predict the next
#    token, which attention behaviours do you expect to find among them? Name two that you can
#    measure with one number each (hint: where does a head send its weight?).
# 2. Take 64 random tokens and write them twice in a row. On the first copy the model has nothing
#    to go on; what loss do you expect there, in terms of `log V` (`V = 19,040`)? If the model can
#    copy, what should happen on the second copy, and from which position of the second copy on?
# 3. If you remove (zero) one attention head at a time, how many of the 16 do you expect to hurt
#    the validation loss by more than 0.1 nats? Which kind of head do you expect to matter most?
# 4. You train a linear classifier on the hidden state to detect "this token is inside a quotation
#    mark". At the embedding layer (token vector plus position vector, nothing else), what accuracy
#    can it get on a balanced test set, and why? Does it rise or fall in later layers?
# 5. You train the same classifier on *random* labels. What test accuracy do you expect? What
#    *train* accuracy could it reach if you give it only 200 examples, and why does that number
#    tell you nothing about the model?
# 6. The logit lens decodes a hidden state through the final LayerNorm and the output matrix. At
#    the embedding layer, which token would you expect it to print for the input token `Lily`?

# %% [markdown]
# ## 2 · Load the model and the validation stories
#
# The model class is the one you built in Lab 3.3, copied here so the notebook is self-contained,
# plus an instrumented forward pass `run()` that returns what we need: the attention weights of
# every head, the hidden state after every block, and an option to remove chosen heads.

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
        self.register_buffer("mask", torch.tril(torch.ones(c.block_size, c.block_size, dtype=torch.bool)), persistent=False)

    def forward(self, x, manual=False):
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

    def forward(self, x, manual=False):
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
        self.lm_head.weight = self.wte.weight

    def forward(self, idx):
        B, T = idx.shape
        x = self.drop(self.wte(idx) + self.wpe(torch.arange(T, device=idx.device)))
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.ln_f(x))


CKPT = pathlib.Path(os.environ["TINYGPT_CKPT"]) if os.environ.get("TINYGPT_CKPT") else find_file("data/lab-3-3-tinygpt/tinygpt-reference.pt")
assert CKPT and CKPT.exists(), "checkpoint not found: see the header of this notebook"
ck = torch.load(CKPT, map_location="cpu", weights_only=True)
cfg = GPTConfig(**ck["config"])
model = GPT(cfg)
model.load_state_dict(ck["model"])
model.eval()
for p in model.parameters():
    p.requires_grad_(False)
used = ck["vocab_gpt2_ids"]                                          # our id -> GPT-2 id
V, L, H, D, T = cfg.vocab_size, cfg.n_layer, cfg.n_head, cfg.d_model, cfg.block_size
DH = D // H
enc = tiktoken.get_encoding("gpt2")
EOT_GPT2 = enc.eot_token
to_new = {t: i for i, t in enumerate(used)}
EOT = to_new[EOT_GPT2]
print(f"checkpoint {CKPT}  step {ck['step']}  V={V:,}  layers {L}  heads {H}  d_model {D}  context {T}")
print(f"parameters {sum(p.numel() for p in model.parameters()):,}   <eot> is token {EOT}")


def encode(text):
    return [to_new[t] for t in enc.encode_ordinary(text)]


def tok_str(i):
    return enc.decode([used[i]])


# %% [markdown]
# ### The validation stories
#
# Lab 3.3 shuffled the stories of the first 120 MB of TinyStories with `numpy` seed 0 and kept the
# last 2 % for validation. We rebuild exactly that split (and check that it matches the 573,450
# validation tokens the lab reported), and tokenise only the validation stories.

# %%
DATA_MB = 120
URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt"
RAW = cache_dir() / f"tinystories-train-head-{DATA_MB}mb.txt"
if not RAW.exists():
    req = urllib.request.Request(URL, headers={"Range": f"bytes=0-{DATA_MB * 1_000_000 - 1}"})
    with urllib.request.urlopen(req, timeout=300) as r:
        RAW.write_bytes(r.read())
text = RAW.read_bytes().decode("utf-8", errors="ignore")
stories = [s.strip() for s in text.split("<|endoftext|>")][:-1]
del text
cut = int(len(stories) * 0.98)
order = np.random.default_rng(0).permutation(len(stories))
val_stories = [stories[i] for i in order[cut:]]
n_stories_total = len(stories)
del stories
val_ids = []                                                         # each: [<eot>] + story tokens (the model saw an <eot> before every story)
for k in range(0, len(val_stories), 5000):
    for p in enc.encode_ordinary_batch(val_stories[k:k + 5000], num_threads=4):
        val_ids.append(np.array([EOT] + [to_new[t] for t in p], dtype=np.int64))
val_flat = np.concatenate([np.concatenate([a[1:], [EOT]]) for a in val_ids])      # exactly Lab 3.3's val array
print(f"stories {n_stories_total:,}  validation stories {len(val_stories):,}  validation tokens {len(val_flat):,} (Lab 3.3 reported 573,450)")
assert len(val_flat) == 573450

# non-overlapping windows of 256 tokens, as in Lab 3.3's "all 2,240 windows"
n_win = (len(val_flat) - 1) // T
WIN_X = torch.from_numpy(val_flat[: n_win * T].reshape(n_win, T))
WIN_Y = torch.from_numpy(val_flat[1: n_win * T + 1].reshape(n_win, T))
EVAL = slice(0, 256)                                                 # windows used for every loss and every head score
REF = slice(256, 512)                                                # other windows: used to compute mean head outputs
print(f"{n_win} validation windows; evaluating on windows 0..255 ({256 * T:,} tokens)")


# %% [markdown]
# ### The instrumented forward pass
#
# `run()` repeats `GPT.forward` block by block so that we can read and change what happens inside.
# For each layer it computes `q`, `k`, `v`, the attention weights (`[B, heads, T, T]`), and the
# output of every head *before* the output matrix `W_O` mixes them (`[B, heads, T, d/h]`). An
# **ablation** replaces one head's output by zeros (zero-ablation) or by its average over many
# tokens (mean-ablation) before `W_O`. Check first that it reproduces the model.

# %%
@torch.no_grad()
def run(idx, ablate=None, att=False, resid=False, head_out=False):
    """ablate: {(layer, head): None for zeros, or a [d/h] vector to write instead of the head's output}."""
    B, Tn = idx.shape
    x = model.wte(idx) + model.wpe(torch.arange(Tn))
    res, atts, outs = [x], [], []
    mask = torch.tril(torch.ones(Tn, Tn, dtype=torch.bool))
    for l, blk in enumerate(model.blocks):
        h = blk.ln1(x)
        q, k, v = blk.attn.qkv(h).split(D, dim=2)
        q, k, v = (t.view(B, Tn, H, DH).transpose(1, 2) for t in (q, k, v))
        a = ((q @ k.transpose(-2, -1)) / math.sqrt(DH)).masked_fill(~mask, float("-inf")).softmax(-1)   # [B, h, T, T]
        y = a @ v                                                    # [B, h, T, d/h]
        if head_out:
            outs.append(y.clone())
        for (al, ah), val in (ablate or {}).items():
            if al == l:
                y[:, ah] = 0 if val is None else val
        if att:
            atts.append(a)
        x = x + blk.attn.proj(y.transpose(1, 2).reshape(B, Tn, D))
        x = x + blk.mlp(blk.ln2(x))
        res.append(x)
    logits = model.lm_head(model.ln_f(x))
    return {"logits": logits, "att": atts, "resid": res, "head_out": outs}


def batches(x, size=32):
    for i in range(0, len(x), size):
        yield x[i:i + size]


def mean_loss(x, y, ablate=None):
    """Mean next-token loss over every position of windows x (targets y)."""
    tot, n = 0.0, 0
    for xb, yb in zip(batches(x), batches(y)):
        lg = run(xb, ablate)["logits"]
        tot += F.cross_entropy(lg.reshape(-1, V), yb.reshape(-1), reduction="sum").item()
        n += yb.numel()
    return tot / n


with torch.no_grad():
    xt = WIN_X[:2]
    d_logits = (run(xt)["logits"] - model(xt)).abs().max().item()
print(f"run() vs model(): max abs difference of the logits {d_logits:.1e}")
BASE_VAL = mean_loss(WIN_X[EVAL], WIN_Y[EVAL])
print(f"validation loss on the 256 evaluation windows (float32, cpu): {BASE_VAL:.4f}   (Lab 3.3: 2.0653 on all 2,240 windows, bfloat16)")

# %% [markdown]
# ## 3 · Reading attention patterns
#
# Attention weights are the one thing in a Transformer that is *already* a picture: for each head,
# a `T x T` table whose row `t` says how the token at `t` splits its attention over the earlier
# tokens. Below: the 16 heads on one fixed story. Layer 0 is the first block, so `L0H2` is head 2
# of the first block (heads and layers count from 0, as in the code).

# %%
STORY = ("Once upon a time, there was a little girl named Lily. Lily had a red ball. One day, she went to the "
         "park with her mom. \"Mom, can I play with my ball?\" Lily asked. Her mom said, \"Yes, but stay close to me.\" "
         "Lily threw the ball, and it rolled away. Lily was sad, but her mom helped her find it.")
story_ids = torch.tensor([[EOT] + encode(STORY)])
story_toks = [tok_str(i) for i in story_ids[0].tolist()]
out = run(story_ids, att=True)
print(f"the fixed story has {story_ids.shape[1]} tokens (including a leading <eot>)")
print(" | ".join(f"{i}:{t!r}" for i, t in enumerate(story_toks[:30])), "...")

# %%
fig, axes = plt.subplots(L, H, figsize=(14, 14))
for l in range(L):
    for h in range(H):
        axes[l, h].imshow(out["att"][l][0, h].numpy(), cmap="Blues", vmin=0, vmax=1)
        axes[l, h].set_title(f"L{l}H{h}", fontsize=9)
        axes[l, h].set_xticks([])
        axes[l, h].set_yticks([])
plt.suptitle("Attention weights of all 16 heads on the fixed story (row = the token that looks, column = the token it looks at)")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### From a picture to numbers: four scores per head
#
# A picture of one head on one story is an anecdote. To say what a head *does* we measure it on
# many windows (the 256 evaluation windows, 65,536 tokens). For a head with attention weights
# `A[t, s]` (query position `t`, key position `s <= t`):
#
# - **previous-token score**: the mean of `A[t, t-1]` over `t >= 1`; 1.0 would mean the head always
#   looks at the token just before.
# - **first-position score**: the mean of `A[t, 0]` over `t >= 1`; the share of weight that goes
#   to the first token of the window (which the model has seen as "an arbitrary token", because
#   training windows start anywhere).
# - **name score**: among the query positions that have at least one earlier name token in the
#   window, the attention mass on earlier name tokens divided by the mass a uniform head would
#   give them (the fraction of earlier positions that are names). 1.0 = no preference for names.
#   The name tokens are found automatically: every token that directly follows ` named` at
#   least 3 times in the validation stories (and the same name without its leading space).
# - **entropy**: the mean entropy of a row in nats, divided by `log(t+1)`, the entropy of a
#   uniform row. Near 0: a sharp head. Near 1: a head that averages everything.

# %%
named_id = encode(" named")[0]
after_named = {}
for a in val_ids:
    for i in np.where(a[:-1] == named_id)[0]:
        after_named[int(a[i + 1])] = after_named.get(int(a[i + 1]), 0) + 1
NAME_IDS = {t for t, c in after_named.items() if c >= 3}
for t in list(NAME_IDS):                                             # the same name without the leading space (e.g. after a quote)
    s = tok_str(t).strip()
    try:
        ids = encode(s)
        if len(ids) == 1:
            NAME_IDS.add(ids[0])
    except KeyError:
        pass
NAME_IDS.discard(EOT)
name_mask_lut = torch.zeros(V, dtype=torch.bool)
name_mask_lut[list(NAME_IDS)] = True
print(f"{len(NAME_IDS)} name tokens, e.g.", [tok_str(t) for t in sorted(NAME_IDS, key=lambda t: -after_named.get(t, 0))[:12]])


def head_scores(x):
    """Per (layer, head): prev, first, name (x uniform), entropy ratio, averaged over all windows of x."""
    sums = np.zeros((L, H, 4)); counts = np.zeros(4)
    mass_name = np.zeros((L, H)); uni_name = np.zeros((L, H)); n_name_q = 0
    for xb in batches(x, 32):
        r = run(xb, att=True)
        B, Tn = xb.shape
        is_name = name_mask_lut[xb]                                   # [B, T] key is a name
        cum_names = is_name.cumsum(1)                                 # names at positions <= t
        has_prev_name = (cum_names - is_name.long()) > 0              # a name strictly before position t
        pos = torch.arange(Tn)
        for l in range(L):
            a = r["att"][l]                                           # [B, h, T, T]
            sums[l, :, 0] += a[:, :, torch.arange(1, Tn), torch.arange(0, Tn - 1)].mean((0, 2)).numpy() * B
            sums[l, :, 1] += a[:, :, 1:, 0].mean((0, 2)).numpy() * B
            ent = -(a * torch.log(a.clamp_min(1e-12))).sum(-1)        # [B, h, T]
            norm = torch.log((pos + 1).float()).clamp_min(1e-6)
            sums[l, :, 3] += (ent[:, :, 1:] / norm[1:]).mean((0, 2)).numpy() * B
            earlier_name_mass = (a * is_name[:, None, None, :].float()).sum(-1)        # mass on names (incl. t itself if it is one)
            self_name = (is_name[:, None, :].float() * a.diagonal(dim1=-2, dim2=-1))
            earlier_name_mass = earlier_name_mass - self_name                          # strictly earlier names
            q = has_prev_name[:, None, :].float()                     # [B, 1, T]
            mass_name[l] += (earlier_name_mass * q).sum((0, 2)).numpy()
            frac = (cum_names - is_name.long()).float() / (pos.float()[None, :] + 1)    # uniform share of earlier names
            uni_name[l] += ((frac * has_prev_name.float())[:, None, :].expand(-1, H, -1)).sum((0, 2)).numpy()
        n_name_q += int(has_prev_name.sum())
        counts += B
    s = sums / counts[0]
    return {"prev": s[:, :, 0], "first": s[:, :, 1], "entropy": s[:, :, 3], "name": mass_name / np.maximum(uni_name, 1e-9), "n_name_queries": n_name_q}


t = time.time()
HS = head_scores(WIN_X[EVAL])
print(f"head scores on {256 * T:,} tokens in {time.time() - t:.0f} s; {HS['n_name_queries']:,} query positions have an earlier name")
print(f"{'head':>5} {'prev':>7} {'first':>7} {'name x':>7} {'entropy':>8}")
for l in range(L):
    for h in range(H):
        print(f"L{l}H{h}  {HS['prev'][l, h]:7.3f} {HS['first'][l, h]:7.3f} {HS['name'][l, h]:7.2f} {HS['entropy'][l, h]:8.3f}")

# %%
# attention to the first position of a *story* (the leading <eot>): windows that start at a story's first token
STORY_X = torch.stack([torch.from_numpy(a[:T]) for a in val_ids if len(a) >= T][:128])
START = np.zeros((L, H))
for xb in batches(STORY_X, 32):
    r = run(xb, att=True)
    for l in range(L):
        START[l] += r["att"][l][:, :, 1:, 0].mean((0, 2)).numpy() * len(xb)
START /= len(STORY_X)
print(f"attention on the leading <eot> of a story, mean over {len(STORY_X)} stories of 256 tokens (a uniform head would give about 0.02):")
print("  " + "  ".join(f"L{l}H{h} {START[l, h]:.3f}" for l in range(L) for h in range(H)))

# %% [markdown]
# Read the table before you read the next cell: which heads have a score far from the others?
# What would the score be for a head that attended uniformly? (Hint: previous-token score `1/(t+1)`
# on average, name score exactly 1.)

# %% [markdown]
# ### Save the matrices of the story for the diagrams
#
# One JSON file with the tokens of the fixed story and the attention matrix of each of the 16 heads
# (row `t` keeps only its `t + 1` entries, the rest is zero by the causal mask; 3 decimals).

# %%
att_json = {
    "story": STORY, "tokens": story_toks, "note": "row t of a matrix holds the weights of the token at t over positions 0..t; <eot> is token 0",
    "heads": {f"L{l}H{h}": [[round(float(v), 3) for v in out["att"][l][0, h, t_, : t_ + 1]] for t_ in range(story_ids.shape[1])]
              for l in range(L) for h in range(H)},
    "scores_over_256_windows": {f"L{l}H{h}": {"story_start": round(float(START[l, h]), 4), "prev": round(float(HS["prev"][l, h]), 4), "first": round(float(HS["first"][l, h]), 4),
                                               "name_x_uniform": round(float(HS["name"][l, h]), 3), "entropy_ratio": round(float(HS["entropy"][l, h]), 4)}
                                for l in range(L) for h in range(H)}}
save_json("attention-fixed-story.json", att_json)

# %% [markdown]
# ## 4 · The induction test
#
# An **induction head** (Olsson et al., 2022, cited in the chapter) implements the rule "`[A][B] ... [A]`
# so predict `[B]`": it finds the earlier place where the current token occurred and copies what came
# after it. The test that does not need any language at all: draw `n` random tokens, write them twice.
# On the first copy nothing can be predicted (the tokens are random). On the second copy a model with
# induction heads can predict every token, because the first copy shows what follows each one.
#
# We measure the loss at every position, on 200 sequences of `n = 64` random tokens repeated (128
# tokens). Position `t` predicts token `t + 1`. Positions `0 .. 62` predict the first copy; position 63
# predicts the first token of the repeat (nothing to copy yet, we do not count it); positions
# `64 .. 126` predict the second copy.

# %%
HALF, NSEQ = 64, 200
g = torch.Generator().manual_seed(34)
pool = torch.tensor([i for i in range(V) if i != EOT])
first = pool[torch.randint(0, len(pool), (NSEQ, HALF), generator=g)]
REP = torch.cat([first, first], dim=1)                               # [200, 128]


def per_position_loss(rep, ablate=None):
    tot = []
    for xb in batches(rep, 50):
        lg = run(xb, ablate)["logits"]
        tot.append(F.cross_entropy(lg[:, :-1].reshape(-1, V), xb[:, 1:].reshape(-1), reduction="none").view(len(xb), -1))
    return torch.cat(tot)                                            # [N, 2*HALF - 1]


PPL = per_position_loss(REP)
first_pos, second_pos = slice(0, HALF - 1), slice(HALF, 2 * HALF - 1)
l1, l2 = PPL[:, first_pos].mean().item(), PPL[:, second_pos].mean().item()
print(f"log V = {math.log(V):.4f}")
print(f"loss on the first copy  (positions 0..{HALF - 2}):   {l1:.3f}")
print(f"loss on the second copy (positions {HALF}..{2 * HALF - 2}): {l2:.3f}")
print(f"per position of the second copy, the loss: first 3 = {[round(v, 2) for v in PPL[:, second_pos].mean(0)[:3].tolist()]}, "
      f"last 3 = {[round(v, 2) for v in PPL[:, second_pos].mean(0)[-3:].tolist()]}")
rows = []
for t_ in range(2 * HALF - 1):
    copy = "first" if t_ < HALF - 1 else ("boundary" if t_ == HALF - 1 else "second")
    rows.append({"position": t_, "copy": copy, "mean_loss": round(PPL[:, t_].mean().item(), 4), "std_across_sequences": round(PPL[:, t_].std().item(), 4)})
save_csv("induction-loss-by-position.csv", ["position", "copy", "mean_loss", "std_across_sequences"], rows)

# %% [markdown]
# ### Is the test fair to this model? Four more versions
#
# The random tokens above are drawn uniformly from all 19,039 non-`<eot>` tokens, most of which this
# model has seen rarely, so the test is far from the text it was trained on. The same test with
# other kinds of "random" and with real text:
#
# - **frequency**: tokens drawn at random with the probability they have in the validation stories;
# - **top 200**: uniform over the 200 most frequent tokens;
# - **natural text**: 64 consecutive tokens of a real validation story, written twice (the "first
#   copy" is then ordinary text with no story before it);
# - **four copies**: 32 uniform random tokens written four times; loss by copy.
#
# Each version also has a **control** whose second half is *not* a copy (fresh random tokens, or the
# next 64 tokens of the same story): a loss that falls from the first half to the second can come from
# the model seeing more context, not from copying, and only the difference between the copy and its
# control is evidence of copying.

# %%
def make_rep(kind, seed, control=False):
    """control=True: the second half is NOT a copy (fresh random tokens, or the next 64 tokens of the same story)."""
    gg = torch.Generator().manual_seed(seed)
    counts = torch.from_numpy(np.bincount(val_flat, minlength=V)).float()
    counts[EOT] = 0
    n_draw = 2 if control else 1                                     # the control draws a second, independent half
    if kind == "uniform":
        base = pool[torch.randint(0, len(pool), (NSEQ, n_draw * HALF), generator=gg)]
    elif kind == "frequency":
        base = torch.multinomial(counts, NSEQ * n_draw * HALF, replacement=True, generator=gg).view(NSEQ, n_draw * HALF)
    elif kind == "top200":
        top = counts.topk(200).indices
        base = top[torch.randint(0, 200, (NSEQ, n_draw * HALF), generator=gg)]
    elif kind == "natural":
        rr = np.random.default_rng(seed)
        long_enough = [a for a in val_ids if len(a) >= 1 + n_draw * HALF + 1]
        pick = rr.choice(len(long_enough), NSEQ, replace=False)
        chunks = []
        for i in pick:
            a = long_enough[i]
            st = int(rr.integers(1, len(a) - n_draw * HALF + 1))
            chunks.append(torch.from_numpy(a[st:st + n_draw * HALF]))
        base = torch.stack(chunks)
    return base if control else torch.cat([base, base], dim=1)


REPS = {k: make_rep(k, 34) for k in ("uniform", "frequency", "top200", "natural")}
print("same sequences as the first test:", bool(torch.equal(REPS["uniform"], REP)))
var_rows = []
print(f"{'tokens':>42} {'first half':>11} {'second half':>12} {'drop':>7}  (standard error over the 200 sequences)")
for k, rep in REPS.items():
    for control in (False, True):
        pp = per_position_loss(make_rep(k, 34, control=True) if control else rep)
        a, b = pp[:, first_pos].mean().item(), pp[:, second_pos].mean().item()
        per_seq = pp[:, first_pos].mean(1) - pp[:, second_pos].mean(1)           # one drop per sequence
        se = per_seq.std().item() / math.sqrt(len(per_seq))
        label = k + (" (control: 2nd half NOT a copy)" if control else "")
        var_rows.append({"tokens": label, "copies": 2, "repeat_length": HALF, "first_copy_loss": round(a, 4), "second_copy_loss": round(b, 4), "drop": round(a - b, 4), "drop_standard_error": round(se, 4)})
        print(f"{label:>42} {a:11.3f} {b:12.3f} {a - b:7.3f}  (+- {se:.3f})")
HALF4 = 32
g4 = torch.Generator().manual_seed(35)
base4 = pool[torch.randint(0, len(pool), (NSEQ, HALF4), generator=g4)]
rep4 = torch.cat([base4] * 4, dim=1)
ctl4 = pool[torch.randint(0, len(pool), (NSEQ, 4 * HALF4), generator=g4)]       # control: 128 fresh random tokens
pp4, pc4 = per_position_loss(rep4), per_position_loss(ctl4)
four_rows = []
for c in range(4):
    sl = slice(c * HALF4, (c + 1) * HALF4 - 1) if c < 3 else slice(3 * HALF4, 4 * HALF4 - 1)    # positions that predict block c (skip the boundary)
    v, vc = pp4[:, sl].mean().item(), pc4[:, sl].mean().item()
    four_rows.append({"copy": c + 1, "repeat_length": HALF4, "mean_loss": round(v, 4), "control_not_repeated_loss": round(vc, 4)})
    print(f"{'4 copies':>12} copy {c + 1}: loss {v:.3f}   control (fresh random tokens) {vc:.3f}")
save_csv("induction-variants.csv", ["tokens", "copies", "repeat_length", "first_copy_loss", "second_copy_loss", "drop", "drop_standard_error"], var_rows)
save_csv("induction-four-copies.csv", ["copy", "repeat_length", "mean_loss", "control_not_repeated_loss"], four_rows)

# %% [markdown]
# ### Which heads do it? Attention first
#
# On the second copy, the position `t` holds a token whose earlier occurrence is at `t - 64`; an
# induction head at `t` attends to the position *after* it, `t - 64 + 1`. The **induction score** of
# a head is its mean attention weight on that position, over positions `64 .. 126` of the second
# copy. For comparison, the **previous-token score** on the same sequences. Neither score proves
# the head causes the loss drop; the ablation below tests that.

# %%
def induction_scores(rep):
    ind_sum = np.zeros((L, H)); prev_sum = np.zeros((L, H))
    for xb in batches(rep, 50):
        r = run(xb, att=True)
        tq = torch.arange(HALF, 2 * HALF - 1)
        for l in range(L):
            a = r["att"][l]
            ind_sum[l] += a[:, :, tq, tq - HALF + 1].mean((0, 2)).numpy() * len(xb)
            prev_sum[l] += a[:, :, tq, tq - 1].mean((0, 2)).numpy() * len(xb)
    return ind_sum / len(rep), prev_sum / len(rep)


IND, PREV_R = induction_scores(REP)
IND_NAT, PREV_NAT = induction_scores(REPS["natural"])
order_ind = sorted(((l, h) for l in range(L) for h in range(H)), key=lambda p: -IND[p])
print("induction score (attention to the token after the earlier occurrence), top 6 on uniform random tokens:")
for (l, h) in order_ind[:6]:
    print(f"  L{l}H{h}: {IND[l, h]:.3f}   (previous-token score on the same sequences {PREV_R[l, h]:.3f})")
print("the same score on repeated natural text, top 6:")
for (l, h) in sorted(((l, h) for l in range(L) for h in range(H)), key=lambda p: -IND_NAT[p])[:6]:
    print(f"  L{l}H{h}: {IND_NAT[l, h]:.3f}   (previous-token score on the same sequences {PREV_NAT[l, h]:.3f})")

# %% [markdown]
# ### Which heads do it? Ablation
#
# Remove one head at a time (zero-ablation) and measure the loss on both copies. A head that causes
# the second-copy drop shows up as a large rise in the second-copy loss and little change in the
# first. The 16 single-head runs are also each other's control: most heads should change little.

# %%
rows_abl = []


def ablation_row(label, ablate, mode):
    p = per_position_loss(REP, ablate)
    pn = per_position_loss(REPS["natural"], ablate)
    vl = mean_loss(WIN_X[EVAL], WIN_Y[EVAL], ablate)
    row = {"ablation": label, "mode": mode, "first_copy_loss": round(p[:, first_pos].mean().item(), 4),
           "second_copy_loss": round(p[:, second_pos].mean().item(), 4),
           "natural_first_copy_loss": round(pn[:, first_pos].mean().item(), 4), "natural_second_copy_loss": round(pn[:, second_pos].mean().item(), 4),
           "val_loss": round(vl, 4)}
    rows_abl.append(row)
    return row


base = ablation_row("none", None, "-")
print(f"{'ablated':>22} | {'random tokens: 1st':>18} {'2nd copy':>9} | {'natural text: 1st':>17} {'2nd copy':>9} | {'val loss':>9}")


def show(r):
    print(f"{r['ablation']:>22} | {r['first_copy_loss']:18.3f} {r['second_copy_loss']:9.3f} | {r['natural_first_copy_loss']:17.3f} {r['natural_second_copy_loss']:9.3f} | {r['val_loss']:9.4f}")


show(base)
for l in range(L):
    for h in range(H):
        show(ablation_row(f"L{l}H{h}", {(l, h): None}, "zero"))

# %%
# whole layers, and the top induction candidates together
for l in range(L):
    show(ablation_row(f"all heads of layer {l}", {(l, h): None for h in range(H)}, "zero"))
top2 = order_ind[:2]
show(ablation_row("top-2 induction score: " + "+".join(f"L{l}H{h}" for l, h in top2), {p: None for p in top2}, "zero"))

# %% [markdown]
# ### Is "zero" a fair way to remove a head?
#
# A head that is set to zero writes something the model never saw during training. **Mean-ablation**
# writes the head's *average* output instead (taken over other windows). Our average is one vector
# for all positions, so it removes what the head says about *this* input and also what it says about
# the position. Repeat the single-head ablations with it. (A per-position average, one vector for each
# of the 256 positions, is an Explore exercise below; for the flat head `L0H2` it changes the answer.)

# %%
sum_out = torch.zeros(L, H, DH); cnt = 0
for xb in batches(WIN_X[REF], 32):
    r = run(xb, head_out=True)
    for l in range(L):
        sum_out[l] += r["head_out"][l].sum((0, 2))
    cnt += xb.shape[0] * xb.shape[1]
HEAD_MEAN = sum_out / cnt
for l in range(L):
    for h in range(H):
        ablation_row(f"L{l}H{h}", {(l, h): HEAD_MEAN[l, h]}, "mean")
tab = {(r["ablation"], r["mode"]): r for r in rows_abl}
print(f"{'head':>6} | {'zero: natural 2nd':>17} {'val loss':>9} | {'mean: natural 2nd':>17} {'val loss':>9}")
for l in range(L):
    for h in range(H):
        z, m = tab[(f"L{l}H{h}", "zero")], tab[(f"L{l}H{h}", "mean")]
        print(f"L{l}H{h}   | {z['natural_second_copy_loss']:17.3f} {z['val_loss']:9.4f} | {m['natural_second_copy_loss']:17.3f} {m['val_loss']:9.4f}")
save_csv("induction-ablation.csv", ["ablation", "mode", "first_copy_loss", "second_copy_loss", "natural_first_copy_loss", "natural_second_copy_loss", "val_loss"], rows_abl)

# %%
# the induction score and the ablation result side by side, per head
head_rows = []
for l in range(L):
    for h in range(H):
        z, m = tab[(f"L{l}H{h}", "zero")], tab[(f"L{l}H{h}", "mean")]
        head_rows.append({
            "layer": l, "head": h, "prev_score": round(float(HS["prev"][l, h]), 4), "first_score": round(float(HS["first"][l, h]), 4),
            "name_x_uniform": round(float(HS["name"][l, h]), 3), "entropy_ratio": round(float(HS["entropy"][l, h]), 4),
            "story_start_score": round(float(START[l, h]), 4),
            "induction_score": round(float(IND[l, h]), 4), "prev_score_on_repeat": round(float(PREV_R[l, h]), 4),
            "induction_score_natural": round(float(IND_NAT[l, h]), 4),
            "second_copy_loss_zero": z["second_copy_loss"], "natural_second_copy_loss_zero": z["natural_second_copy_loss"], "val_loss_zero": z["val_loss"], "val_delta_zero": round(z["val_loss"] - base["val_loss"], 4),
            "second_copy_loss_mean": m["second_copy_loss"], "val_loss_mean": m["val_loss"], "val_delta_mean": round(m["val_loss"] - base["val_loss"], 4)})
save_csv("heads.csv", list(head_rows[0]), head_rows)

# %% [markdown]
# ## 5 · Probing: which layer knows what?
#
# A **probe** is a small classifier trained on the hidden states of a frozen model. If a *linear*
# classifier can read a property off the residual stream after layer `k`, the information is there
# in an easy-to-read form after layer `k`. It does not show that the model *uses* it.
#
# Two properties that we can label automatically in TinyStories:
#
# 1. **inside a quote**: the token at position `t` comes after an odd number of `"` characters
#    counted from the start of the story (the state after reading token `t`, so the opening mark
#    counts as inside and the closing mark as outside). To know it, a model must count quote marks
#    over the whole story so far: no single token gives it away.
# 2. **next token is a name**: the token at `t + 1` is one of the name tokens found above. That
#    is a property of the *future*, so a probe that finds it is reading the model's expectation.
#
# We use whole validation stories, each starting after an `<eot>`, up to 256 tokens. For each
# property we take a **balanced** set (equal numbers of positives and negatives, so chance is 50 %),
# split by *story* (never by token: neighbouring tokens of one story are nearly the same example),
# standardise each feature on the training half, and fit a logistic regression with L2 weight decay.
# Three numbers per layer, averaged over 5 different story splits:
# the test accuracy; the same probe trained on **randomly shuffled labels** (the control); and a
# **token-only baseline** that predicts from the current token's identity alone (majority label per
# token seen in the probe's own training set, a few thousand positions: a small-sample floor, so a
# baseline fitted on all training stories is stronger; see Ch 3.4). The five places we read from: the embedding (token + position vector,
# before any block) and the residual stream after block 1, 2, 3 and 4.

# %%
quote_chars = np.array([tok_str(i).count('"') for i in range(V)])
NAME_ARR = name_mask_lut.numpy()
PROBE_POINTS = ["embedding", "after block 1", "after block 2", "after block 3", "after block 4"]
rng = np.random.default_rng(7)
SAMPLE_FRAC = 0.12
feats, lab_quote, lab_name, story_of, tok_of = [], [], [], [], []
t = time.time()
story_len = [min(len(a), T) for a in val_ids]
order_len = np.argsort(story_len)                                    # batches of similar length: little padding
for i0 in range(0, len(order_len), 32):
    ids_b = order_len[i0:i0 + 32]
    Lb = max(story_len[i] for i in ids_b)
    xb = torch.full((len(ids_b), Lb), EOT, dtype=torch.long)
    for j, i in enumerate(ids_b):
        xb[j, :story_len[i]] = torch.from_numpy(val_ids[i][:story_len[i]])
    res = run(xb, resid=True)["resid"]
    for j, i in enumerate(ids_b):
        n = story_len[i]
        toks = val_ids[i][:n]
        inside = (np.cumsum(quote_chars[toks]) % 2).astype(np.int8)  # state after reading token t
        nxt_name = np.zeros(n, dtype=np.int8)
        nxt_name[:-1] = NAME_ARR[toks[1:]]
        pos = np.arange(1, n - 1)                                    # not the leading <eot>, not the last token (no next token)
        keep = pos[rng.random(len(pos)) < SAMPLE_FRAC]
        if len(keep) == 0:
            continue
        feats.append(torch.stack([r[j, keep] for r in res], 0).numpy().astype(np.float32))     # [5, k, d]
        lab_quote.append(inside[keep]); lab_name.append(nxt_name[keep])
        story_of.append(np.full(len(keep), i)); tok_of.append(toks[keep])
FEATS = np.concatenate(feats, 1)                                     # [5, N, d]
LQ, LN = np.concatenate(lab_quote), np.concatenate(lab_name)
SID, TOK = np.concatenate(story_of), np.concatenate(tok_of)
print(f"{FEATS.shape[1]:,} sampled token positions from {len(np.unique(SID)):,} stories in {time.time() - t:.0f} s; features {FEATS.shape}  ({FEATS.nbytes / 1e6:.0f} MB)")
print(f"inside a quote: {LQ.mean() * 100:.1f} % of positions   next token is a name: {LN.mean() * 100:.1f} % of positions")
print(f"{int(((TOK == EOT)).sum())} sampled positions hold an <eot> (stories shorter than 256 end with one)")


# %%
def fit_logistic(Xtr, ytr, l2=1e-2, iters=100):
    """Logistic regression by L-BFGS: mean BCE + l2 * |w|^2."""
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.float32))
    w = torch.zeros(Xt.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(Xt @ w + b, yt) + l2 * (w ** 2).sum()
        loss.backward()
        return loss
    with torch.enable_grad():
        opt.step(closure)
    return w.detach().numpy(), float(b)


def acc(w, b, X, y):
    return float((((X @ w + b) > 0).astype(np.int8) == y).mean())


def balanced_split(labels, seed, test_frac=0.3, cap_train=6000, cap_test=2500):
    """Split STORIES into train/test, then balance each side to equal positives and negatives."""
    r = np.random.default_rng(seed)
    stories_u = np.unique(SID)
    test_set = set(r.choice(stories_u, int(len(stories_u) * test_frac), replace=False).tolist())
    is_test = np.array([s in test_set for s in SID])
    out = []
    for side, cap in ((~is_test, cap_train), (is_test, cap_test)):
        pos = np.where(side & (labels == 1))[0]; neg = np.where(side & (labels == 0))[0]
        k = min(len(pos), len(neg), cap)
        out.append(np.concatenate([r.choice(pos, k, replace=False), r.choice(neg, k, replace=False)]))
    return out


def token_only_acc(tr, te, y):
    """Predict each test token's label by the majority label of that token in the training half."""
    from collections import Counter
    cnt = {}
    for t_, l_ in zip(TOK[tr], y[tr]):
        cnt.setdefault(int(t_), [0, 0])[int(l_)] += 1
    hit = 0
    for t_, l_ in zip(TOK[te], y[te]):
        c = cnt.get(int(t_))
        pred = 0 if c is None else int(c[1] > c[0])
        hit += int(pred == l_)
    return hit / len(te)


def probe_layer(layer, labels, tr, te, seed, shuffle=False):
    Xtr, Xte = FEATS[layer][tr], FEATS[layer][te]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    ytr, yte = labels[tr].copy(), labels[te].copy()
    if shuffle:
        r = np.random.default_rng(seed + 1000)
        r.shuffle(ytr); r.shuffle(yte)
    w, b = fit_logistic(Xtr, ytr)
    return acc(w, b, Xtr, ytr), acc(w, b, Xte, yte)


SPLITS = 5
probe_rows = []
t = time.time()
for name, labels in (("inside a quote", LQ), ("next token is a name", LN)):
    per = {k: [] for k in ("train", "test", "ctrl_train", "ctrl_test", "tok")}
    for sp in range(SPLITS):
        tr, te = balanced_split(labels, seed=sp)
        per["tok"].append(token_only_acc(tr, te, labels))
        for layer in range(L + 1):
            a_tr, a_te = probe_layer(layer, labels, tr, te, sp)
            c_tr, c_te = probe_layer(layer, labels, tr, te, sp, shuffle=True)
            per["train"].append((layer, a_tr)); per["test"].append((layer, a_te))
            per["ctrl_train"].append((layer, c_tr)); per["ctrl_test"].append((layer, c_te))
    n_tr, n_te = len(tr), len(te)
    tok_mean, tok_std = float(np.mean(per["tok"])), float(np.std(per["tok"]))
    for layer in range(L + 1):
        g_ = lambda key: np.array([v for (l_, v) in per[key] if l_ == layer])
        probe_rows.append({
            "property": name, "layer": layer, "where": PROBE_POINTS[layer],
            "test_acc": round(g_("test").mean(), 4), "test_acc_std": round(g_("test").std(), 4), "train_acc": round(g_("train").mean(), 4),
            "shuffled_labels_test_acc": round(g_("ctrl_test").mean(), 4), "shuffled_labels_test_acc_std": round(g_("ctrl_test").std(), 4),
            "shuffled_labels_train_acc": round(g_("ctrl_train").mean(), 4),
            "token_only_test_acc": round(tok_mean, 4), "n_train": n_tr, "n_test": n_te, "splits": SPLITS})
print(f"probes fitted in {time.time() - t:.0f} s")
print(f"{'property':>22} {'where':>14} {'test acc':>9} {'(std)':>7} {'train':>7} | {'shuffled test':>13} {'train':>7} | {'token only':>10}")
for r in probe_rows:
    print(f"{r['property']:>22} {r['where']:>14} {r['test_acc']:9.3f} {r['test_acc_std']:7.3f} {r['train_acc']:7.3f} | "
          f"{r['shuffled_labels_test_acc']:13.3f} {r['shuffled_labels_train_acc']:7.3f} | {r['token_only_test_acc']:10.3f}")
print(f"(balanced sets of about {probe_rows[0]['n_train']:,} training and {probe_rows[0]['n_test']:,} test positions; chance = 0.500)"
      f"  second property: {probe_rows[-1]['n_train']:,} / {probe_rows[-1]['n_test']:,}")
save_csv("probe-by-layer.csv", list(probe_rows[0]), probe_rows)

# %% [markdown]
# ## 6 · The logit lens
#
# The output layer turns the final hidden state into scores for the next token. The **logit lens**
# (a trick from the interpretability community) applies that *same* final LayerNorm and output matrix
# to the hidden state after *every* block, as if the model stopped there. After block 4 it is exactly
# the model's output; before that it is a guess at what the model "has in mind so far". Nothing is
# trained: it is a reading of the weights you already have. (Position vectors and the embedding
# share the residual stream with everything else, so the reading is crude; treat it as a picture,
# not a measurement of intent.)
#
# We run it on four short sentences (CSV of the top-1 token and its probability at every position
# and layer) and on 256 validation windows (how the loss of the lens falls layer by layer).

# %%
@torch.no_grad()
def lens_logits(res_k):
    return model.lm_head(model.ln_f(res_k))


SENTENCES = [
    "Once upon a time, there was a little girl named Lily.",
    "Tom and his dog went to the park.",
    "The sun was hot, so the little bird",
    "Lily had a red ball. One day, Lily and her mom went to the park. Lily threw the ball.",
]
lens_rows, lens_json = [], []
for si, s in enumerate(SENTENCES):
    ids = torch.tensor([[EOT] + encode(s)])
    r = run(ids, resid=True)
    toks = [tok_str(i) for i in ids[0].tolist()]
    final_top1 = r["logits"][0].argmax(-1)
    sent = {"sentence": s, "tokens": toks, "layers": []}
    for layer in range(L + 1):
        lg = lens_logits(r["resid"][layer])[0]
        pr = lg.softmax(-1)
        top = lg.argmax(-1)
        sent["layers"].append([tok_str(int(i)) for i in top])
        for t_ in range(ids.shape[1]):
            true_next = int(ids[0, t_ + 1]) if t_ + 1 < ids.shape[1] else None
            rank = None if true_next is None else int((lg[t_] > lg[t_, true_next]).sum()) + 1
            lens_rows.append({"sentence": si, "position": t_, "token": toks[t_], "layer": layer, "where": PROBE_POINTS[layer],
                              "top1": tok_str(int(top[t_])), "top1_prob": round(float(pr[t_, top[t_]]), 4),
                              "true_next": "" if true_next is None else tok_str(true_next), "rank_of_true_next": "" if rank is None else rank,
                              "top1_equals_final": int(top[t_] == final_top1[t_])})
    lens_json.append(sent)
save_csv("logit-lens-sentences.csv", list(lens_rows[0]), lens_rows)
save_json("logit-lens-sentences.json", {"description": "top-1 token of the logit lens at every position (row) for the embedding and after each block; sentence strings, tokens (<eot> first), layers[0..4][position]", "sentences": lens_json})
# print the first sentence as a table
sent0 = lens_json[1]
print("sentence:", SENTENCES[1])
print(f"{'position':>8} {'token':>10} | " + " | ".join(f"{p:>13}" for p in PROBE_POINTS))
for t_, tk in enumerate(sent0["tokens"]):
    print(f"{t_:>8} {tk!r:>10} | " + " | ".join(f"{sent0['layers'][k][t_]!r:>13}" for k in range(L + 1)))

# %%
agg = {k: dict(loss=0.0, top1_true=0, same_as_final=0, same_as_input=0, rank=0.0, n=0) for k in range(L + 1)}
for xb, yb in zip(batches(WIN_X[EVAL], 32), batches(WIN_Y[EVAL], 32)):
    r = run(xb, resid=True)
    fin = r["logits"].argmax(-1)
    for k in range(L + 1):
        lg = lens_logits(r["resid"][k])
        a = agg[k]
        a["loss"] += F.cross_entropy(lg.reshape(-1, V), yb.reshape(-1), reduction="sum").item()
        top = lg.argmax(-1)
        a["top1_true"] += int((top == yb).sum()); a["same_as_final"] += int((top == fin).sum()); a["same_as_input"] += int((top == xb).sum())
        a["rank"] += float(((lg > lg.gather(-1, yb[..., None])).sum(-1) + 1).float().sum())
        a["n"] += yb.numel()
lens_layer_rows = []
print(f"{'where':>14} {'lens loss':>10} {'top-1 = true next':>18} {'top-1 = final top-1':>20} {'top-1 = input token':>20} {'mean rank of true next':>23}")
for k in range(L + 1):
    a = agg[k]
    row = {"layer": k, "where": PROBE_POINTS[k], "lens_loss": round(a["loss"] / a["n"], 4), "top1_equals_true_next": round(a["top1_true"] / a["n"], 4),
           "top1_equals_final_top1": round(a["same_as_final"] / a["n"], 4), "top1_equals_input_token": round(a["same_as_input"] / a["n"], 4),
           "mean_rank_of_true_next": round(a["rank"] / a["n"], 1), "tokens": a["n"]}
    lens_layer_rows.append(row)
    print(f"{row['where']:>14} {row['lens_loss']:10.3f} {row['top1_equals_true_next']:18.3f} {row['top1_equals_final_top1']:20.3f} {row['top1_equals_input_token']:20.3f} {row['mean_rank_of_true_next']:23.1f}")
save_csv("logit-lens-by-layer.csv", list(lens_layer_rows[0]), lens_layer_rows)

# %% [markdown]
# ## 7 · Checkpoint
#
# Compare with your own run (digits after the first two or three can change with the PyTorch version;
# the pattern should not, if you use the reference checkpoint):
#
# - `run()` reproduces the model (difference below `1e-5`), and the validation loss on the 256
#   evaluation windows is close to Lab 3.3's 2.07;
# - on repeated random tokens the loss on the first copy is above `log V = 9.854`, and the loss on
#   the second copy is far lower;
# - the head table has a few heads whose scores stand out, and the ablation table separates the heads
#   that matter for the second copy from those that do not;
# - the probe's accuracy rises from the embedding to the later layers for at least one property, while the shuffled-label
#   control stays near 0.5;
# - the logit lens at the last point equals the model's output (its loss is the model's loss).

# %% [markdown]
# ## 8 · Explore
#
# | Knob | Try | Question |
# | --- | --- | --- |
# | Repeat length | `HALF = 16, 32, 128` | Does the second-copy loss depend on how far back the earlier copy is? At `HALF = 128` the sequence fills the whole context. |
# | Ablation | remove the top 3 or 4 induction heads together; remove a head in layer 0 *and* one in a later layer | Do the effects add up, or does one removal change what the other does? |
# | Mean-ablation | replace `L0H2` by its mean output *per position* (average `head_out` over the windows of `REF`, keep the position axis) instead of one vector | How much of the `+0.94` is left? What does that say about what the flat head provides? |
# | Probe regularisation | `l2 = 0`, `1e-4`, `1`, `100` in `fit_logistic` | How does the test accuracy move, and the shuffled-label *train* accuracy? |
# | Probe data | `SAMPLE_FRAC`, `cap_train` smaller | How many examples does a probe need before its accuracy stabilises? |
# | New property | label "the next token is a full stop", or "this token is a pronoun" | Which layer first reads it above the token-only baseline? Which sentence of the text makes it hard? |
# | Lens on your own text | add sentences to `SENTENCES`, one with a repeated name | In which layer does the repeated name first appear as the top-1? |

# %% [markdown]
# ## 9 · Failure playground
#
# Three instruments, three ways to fool yourself. Each cell shows a symptom; the questions are under
# it and the answers are not here.

# %% [markdown]
# ### 9a · A probe that "works" on random labels
#
# The probe on `after block 4` for "inside a quote" is trained on real labels and on random ones, on
# 100, 200, 500, 1,000, 3,000 and 12,000 examples, with **no weight decay**, and also as a one-hidden-layer
# network (128 → 512 → 1) instead of a linear map. We print train and test accuracy for both labellings.

# %%
tr_a, te_a = balanced_split(LQ, seed=11, cap_train=6000)
layer_pg = 4


def probe_sizes(labels, shuffle):
    rows = []
    for n in (100, 200, 500, 1000, 3000, len(tr_a)):
        r = np.random.default_rng(n)
        half = n // 2
        pos = tr_a[labels[tr_a] == 1]; neg = tr_a[labels[tr_a] == 0]
        sub = np.concatenate([r.choice(pos, half, replace=False), r.choice(neg, half, replace=False)])
        Xtr, Xte = FEATS[layer_pg][sub], FEATS[layer_pg][te_a]
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
        ytr, yte = labels[sub].copy(), labels[te_a].copy()
        if shuffle:
            r.shuffle(ytr); r.shuffle(yte)
        w, b = fit_logistic(Xtr, ytr, l2=0.0, iters=300)
        rows.append({"probe": "linear, no weight decay", "labels": "shuffled" if shuffle else "real", "n_train": len(sub),
                     "train_acc": round(acc(w, b, Xtr, ytr), 4), "test_acc": round(acc(w, b, Xte, yte), 4)})
    return rows


def fit_mlp(Xtr, ytr, steps=400, hidden=512, seed=0):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(Xtr.shape[1], hidden), nn.ReLU(), nn.Linear(hidden, 1))
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.float32))
    with torch.enable_grad():
        for _ in range(steps):
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(net(Xt).squeeze(-1), yt).backward()
            opt.step()
    return net


pg_rows = []
for shuffle in (False, True):
    pg_rows += probe_sizes(LQ, shuffle)
Xtr, Xte = FEATS[layer_pg][tr_a], FEATS[layer_pg][te_a]
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
for shuffle in (False, True):
    ytr, yte = LQ[tr_a].copy(), LQ[te_a].copy()
    if shuffle:
        r = np.random.default_rng(5); r.shuffle(ytr); r.shuffle(yte)
    net = fit_mlp(Xtr, ytr)
    with torch.no_grad():
        a_tr = float(((net(torch.from_numpy(Xtr)).squeeze(-1) > 0).numpy().astype(np.int8) == ytr).mean())
        a_te = float(((net(torch.from_numpy(Xte)).squeeze(-1) > 0).numpy().astype(np.int8) == yte).mean())
    pg_rows.append({"probe": "MLP 128-512-1, 400 Adam steps", "labels": "shuffled" if shuffle else "real", "n_train": len(tr_a),
                    "train_acc": round(a_tr, 4), "test_acc": round(a_te, 4)})
print(f"{'probe':>30} {'labels':>9} {'n train':>8} {'train acc':>10} {'test acc':>9}")
for r in pg_rows:
    print(f"{r['probe']:>30} {r['labels']:>9} {r['n_train']:>8} {r['train_acc']:10.3f} {r['test_acc']:9.3f}")
save_csv("failure-probe-random-labels.csv", ["probe", "labels", "n_train", "train_acc", "test_acc"], pg_rows)

# %% [markdown]
# Symptom: with 100 or 200 examples the probe reaches an excellent *train* accuracy on random labels.
# What is the maximum number of random labels a linear map on 128 numbers can fit exactly, and which
# row of the table shows it? Which column would you quote in a paper? What does the **gap between the
# real-label and the random-label test accuracy** tell you that neither number alone does? Why does the
# bigger probe make the problem worse, and what does that say about "the layer knows X" when X is
# read by a powerful probe?

# %% [markdown]
# ### 9b · Reading meaning into one head from one example
#
# One head stands out on the fixed story: the one with the largest name score. Look at *what* it
# attends to there, then at the same head on 256 other windows, one at a time.

# %%
l_n, h_n = np.unravel_index(int(np.argmax(HS["name"])), HS["name"].shape)
print(f"head with the largest name score: L{l_n}H{h_n}  (name score {HS['name'][l_n, h_n]:.2f} x uniform over the evaluation windows)")
A = out["att"][l_n][0, h_n].numpy()
# on the story: for each query token that is a pronoun or a name, which key gets the most weight?
print("fixed story, the 8 queries with the most weight on one earlier name token:")
cand = []
for q in range(1, len(story_toks)):
    keys = [k for k in range(q) if int(story_ids[0, k]) in NAME_IDS]
    if keys:
        cand.append((float(A[q, keys].sum()), q, keys))
for mass, q, keys in sorted(cand, reverse=True)[:8]:
    best = int(np.argmax(A[q, :q + 1]))
    print(f"  query {story_toks[q]!r:>10} at {q:>3}: {mass:.2f} of its weight on {len(keys)} earlier name token(s); its top key is {story_toks[best]!r} at {best}")

# per-window name score of this head, over the 256 evaluation windows
per_win = []
for xb in batches(WIN_X[EVAL], 32):
    r = run(xb, att=True)
    a = r["att"][l_n][:, h_n]                                         # [B, T, T]
    is_name = name_mask_lut[xb]
    cum = is_name.cumsum(1)
    earlier = (cum - is_name.long()).float()
    has = earlier > 0
    mass = ((a * is_name[:, None, :].float()).sum(-1) - is_name.float() * a.diagonal(dim1=-2, dim2=-1)) * has
    uni = (earlier / (torch.arange(xb.shape[1]).float()[None, :] + 1)) * has
    for b in range(xb.shape[0]):
        if has[b].sum() >= 10:
            per_win.append(float(mass[b].sum() / uni[b].sum()))
per_win = np.array(per_win)
print(f"per-window name score of L{l_n}H{h_n} ({len(per_win)} windows with at least 10 queries that have an earlier name):")
print(f"  min {per_win.min():.2f}  10th pct {np.percentile(per_win, 10):.2f}  median {np.median(per_win):.2f}  90th pct {np.percentile(per_win, 90):.2f}  max {per_win.max():.2f}")
print(f"  windows where the head gives names LESS than a uniform head would (score < 1): {(per_win < 1).sum()} of {len(per_win)}")

# a second story with the same ingredients, where the head's behaviour differs
STORY2 = ("Ben and Sam were best friends. Ben said, \"Let us build a fort.\" Sam found a big box in the garden. "
          "They pushed it under the tree, and Ben climbed inside. Sam laughed and gave him a blanket.")
ids2 = torch.tensor([[EOT] + encode(STORY2)])
toks2 = [tok_str(i) for i in ids2[0].tolist()]
A2 = run(ids2, att=True)["att"][l_n][0, h_n].numpy()
print(f"second story, L{l_n}H{h_n}: top key of each query that follows a name:")
for q in range(1, len(toks2)):
    if any(int(ids2[0, k]) in NAME_IDS for k in range(q)) and toks2[q].strip() in ("he", "she", "him", "his", "They", "they", "Ben", "Sam", "said"):
        best = int(np.argmax(A2[q, :q + 1]))
        print(f"  query {toks2[q]!r:>8} at {q:>3} -> {toks2[best]!r} at {best}  ({A2[q, best]:.2f})")
save_csv("failure-one-head-per-window.csv", ["window_rank", "name_score"], [{"window_rank": i, "name_score": round(float(v), 3)} for i, v in enumerate(np.sort(per_win))])

# %% [markdown]
# Symptom: on the fixed story this head looks like "the head that finds the name". Does it do that
# on every window? How would you decide which of "it looks at names", "it looks at the first
# occurrence of anything repeated", "it looks at the token two words back" explains the pattern, using
# only data like the table above? What would a fair test of "this head tracks the subject" need?

# %% [markdown]
# ### 9c · Attention is not explanation
#
# Which heads look important in the pictures, and which heads *are* important when removed? Compare
# three heads: the one with the **sharpest** pattern (lowest entropy), the one that looked like a name
# head in 9b (largest name score), and the one with the **flattest** pattern (highest entropy, close to
# a plain average). Then compare the *ranking* of all 16 heads by each pattern score with their ranking
# by the damage their removal does.

# %%
l_s, h_s = np.unravel_index(int(np.argmin(HS["entropy"])), HS["entropy"].shape)
l_fl, h_fl = np.unravel_index(int(np.argmax(HS["entropy"])), HS["entropy"].shape)
rows_c = []
print(f"{'head':>6} {'pattern':>40} | {'val loss, zeroed':>17} {'(delta)':>8} | {'val loss, mean-ablated':>23} {'(delta)':>8}")
for (l, h), why in (((l_s, h_s), f"sharpest: entropy {HS['entropy'][l_s, h_s]:.2f}, prev-token {HS['prev'][l_s, h_s]:.2f}"),
                    ((l_n, h_n), f"largest name score {HS['name'][l_n, h_n]:.2f}x"),
                    ((l_fl, h_fl), f"flattest: entropy {HS['entropy'][l_fl, h_fl]:.2f}")):
    z, m = tab[(f"L{l}H{h}", "zero")], tab[(f"L{l}H{h}", "mean")]
    print(f"L{l}H{h}   {why:>40} | {z['val_loss']:17.4f} {z['val_loss'] - base['val_loss']:+8.4f} | {m['val_loss']:23.4f} {m['val_loss'] - base['val_loss']:+8.4f}")
    rows_c.append({"head": f"L{l}H{h}", "pattern": why, "val_loss_zero": z["val_loss"], "val_delta_zero": round(z["val_loss"] - base["val_loss"], 4),
                   "val_loss_mean": m["val_loss"], "val_delta_mean": round(m["val_loss"] - base["val_loss"], 4)})
print(f"baseline: validation loss {base['val_loss']:.4f} (standard error of a 256-window mean: about 0.02)")
save_csv("failure-attention-vs-ablation.csv", list(rows_c[0]), rows_c)


def ranks(v):
    o = np.argsort(-np.asarray(v)); r = np.empty(len(v), dtype=int); r[o] = np.arange(len(v)); return r


def spearman(a, b):
    ra, rb = ranks(a).astype(float), ranks(b).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


delta = [r["val_delta_zero"] for r in head_rows]
print("\nrank correlation (Spearman) between a pattern score and the loss increase when the head is zeroed, 16 heads:")
for key in ("prev_score", "story_start_score", "name_x_uniform", "induction_score"):
    print(f"  {key:>16}: {spearman([r[key] for r in head_rows], delta):+.2f}")
print("  entropy (sharper = more striking): " + f"{spearman([-r['entropy_ratio'] for r in head_rows], delta):+.2f}")
print("\nheads by damage when zeroed (validation loss increase):")
for r in sorted(head_rows, key=lambda r: -r["val_delta_zero"])[:16]:
    print(f"  L{r['layer']}H{r['head']}: {r['val_delta_zero']:+.4f} (mean-ablation {r['val_delta_mean']:+.4f})   prev {r['prev_score']:.2f} first {r['first_score']:.2f} name {r['name_x_uniform']:.1f} entropy {r['entropy_ratio']:.2f}")

# %% [markdown]
# Symptom: read the three rows and the rank correlations. Does the pattern that looks most striking
# predict the damage? Which head hurts the loss most, and what does its pattern look like? Which of the
# two kinds of ablation (zero, mean) would you trust, and where do they disagree? What does the table
# say about using "where a head looks" to decide which heads a smaller model can drop? What would you
# measure instead, and what does a loss increase still *not* tell you about what the head computes?

# %% [markdown]
# ## 10 · Versions tested

# %%
print(f"Python {platform.python_version()} | PyTorch {torch.__version__} | tiktoken {tiktoken.__version__} | numpy {np.__version__} | matplotlib {matplotlib.__version__}")
print(f"machine {platform.system()} {platform.machine()} | device cpu | checkpoint {CKPT} (step {ck['step']}) | whole notebook {time.time() - T0:.0f} s")
