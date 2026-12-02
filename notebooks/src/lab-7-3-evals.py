# %% [markdown]
# # Lab 7.3 · A Tiny Eval Harness and the Serving Metrics That Matter
#
# **Goal:** build the smallest honest evaluation harness for a language model: perplexity and bits per
# byte on held-out text (for the Vol 3 GPT and the serving model), a multiple-choice benchmark you write
# yourself, scored by the log-likelihood of each option, bootstrap confidence intervals, a fair comparison
# of the serving model in 16 bits and in 4 bits, a contamination check by n-gram overlap, and the serving
# numbers worth an alert, read from the measurements of Lab 6.2. Then break the harness three ways.
#
# **Runs on:** an NVIDIA GPU with at least 12 GB for everything (the book's numbers come from an RTX 3060
# 12 GB). Without a GPU the notebook uses the 0.5 B sibling of the serving model in float32, skips the 4-bit
# rows and the training of the overfitting GPT shrinks to a few steps; every number is then different, the
# method is the same. Install: `uv run --with torch --with transformers --with bitsandbytes --with accelerate
# --with tiktoken --with numpy --with pandas --with matplotlib jupyter lab`. The first run downloads about
# 3 GB of weights for the serving model, 1 GB for its 0.5 B sibling and 120 MB of TinyStories (no login). Run it
# from the repository root or from `notebooks/`: it reads the Vol 3 checkpoint
# (`data/lab-3-3-tinygpt/tinygpt-reference.pt`) and Lab 6.2's CSV files from `data/`.
#
# **Versions tested:** printed by the last cell.

# %%
import csv
import gc
import hashlib
import json
import math
import os
import pathlib
import platform
import random
import re
import subprocess
import time
import urllib.request
import warnings
from dataclasses import dataclass

import numpy as np
import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

warnings.filterwarnings("ignore")
transformers.logging.set_verbosity_error()
torch.set_grad_enabled(False)          # an evaluation lab; the one training cell turns gradients on locally

try:
    import bitsandbytes as bnb
    from transformers import BitsAndBytesConfig
    HAVE_BNB = torch.cuda.is_available()
except Exception as e:                  # not installed, or no CUDA build for this machine
    bnb, HAVE_BNB = None, False
    print("bitsandbytes not available:", type(e).__name__)

ON_GPU = torch.cuda.is_available() and os.environ.get("LAB_DEVICE", "cuda") == "cuda"
DEVICE = "cuda" if ON_GPU else "cpu"
FAST = os.environ.get("LAB_FAST", "0") == "1"          # tiny settings: a quick check that every cell runs
N_STORIES = 60 if FAST else 100000                      # at most this many held-out stories are scored
BOOT_B = 1000 if FAST else 10000                        # bootstrap resamples

# The models (data/models.json), pinned to exact revisions.
SERVING = ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306")
SMALL = ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775")
MAIN = SERVING if ON_GPU else SMALL                      # without a GPU the 0.5 B model plays the serving model
DTYPE = torch.float16 if ON_GPU else torch.float32
LN2 = math.log(2)
print("PyTorch", torch.__version__, "| transformers", transformers.__version__, "| device:", DEVICE,
      "| fast" if FAST else "", "| bitsandbytes", getattr(bnb, "__version__", "none"))
print("serving model:", MAIN[0], "@", MAIN[1][:10], "| dtype:", str(DTYPE).replace("torch.", ""))


def free():
    gc.collect()
    if ON_GPU:
        torch.cuda.empty_cache()


def find_dir(*names):
    for base in (pathlib.Path("data"), pathlib.Path("../data")):
        if base.is_dir():
            return base.joinpath(*names)
    return pathlib.Path(".").joinpath(*names)


def cache_dir():
    for candidate in (pathlib.Path(".work"), pathlib.Path("../.work")):
        if candidate.is_dir():
            return candidate
    return pathlib.Path(".")


def out_dir():
    forced = os.environ.get("LAB_OUT_DIR")
    if forced:
        d = pathlib.Path(forced)
        d.mkdir(parents=True, exist_ok=True)
        return d
    for candidate in (pathlib.Path("data"), pathlib.Path("../data")):
        if candidate.is_dir():
            d = candidate / "lab-7-3-evals"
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


MACHINE = torch.cuda.get_device_name(0) if ON_GPU else f"{platform.system()} {platform.machine()} (cpu)"

# %% [markdown]
# ## 1 · Predict first
#
# Write your answers down before you run anything below; the cells that follow print the real numbers.
#
# 1. **Bits per byte.** The Vol 3 GPT has a validation loss of about 2.065 nats per token (Lab 3.3) and
#    its tokens are about 4.2 bytes each on TinyStories. How many bits per byte is that? (1 nat = 1.4427 bits.)
# 2. **Who wins.** On held-out TinyStories, which has the lower bits per byte: the 3.3 M-parameter GPT trained
#    only on TinyStories, or the 1.5 B-parameter general model that has never been tuned for it? By how much?
# 3. **Error bars.** A model gets 56 of 70 questions right (80 %). Using `1.96 × sqrt(p (1 - p) / n)`, how
#    wide is the 95 % interval, in points of accuracy?
# 4. **Quantization.** Lab 6.3 measured +8.9 % perplexity for NF4. On a 70-question multiple-choice set, how many
#    questions do you expect the 4-bit model to lose? Will the interval around its accuracy overlap the 16-bit one?
# 5. **Length.** Two options for the same question: " Paris" (1 token) and " the capital city of France" (5
#    tokens). If the model gives every token an average log-probability of -1.0, which option has the higher *sum*
#    of log-probabilities? Which has the higher *mean per token*?
# 6. **Overlap.** Your own story-style question is 30 words long. How many of its 8-word sequences do you expect to find
#    word for word in 20,000 TinyStories stories: none, a few or most?

# %%
PREDICT = {"bits_per_byte_gpt": None, "winner_and_gap": None, "ci_width_points": None, "nf4_questions_lost": None,
           "longer_option_wins_on_sum": None, "overlap_8grams": None}
print(PREDICT)

# %% [markdown]
# ## 2 · Build: held-out text and the Vol 3 GPT
#
# **Held-out means the model never trained on it.** Lab 3.3 cut TinyStories into a random 98 % of the stories
# for training and 2 % for validation (numpy seed 0). Here we cut it the same way, so the validation stories are
# exactly the ones the Vol 3 GPT has never seen. We keep only stories of at most 255 GPT-2 tokens: that way the
# GPT's 256-token context holds a whole story, and *every model sees the same complete stories*, which is what
# lets us compare models with different tokenizers (section 3).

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

text = RAW.read_bytes().decode("utf-8", errors="ignore")
stories = [s.strip() for s in text.split("<|endoftext|>")][:-1]      # the last one is cut off
del text
cut = int(len(stories) * 0.98)
order = np.random.default_rng(0).permutation(len(stories))          # Lab 3.3's split, step for step
train_stories = [stories[i] for i in order[:cut]]
val_stories = [stories[i] for i in order[cut:]]
del stories
print(f"stories: train {len(train_stories):,}, validation {len(val_stories):,}")

# %% [markdown]
# Now the Vol 3 GPT. The classes are pasted from Lab 3.3 without change; the checkpoint is the one Lab 3.3's
# reference run saved (step 8,000). Its vocabulary is renumbered to the GPT-2 tokens that occur in TinyStories
# (`vocab_gpt2_ids` in the checkpoint), so a text that contains another token cannot be encoded.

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
        if manual:
            att = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))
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
        x = x + self.attn(self.ln1(x), manual=manual)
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

    def forward(self, idx, targets=None, manual=False):
        B, T = idx.shape
        assert T <= self.c.block_size, f"context {T} is longer than block_size {self.c.block_size}"
        x = self.drop(self.wte(idx) + self.wpe(torch.arange(T, device=idx.device)))
        for block in self.blocks:
            x = block(x, manual=manual)
        logits = self.lm_head(self.ln_f(x))
        loss = None if targets is None else F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss


CKPT = find_dir("lab-3-3-tinygpt", "tinygpt-reference.pt")
ckpt = torch.load(CKPT, map_location="cpu", weights_only=True)
used = ckpt["vocab_gpt2_ids"]                                        # our id -> GPT-2 id
to_new = {t: i for i, t in enumerate(used)}
V = len(used)
vol3 = GPT(GPTConfig(**ckpt["config"]))
vol3.load_state_dict(ckpt["model"])
vol3 = vol3.to(DEVICE).eval()
print(f"Vol 3 GPT: {sum(p.numel() for p in vol3.parameters()):,} weights, vocabulary {V:,}, checkpoint step {ckpt['step']:,}")


def gpt_encode(s):                                                   # text -> ids of OUR vocabulary
    return [to_new[t] for t in enc.encode_ordinary(s)]


# %% [markdown]
# **A check before we trust anything.** Rebuild Lab 3.3's validation array (every story followed by `<eot>`) and
# measure the loss over all its non-overlapping 256-token windows. Lab 3.3's reference run printed 2.0653 over
# 2,240 windows (in bfloat16 autocast); this is the same quantity in float32. If it does not match, the split or the
# checkpoint is wrong, and nothing below means anything.

# %%
val_flat = []
for st in val_stories:
    val_flat.extend(gpt_encode(st) + [to_new[EOT]])
val_flat = np.array(val_flat, dtype=np.int64)
T = 256
n_full = (len(val_flat) - 1) // T
losses = []
for i in range(0, n_full, 64):
    xs = np.stack([val_flat[j * T:(j + 1) * T] for j in range(i, min(n_full, i + 64))])
    ys = np.stack([val_flat[j * T + 1:(j + 1) * T + 1] for j in range(i, min(n_full, i + 64))])
    lg = vol3(torch.from_numpy(xs).to(DEVICE))[0].float()
    pt = F.cross_entropy(lg.reshape(-1, V), torch.from_numpy(ys).to(DEVICE).reshape(-1), reduction="none").view(-1, T).mean(1)
    losses.append(pt.cpu())
losses = torch.cat(losses)
print(f"validation tokens {len(val_flat):,} (Lab 3.3: 573,450) | {n_full:,} windows | mean loss {losses.mean():.4f} nats "
      f"(Lab 3.3, bf16: 2.0653) | perplexity {math.exp(losses.mean()):.2f}")

# %% [markdown]
# ## 3 · Build: perplexity by hand, and why bits per byte
#
# **Perplexity is `exp` of the mean negative log-probability of each true next token.** Scoring a story means one
# forward pass over `[start token] + story` and reading, at every position, the probability the model gave the
# token that actually came next. The start token is `<eot>` for the GPT (it is how Lab 3.3 separated stories) and
# Qwen's `<|endoftext|>`, its document separator, for Qwen; it is not scored, so every token of the story is.
#
# **A per-token number belongs to a tokenizer.** The GPT splits a story into fewer, bigger tokens than Qwen does
# (or the other way round), and a model that must predict more tokens spreads the same information over more
# predictions. To compare the two we divide the *total* negative log-likelihood by the *bytes* of the text:
# `bits per byte = total NLL in bits / bytes`. The text is the same, so its byte count is the same for both.

# %%
def short_enough(s):
    return len(enc.encode_ordinary(s)) <= 255


val_short = [s for s in val_stories if short_enough(s)][:N_STORIES]
train_short = [s for s in train_stories[:6 * max(1, len(val_short))] if short_enough(s)][:len(val_short)]
val_bytes = np.array([len(s.encode("utf-8")) for s in val_short], dtype=np.float64)
train_bytes = np.array([len(s.encode("utf-8")) for s in train_short], dtype=np.float64)
print(f"held-out stories of at most 255 GPT-2 tokens: {len(val_short):,} of {len(val_stories):,} validation stories "
      f"({100 * len(val_short) / len(val_stories):.0f} %), {int(val_bytes.sum()):,} bytes; "
      f"{len(train_short):,} training stories for comparison")


@torch.no_grad()
def score_stories(forward, id_lists, bos, vocab, batch):
    """forward(x, attn_mask) -> logits [B, L, V]. Returns per story: NLL in nats (all story tokens) and token count."""
    n = len(id_lists)
    nll, ntok = np.zeros(n), np.zeros(n)
    order_ = sorted(range(n), key=lambda i: len(id_lists[i]))
    for s in range(0, n, batch):
        b = order_[s:s + batch]
        L = max(len(id_lists[i]) for i in b) + 1
        x = torch.zeros(len(b), L, dtype=torch.long)
        attn = torch.zeros(len(b), L, dtype=torch.long)
        for r, i in enumerate(b):
            seq = [bos] + id_lists[i]
            x[r, :len(seq)] = torch.tensor(seq)
            attn[r, :len(seq)] = 1
        logits = forward(x.to(DEVICE), attn.to(DEVICE)).float()
        ce = F.cross_entropy(logits[:, :-1].reshape(-1, vocab), x[:, 1:].reshape(-1).to(DEVICE), reduction="none").view(len(b), L - 1)
        m = attn[:, 1:].to(DEVICE).float()
        tot = (ce * m).sum(1).cpu().numpy()
        for r, i in enumerate(b):
            nll[i], ntok[i] = tot[r], len(id_lists[i])
    return nll, ntok


def gpt_forward(x, attn):
    return vol3(x)[0]


def hf_scorer(mdl, tk):
    bos = tk.convert_tokens_to_ids("<|endoftext|>")
    return (lambda x, attn: mdl(input_ids=x, attention_mask=attn).logits), bos, mdl.config.vocab_size


def bootstrap_stats(n, fn, B=None, seed=0, chunk=500):
    """fn(idx) -> one statistic per row of idx, where idx[b] is a resample (with replacement) of range(n)."""
    B = B or BOOT_B
    rng = np.random.default_rng(seed)
    out = []
    for s in range(0, B, chunk):
        out.append(fn(rng.integers(0, n, size=(min(chunk, B - s), n))))
    return np.concatenate(out)


def ci95(stats):
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def bpb_row(model_name, kind, nll, ntok, nbytes):
    """Total bits over total bytes, with a bootstrap over stories."""
    bpb = nll.sum() / nbytes.sum() / LN2
    lo, hi = ci95(bootstrap_stats(len(nll), lambda idx: nll[idx].sum(1) / nbytes[idx].sum(1) / LN2))
    return {"model": model_name, "text": kind, "stories": len(nll), "tokens": int(ntok.sum()), "bytes": int(nbytes.sum()),
            "bytes_per_token": round(nbytes.sum() / ntok.sum(), 3), "ppl_per_token": round(math.exp(nll.sum() / ntok.sum()), 3),
            "bits_per_byte": round(bpb, 4), "bpb_ci_lo": round(lo, 4), "bpb_ci_hi": round(hi, 4)}


ppl_rows, PER_STORY = [], {}          # PER_STORY[model] = (nll nats, tokens) on the held-out stories, for paired comparisons

g_val = [gpt_encode(s) for s in val_short]
g_train = [gpt_encode(s) for s in train_short]
nll_v, ntok_v = score_stories(gpt_forward, g_val, to_new[EOT], V, 64)
nll_t, ntok_t = score_stories(gpt_forward, g_train, to_new[EOT], V, 64)
PER_STORY["Vol 3 GPT"] = (nll_v, ntok_v)
ppl_rows.append(bpb_row("Vol 3 GPT (3.3 M)", "held-out stories", nll_v, ntok_v, val_bytes))
ppl_rows.append(bpb_row("Vol 3 GPT (3.3 M)", "its own training stories", nll_t, ntok_t, train_bytes))
for r in ppl_rows:
    print(f"{r['model']:20s} {r['text']:26s} {r['stories']:5d} stories {r['tokens']:8,d} tokens {r['bytes'] / r['tokens']:5.2f} bytes/token  "
          f"ppl {r['ppl_per_token']:7.3f}  bits/byte {r['bits_per_byte']:.4f}  [{r['bpb_ci_lo']:.4f}, {r['bpb_ci_hi']:.4f}]")

# %% [markdown]
# Now the Qwen models: the 0.5 B sibling and the serving model in 16 bits, then in 4 bits (NF4, the bitsandbytes
# loader of Lab 6.3). Each is scored on the *same* held-out stories. Qwen's tokenizer is `AutoTokenizer`; its
# stories are tokenized without special tokens, and the `<|endoftext|>` start token is added by `score_stories`.

# %%
def load_qwen(spec, kind="fp16"):
    mid, rev = spec
    if kind == "fp16":
        m = AutoModelForCausalLM.from_pretrained(mid, revision=rev, dtype=DTYPE, **({"device_map": {"": 0}} if ON_GPU else {}))
    else:
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        m = AutoModelForCausalLM.from_pretrained(mid, revision=rev, dtype=torch.float16, quantization_config=q, device_map={"": 0})
    return m.eval()


tok = AutoTokenizer.from_pretrained(MAIN[0], revision=MAIN[1])          # same tokenizer for 0.5 B and 1.5 B
q_val = [tok(s, add_special_tokens=False).input_ids for s in val_short]
q_train = [tok(s, add_special_tokens=False).input_ids for s in train_short]
print(f"Qwen tokens on the held-out stories: {sum(map(len, q_val)):,} ({val_bytes.sum() / sum(map(len, q_val)):.2f} bytes/token)")

QWEN_PLAN = [("Qwen2.5-0.5B-Instruct fp16", SMALL, "fp16")]
QWEN_PLAN += [("Qwen2.5-1.5B-Instruct fp16", SERVING, "fp16")] if ON_GPU else []
QWEN_PLAN += [("Qwen2.5-1.5B-Instruct NF4", SERVING, "nf4")] if (ON_GPU and HAVE_BNB) else []
QWEN_NAMES = [p[0] for p in QWEN_PLAN]
SERV_NAME = "Qwen2.5-1.5B-Instruct fp16" if ON_GPU else QWEN_NAMES[0]
for name, spec, kind in QWEN_PLAN:
    mdl = load_qwen(spec, kind)
    fwd, bos, vocab = hf_scorer(mdl, tok)
    t0 = time.time()
    nll_v, ntok_v = score_stories(fwd, q_val, bos, vocab, 4)
    PER_STORY[name] = (nll_v, ntok_v)
    ppl_rows.append(bpb_row(name, "held-out stories", nll_v, ntok_v, val_bytes))
    r = ppl_rows[-1]
    print(f"{name:28s} {r['stories']:5d} stories {r['tokens']:8,d} tokens {r['bytes'] / r['tokens']:5.2f} bytes/token  "
          f"ppl {r['ppl_per_token']:7.3f}  bits/byte {r['bits_per_byte']:.4f}  [{r['bpb_ci_lo']:.4f}, {r['bpb_ci_hi']:.4f}]  ({time.time() - t0:.0f} s)")
    del mdl
    free()
save_csv("perplexity.csv", ppl_rows)

# %% [markdown]
# Questions: which model has the lower perplexity *per token*, and which the lower bits per byte? Do the two
# rankings agree? Look at the bytes per token of each model: here the two tokenizers cut TinyStories into pieces of
# almost the same size, so the per-token numbers are close to comparable by luck. What happens when the sizes differ
# (Lab 6.3's failure playground 7b did it on WikiText-2)? Is a model trained for 8,000 steps on one kind of text
# beaten by a general model about 470 times its size (1,543,714,304 against 3,263,232 weights)?

# %% [markdown]
# ## 4 · Build: a multiple-choice set you write, scored by log-likelihood
#
# **A multiple-choice benchmark asks the model nothing: it reads the probability the model gives each option.**
# For a prompt and four options, run the model on `prompt + option` for each option and add up the log-probabilities
# of the option's tokens given the prompt. The answer the model "chooses" is the option it finds most likely. No
# sampling, no parsing of generated text, no temperature: the score is deterministic.
#
# **Length changes the sum.** Each extra token adds a negative number, so a long option is penalised just for being
# long. Two common fixes: divide by the number of tokens (*per-token*), or by the number of bytes (*per-byte*, which
# does not depend on the tokenizer). The harness reports all three; which one is right depends on whether the
# options differ in length for reasons unrelated to being correct.
#
# The set below is 70 questions written for this book, no copied text: 40 facts and common sense (`F`) and 30
# short story openings with four possible next sentences (`S`, in TinyStories style, so that the Vol 3 GPT can
# try them). The correct option is written first here and the order is shuffled with a fixed seed, so the position of
# the answer carries no signal.

# %%
FACTS = [  # (question, correct, [wrong, wrong, wrong])
    ("What color do you get when you mix blue and yellow paint?", "green", ["purple", "orange", "grey"]),
    ("Which animal gives us wool?", "a sheep", ["a cow", "a hen", "a horse"]),
    ("What do bees make?", "honey", ["milk", "bread", "silk"]),
    ("Which planet do we live on?", "Earth", ["Mars", "Venus", "Jupiter"]),
    ("What is frozen water called?", "ice", ["steam", "fog", "dew"]),
    ("Which of these is a fruit?", "a banana", ["a carrot", "a potato", "an onion"]),
    ("What is the opposite of hot?", "cold", ["wet", "tall", "loud"]),
    ("Which season comes right after winter?", "spring", ["summer", "autumn", "rain"]),
    ("What is the capital of France?", "Paris", ["Rome", "Madrid", "Berlin"]),
    ("How many legs does a spider have?", "eight", ["six", "four", "ten"]),
    ("Which gas do humans need to breathe?", "oxygen", ["helium", "neon", "chlorine"]),
    ("Which is the largest ocean on Earth?", "the Pacific Ocean", ["the Atlantic Ocean", "the Indian Ocean", "the Arctic Ocean"]),
    ("What is 7 plus 5?", "12", ["11", "13", "10"]),
    ("At sea level, water boils at what temperature?", "100 degrees Celsius", ["50 degrees Celsius", "10 degrees Celsius", "200 degrees Celsius"]),
    ("Which organ pumps blood around the body?", "the heart", ["the lungs", "the stomach", "the liver"]),
    ("What is the chemical formula of water?", "H2O", ["CO2", "NaCl", "O2"]),
    ("Who wrote the play Romeo and Juliet?", "William Shakespeare", ["Charles Dickens", "Mark Twain", "Jane Austen"]),
    ("What is the largest planet in our solar system?", "Jupiter", ["Saturn", "Earth", "Neptune"]),
    ("Which of these animals is not a mammal?", "a shark", ["a whale", "a bat", "a dolphin"]),
    ("Which of these animals is a reptile?", "a snake", ["a frog", "a dolphin", "a rabbit"]),
    ("What does a caterpillar turn into?", "a butterfly", ["a beetle", "a worm", "a spider"]),
    ("What is the largest organ of the human body?", "the skin", ["the liver", "the heart", "the brain"]),
    ("How many minutes are in one hour?", "60", ["30", "100", "24"]),
    ("Which metal is liquid at room temperature?", "mercury", ["iron", "copper", "gold"]),
    ("Which land animal is the tallest?", "the giraffe", ["the elephant", "the horse", "the bear"]),
    ("What is the main language spoken in Brazil?", "Portuguese", ["Spanish", "French", "English"]),
    ("What is the longest bone in the human body?", "the thigh bone", ["the skull", "a rib", "the arm bone"]),
    ("Which part of a plant takes in water from the soil?", "the roots", ["the leaves", "the flowers", "the seeds"]),
    ("What is the square root of 81?", "9", ["8", "7", "18"]),
    ("In which country is the city of Tokyo?", "Japan", ["China", "Korea", "Thailand"]),
    ("What do we call animals that eat only plants?", "herbivores", ["carnivores", "predators", "scavengers"]),
    ("Which gas do plants take in from the air to make food?", "carbon dioxide", ["oxygen", "nitrogen", "helium"]),
    ("Who painted the Mona Lisa?", "Leonardo da Vinci", ["Vincent van Gogh", "Pablo Picasso", "Claude Monet"]),
    ("Which river flows through Cairo, the capital of Egypt?", "the Nile", ["the Amazon", "the Danube", "the Thames"]),
    ("What is the smallest prime number?", "2", ["1", "3", "5"]),
    ("Which element has the chemical symbol Fe?", "iron", ["fluorine", "lead", "silver"]),
    ("In what year did humans first land on the Moon?", "1969", ["1959", "1979", "1989"]),
    ("If you have 3 apples and eat 1, how many are left?", "2", ["1", "3", "4"]),
    ("Which is longer, one kilometer or one mile?", "one mile", ["one kilometer", "they are the same length", "neither has a length"]),
    ("What is the freezing point of water in degrees Celsius?", "0 degrees", ["32 degrees", "100 degrees", "minus 10 degrees"]),
]
STORIES = [  # (opening, correct next sentence, [wrong, wrong, wrong])
    ("Tom had a red ball. He threw it high into the sky. The ball came down and got stuck in a tree.",
     "Tom asked his dad to help him get it back.",
     ["Tom put on his hat and baked a cake.", "The ball began to sing a song to the moon.", "Tom was glad because it was snowing in the kitchen."]),
    ("Mia was very hungry. She went to the kitchen and opened the fridge.",
     "She found an apple and ate it.",
     ["She put on her shoes and fell asleep in the bath.", "She gave the fridge a big hug and said goodbye to it for the whole day.", "She flew up to the roof to count the stars."]),
    ("It was raining outside. Ben did not want to get wet.",
     "He took an umbrella before he went out.",
     ["He jumped into the biggest puddle he could find and laughed.", "He took off all his clothes.", "He painted the sun on the wall."]),
    ("Anna found a small bird in the garden. Its wing was hurt.",
     "Anna gently picked it up and took it home to help it.",
     ["Anna threw the bird into the pond.", "Anna said that she did not see anything at all.", "Anna drove the bird to the airport in a big car."]),
    ("The dog was barking loudly at the door. Sam opened it and saw his friend Lily standing there.",
     "The dog stopped barking and wagged its tail.",
     ["The dog turned into a tiny frog.", "Lily said that she was not Lily.", "Sam shut the door and never opened it again for a hundred years."]),
    ("Lily wanted to bake a cake for her mom. She mixed the flour, the eggs and the sugar in a big bowl.",
     "Then she poured it into a pan and put it in the oven.",
     ["Then she threw the bowl out of the window.", "Then she put the bowl on her head and went to the zoo.", "Then she said the cake was a bird."]),
    ("Max was playing with his toy car. Suddenly, a wheel fell off.",
     "Max felt sad, but his sister said she could fix it.",
     ["Max was happy and clapped his hands.", "Max ate the wheel.", "The wheel was the sun."]),
    ("Sara and her grandma went to the park. They sat on a bench and watched the ducks swim in the pond.",
     "Sara threw some bread to the ducks.",
     ["Sara swam with the ducks to the other side of the sea in her shoes.", "Grandma climbed up the tree and fell asleep on a cloud.", "The ducks drove a bus home."]),
    ("Jack was afraid of the dark. At night he always asked his mom to leave the light on.",
     "One night his mom gave him a small lamp to keep by his bed.",
     ["One night Jack turned off all the lights and was not afraid at all of anything.", "One night Jack built a house on the moon.", "One night the dark asked Jack to leave the light on."]),
    ("Emma planted a seed in a pot and gave it water every day.",
     "After a few days, a small green leaf came out of the soil.",
     ["After a few days, the pot turned into a big red car.", "She forgot the pot and never looked at it again, and it grew very tall.", "After a few days, the seed said hello and went to school."]),
    ("The boys were building a sand castle on the beach. A big wave came and washed over it.",
     "The castle was gone, so they started to build a new one farther from the water.",
     ["The castle got bigger and bigger and the boys cheered.", "The boys jumped on the wave and flew away like birds.", "The waves went to sleep."]),
    ("Grandpa told Lucy a story every night before bed. Tonight she was very tired.",
     "She closed her eyes and fell asleep before the story ended.",
     ["She jumped up and ran around the house ten times, shouting loudly.", "She told Grandpa to go outside.", "She turned the story into a sandwich."]),
    ("A little fox was lost in the forest. It was getting dark and it was cold.",
     "The fox saw a light far away and walked toward it.",
     ["The fox took a swim in the hot desert.", "The fox bought a new car.", "The fox was warm, so it took off its coat and walked away from the light."]),
    ("Ella got a new bike for her birthday. She wanted to ride it right away.",
     "She put on her helmet and rode down the street.",
     ["She put the bike in the bath and washed her hair.", "She said she did not like birthdays and gave the bike back.", "She ate the bike."]),
    ("Peter's cat would not come down from the roof. It meowed and meowed.",
     "Peter got a ladder and slowly climbed up to help.",
     ["Peter went to the zoo to see a lion.", "Peter laughed and said the cat was a bird.", "Peter closed his eyes and counted to a hundred, and the cat did not mind."]),
    ("It was Zoe's first day at school. She felt a little nervous.",
     "Her teacher smiled and showed her where to sit.",
     ["Her teacher was a big green dragon who breathed fire.", "Zoe ate her lunch under her desk and then took a nap in the car.", "Zoe went to the park."]),
    ("Dan and his dad went fishing at the lake. Dan sat very still and held the rod.",
     "Soon he felt a tug and pulled up a small fish.",
     ["Soon he fell asleep and dreamed of the sea and the fish ate his hat.", "Soon the lake got up and walked away.", "Soon his dad caught a bus."]),
    ("The ice cream was melting in the sun. Rosa licked it as fast as she could.",
     "Some of it dripped on her shirt and she laughed.",
     ["The ice cream turned into a hot cup of tea.", "Rosa put the ice cream in the oven to keep it cold.", "The sun said it was sorry and went away."]),
    ("Leo was learning to swim. At first he was scared of the deep water.",
     "His teacher held his hand until he felt brave enough to try.",
     ["Leo jumped in the deep water and swam like a fish on the first day without any help from anyone.", "His teacher became a tree.", "Leo painted the water blue."]),
    ("Nora saw a rainbow in the sky after the rain.",
     "She ran to tell her brother so he could see it too.",
     ["She put the rainbow in her pocket and took it home to eat.", "She was sad because it was night.", "She closed the sky."]),
    ("Sam lost his favorite toy at the store. He looked everywhere for it.",
     "A kind woman found it and gave it back to him with a smile.",
     ["Sam bought the whole store and flew away.", "The toy came back and asked Sam where he had been, because it was the one who was lost.", "Sam was happy because he had never owned a toy."]),
    ("The farmer woke up early every morning to feed the animals.",
     "First he gave the chickens some corn, and then he gave the cows some hay.",
     ["First he gave the moon some corn, and then he gave the cows to the sun.", "The animals fed the farmer breakfast, lunch and dinner, and then they went to bed.", "He slept until noon."]),
    ("Mia and Ben shared one big cookie. Mia broke it in two pieces.",
     "She gave Ben the bigger piece and kept the smaller one.",
     ["She ate both pieces and Ben said thank you.", "She put the pieces in the sky.", "She threw the cookie to the cow, who was not hungry."]),
    ("A big storm came and the wind blew very hard. The little house shook.",
     "The family stayed inside and listened to the thunder until the storm passed.",
     ["The family went outside to fly kites in the storm and the house was happy.", "The storm sat down and had tea.", "The wind was very small and quiet."]),
    ("Tim's mom gave him some money to buy bread at the shop.",
     "Tim walked to the shop, bought the bread and brought it home.",
     ["Tim threw the money away and bought a house.", "Tim gave the bread money to the bread and the bread paid him back with a hat.", "The shop came to Tim's mom."]),
    ("The little girl wanted to draw a picture of her family. She took out her crayons and a sheet of paper.",
     "She drew her mom, her dad and her little dog under a big yellow sun.",
     ["She ate all the crayons and the paper.", "She drew a car and then she sat on the paper and cried because she did not have a family, and nobody helped her.", "She gave the sun a bath."]),
    ("Ben saw a snail on the path. He wanted to see how fast it could go.",
     "He watched it move very slowly across the stone for a long time.",
     ["It zoomed past him like a rocket.", "He asked the snail to drive him home.", "The snail was a train."]),
    ("Kim had a loose tooth. She wiggled it with her tongue all day.",
     "That night the tooth fell out and she put it under her pillow.",
     ["That night the tooth grew bigger and bigger until it was a house.", "She ate a whole bag of hard candy and her tooth did not move.", "The tooth went to school."]),
    ("Oscar and his friends played hide and seek in the garden. Oscar counted to ten with his eyes closed.",
     "Then he opened his eyes and went to look for his friends behind the trees.",
     ["Then he fell into the sea.", "Then he closed his eyes again, forgot about the game and was never seen again by anyone.", "Then the garden counted to ten for him."]),
    ("Tara was thirsty after playing outside all afternoon.",
     "She went inside and drank a big glass of water.",
     ["She put her shoes in the fridge and went back to play.", "She asked the sun to give her a glass of water.", "She was not thirsty at all, so she went to bed without a drink."]),
]
assert len(FACTS) == 40 and len(STORIES) == 30


def make_items(seed=0):
    rng = random.Random(seed)
    items = []
    for block, src in (("F", FACTS), ("S", STORIES)):
        for k, (ctx, good, bad) in enumerate(src):
            opts = [good] + list(bad)
            rng.shuffle(opts)
            items.append({"id": f"{block}{k + 1:02d}", "block": block, "context": ctx, "options": opts, "answer": opts.index(good)})
    return items


ITEMS = make_items()
print(len(ITEMS), "items;", sum(1 for i in ITEMS if i["block"] == "F"), "facts,", sum(1 for i in ITEMS if i["block"] == "S"), "stories")
print("answer positions:", [sum(1 for i in ITEMS if i["answer"] == p) for p in range(4)], "(position 0, 1, 2, 3)")
print("example:", ITEMS[0]["context"], "|", ITEMS[0]["options"], "| answer:", ITEMS[0]["options"][ITEMS[0]["answer"]])
save_csv("items.csv", [{"id": i["id"], "block": i["block"], "context": i["context"], "option_0": i["options"][0],
                        "option_1": i["options"][1], "option_2": i["options"][2], "option_3": i["options"][3],
                        "answer": i["answer"]} for i in ITEMS])

# %% [markdown]
# **The scoring function.** The prompt and each option are tokenized *separately* and joined, so the boundary is
# the same for every option; an option begins with a space (the usual BPE convention, " Paris"). The three scores
# of an option are the sum of its token log-probabilities, that sum divided by the number of tokens, and that sum
# divided by the number of bytes of the option.

# %%
FORMATS = {
    "plain": lambda q: f"Question: {q}\nAnswer:",         # the format used for the headline numbers
    "short": lambda q: f"Q: {q}\nA:",
}


def chat_prefix(tk, q):
    return tk.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def option_scores(logits_of, encode_fn, bos, ctx_text, options, space=True):
    """-> list of (sum log-prob, tokens, bytes) per option. `logits_of(ids[1, L]) -> [1, L, V]`."""
    ctx = encode_fn(ctx_text)
    out = []
    for o in options:
        piece = (" " if space else "") + o
        cont = encode_fn(piece)
        ids = torch.tensor([bos + ctx + cont]).to(DEVICE)
        lp = logits_of(ids)[0, :-1].float().log_softmax(-1)
        tgt = ids[0, 1:]
        sel = lp.gather(1, tgt[:, None])[:, 0][-len(cont):]
        out.append((float(sel.sum()), len(cont), len(piece.encode("utf-8"))))
    return out


def pick(scores, how):
    if how == "sum":
        v = [s for s, n, b in scores]
    elif how == "token":
        v = [s / n for s, n, b in scores]
    else:
        v = [s / b for s, n, b in scores]
    return int(np.argmax(v))


def run_mc(logits_of, encode_fn, bos, items, fmt="plain", tk=None):
    """Return per item the three scores, for the chosen prompt format."""
    rows = []
    for it in items:
        if it["block"] == "S":
            ctx, space = it["context"], True
        elif fmt == "chat":
            ctx, space = chat_prefix(tk, it["context"]), False
        else:
            ctx, space = FORMATS[fmt](it["context"]), True
        sc = option_scores(logits_of, encode_fn, bos, ctx, it["options"], space)
        rows.append({"id": it["id"], "block": it["block"], "answer": it["answer"], "scores": sc,
                     **{f"pick_{h}": pick(sc, h) for h in ("sum", "token", "byte")}})
    return rows


# %%
def encodable(it):
    """Can the Vol 3 GPT's renumbered vocabulary encode every piece of this item?"""
    try:
        for o in it["options"] + [it["context"]]:
            gpt_encode(" " + o)
        return True
    except KeyError:
        return False


MC = {}          # MC[(model, format)] = per-item rows
gpt_items = [i for i in ITEMS if i["block"] == "S" and encodable(i)]
print(f"story items the Vol 3 GPT can read: {len(gpt_items)} of 30 (the others contain a token that never occurs in its training slice)")
vol3_rows = run_mc(lambda ids: vol3(ids)[0], gpt_encode, [to_new[EOT]], gpt_items, "plain")
MC[("Vol 3 GPT", "plain")] = vol3_rows


def accuracy(rows, how, block=None):
    sel = [r for r in rows if block is None or r["block"] == block]
    return np.array([1.0 if r[f"pick_{how}"] == r["answer"] else 0.0 for r in sel]), sel


for name, spec, kind in QWEN_PLAN:
    mdl = load_qwen(spec, kind)
    fn = lambda ids, m=mdl: m(input_ids=ids).logits
    enc_q = lambda s: tok(s, add_special_tokens=False).input_ids
    for fmt in ("plain", "short", "chat"):          # the other formats change only the fact questions
        MC[(name, fmt)] = run_mc(fn, enc_q, [], ITEMS if fmt == "plain" else [i for i in ITEMS if i["block"] == "F"], fmt, tk=tok)
    del mdl
    free()
print("scored models/formats:", sorted({f"{m} / {f}" for m, f in MC}))

# %% [markdown]
# ### Accuracy with a bootstrap interval
#
# **A score on 70 questions is one draw; the interval says how far another draw could land.** The *bootstrap*:
# treat the 70 results (1 for right, 0 for wrong) as the whole population, resample 70 of them *with replacement*
# 10,000 times, take the accuracy of each resample, and read the 2.5th and 97.5th percentiles of those 10,000
# numbers. No formula, and it works for any statistic (a difference, a ratio of totals).

# %%
acc_rows = []
for (name, fmt), rows in MC.items():
    for block in (None, "F", "S"):
        for how in ("sum", "token", "byte"):
            a, sel = accuracy(rows, how, block)
            if len(a) == 0:
                continue
            lo, hi = ci95(bootstrap_stats(len(a), lambda idx, a=a: a[idx].mean(1)))
            acc_rows.append({"model": name, "format": fmt, "block": block or "all", "normalisation": how, "items": len(a),
                             "correct": int(a.sum()), "accuracy": round(a.mean(), 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4)})
save_csv("mc-accuracy.csv", acc_rows)
print(f"{'model':28s} {'format':6s} {'block':5s} {'norm':5s} {'n':>3s} {'correct':>7s}  accuracy  95 % interval")
for r in acc_rows:
    if r["format"] == "plain" and r["normalisation"] == "byte":
        print(f"{r['model']:28s} {r['format']:6s} {r['block']:5s} {r['normalisation']:5s} {r['items']:3d} {r['correct']:7d}  "
              f"{100 * r['accuracy']:6.1f} %  [{100 * r['ci_lo']:5.1f} %, {100 * r['ci_hi']:5.1f} %]")
print("\nthe three normalisations, serving model (or its stand-in), all items, plain format:")
for r in acc_rows:
    if r["model"] == SERV_NAME and r["format"] == "plain" and r["block"] == "all":
        print(f"  {r['normalisation']:5s}: {r['correct']}/{r['items']} = {100 * r['accuracy']:.1f} %")
per_item = []
for (name, fmt), rows in MC.items():
    for r in rows:
        per_item.append({"model": name, "format": fmt, "id": r["id"], "block": r["block"], "answer": r["answer"],
                         "pick_sum": r["pick_sum"], "pick_token": r["pick_token"], "pick_byte": r["pick_byte"]})
save_csv("mc-per-item.csv", per_item)

# %% [markdown]
# ## 5 · Build: comparing two variants fairly, and a regression check
#
# **Compare variants on the same items, in pairs.** The 16-bit and the 4-bit model answer the same 70 questions, so the
# right statistic is the *paired* difference: for each item, `correct_4bit - correct_16bit` is +1, 0 or -1, and we
# bootstrap the *mean of those differences*. Most items are 0 (both right or both wrong); only the items where the two models disagree
# carry information, which is why a paired interval is narrower than two separate intervals. The same trick works on
# perplexity: pair the two models' scores *story by story*.
#
# A **regression check** turns this into a rule you can run after every quantization or version change: compute the
# paired interval of `candidate - baseline` and compare it with a margin `m` you decide beforehand (how much loss you
# accept).

# %%
def regression_verdict(delta_stats, margin, higher_is_better=True):
    """delta_stats: bootstrap statistics of (candidate - baseline). margin > 0: the loss you accept."""
    lo, hi = ci95(delta_stats if higher_is_better else -delta_stats)    # now positive = candidate better
    if hi < -margin:
        return f"REGRESSION: the whole 95 % interval is beyond the margin; a loss larger than {margin} is indicated at 95 % confidence", lo, hi
    if lo >= -margin:
        return f"PASS: the whole 95 % interval is within the margin; a loss larger than {margin} is ruled out at 95 % confidence", lo, hi
    return f"INCONCLUSIVE: the interval reaches beyond -{margin}; more data needed", lo, hi


def cp_upper(k, n, alpha=0.025):
    """Exact (Clopper-Pearson) upper end of the 95 % interval for a share, given k events in n items (alpha = 2.5 % per side)."""
    lo, hi = k / n, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        cdf = sum(math.comb(n, i) * mid ** i * (1 - mid) ** (n - i) for i in range(k + 1))
        lo, hi = (mid, hi) if cdf > alpha else (lo, mid)
    return hi


def cp_lower(k, n, alpha=0.025):
    """Exact (Clopper-Pearson) lower end of the 95 % interval for a share, given k events in n items."""
    if k == 0:
        return 0.0
    lo, hi = 0.0, k / n
    for _ in range(60):
        mid = (lo + hi) / 2
        tail = 1 - sum(math.comb(n, i) * mid ** i * (1 - mid) ** (n - i) for i in range(k))   # chance of k or more
        lo, hi = (lo, mid) if tail > alpha else (mid, hi)
    return lo


def sign_test_p(lost, gained):
    """One-sided exact sign test: the chance that `lost` or more of the lost + gained items go against the candidate
    if every item that differs were a fair coin."""
    m = lost + gained
    return sum(math.comb(m, i) for i in range(lost, m + 1)) / 2 ** m if m else 1.0


def accuracy_verdict(base, cand, margin):
    """Per-item 0/1 results of baseline and candidate on the same items.
    The paired bootstrap of the difference is useless when few items disagree: with none, every resample gives the same
    number and the interval has width 0. So the PASS rule does not use it. It uses exact intervals for the two counts:
    the upper end of the interval for the share of items LOST minus the lower end for the share GAINED is an upper bound
    on the net share lost (two 2.5 % tails: 95 % together). REGRESSION needs the paired bootstrap interval to lie wholly
    beyond the margin AND an exact sign test on the items that differ to reject a coin flip, so that a handful of
    differing items cannot trigger it by the bootstrap's artefacts alone."""
    n = len(base)
    lost, gained = int(((base == 1) & (cand == 0)).sum()), int(((base == 0) & (cand == 1)).sum())
    d = cand - base
    lo, hi = ci95(bootstrap_stats(n, lambda idx: d[idx].mean(1)))
    bound = cp_upper(lost, n) - cp_lower(gained, n)
    m = lost + gained
    if hi < -margin and sign_test_p(lost, gained) <= 0.025:
        v = f"REGRESSION: the whole 95 % paired interval is beyond the margin {margin} and the {lost} losses against {gained} gains are not a coin flip"
    elif bound <= margin:
        v = (f"PASS: the upper end of the exact 95 % interval for the net share of items lost is {100 * bound:.1f} % "
             f"({lost} lost, {gained} gained), within the margin {margin}")
    else:
        v = (f"INCONCLUSIVE: {m} of {n} items disagree; a net loss of up to {100 * bound:.1f} % of the items "
             f"(upper end of the exact 95 % interval) is not ruled out, margin {margin}")
    return v, lo, hi, lost, gained, bound


cmp_rows = []
BASE, CAND = "Qwen2.5-1.5B-Instruct fp16", "Qwen2.5-1.5B-Instruct NF4"
if BASE in QWEN_NAMES and CAND in QWEN_NAMES:
    ab, _ = accuracy(MC[(BASE, "plain")], "byte")
    ac, _ = accuracy(MC[(CAND, "plain")], "byte")
    verdict, lo, hi, only16, only4, bound = accuracy_verdict(ab, ac, 0.02)
    d = ac - ab
    both_right = int(((ab == 1) & (ac == 1)).sum()); both_wrong = int(((ab == 0) & (ac == 0)).sum())
    cmp_rows.append({"metric": "multiple-choice accuracy (per-byte), 70 items", "baseline": BASE, "candidate": CAND,
                     "baseline_value": round(ab.mean(), 4), "candidate_value": round(ac.mean(), 4),
                     "delta": round(d.mean(), 4), "delta_ci_lo": round(lo, 4), "delta_ci_hi": round(hi, 4),
                     "both_right": both_right, "both_wrong": both_wrong, "only_baseline_right": only16, "only_candidate_right": only4,
                     "margin": 0.02, "verdict": verdict})
    # same comparison on held-out text: paired by story, lower bits per byte is better
    nb_, nc_ = PER_STORY[BASE][0], PER_STORY[CAND][0]
    dd = (nc_ - nb_)                                                     # extra nats per story for the candidate
    st2 = bootstrap_stats(len(dd), lambda idx: dd[idx].sum(1) / val_bytes[idx].sum(1) / LN2)
    bpb_b, bpb_c = nb_.sum() / val_bytes.sum() / LN2, nc_.sum() / val_bytes.sum() / LN2
    v2, lo2, hi2 = regression_verdict(st2, 0.01, higher_is_better=False)  # accept up to +0.01 bits per byte
    cmp_rows.append({"metric": "bits per byte on held-out stories", "baseline": BASE, "candidate": CAND,
                     "baseline_value": round(bpb_b, 4), "candidate_value": round(bpb_c, 4),
                     "delta": round(bpb_c - bpb_b, 4), "delta_ci_lo": round(float(np.percentile(st2, 2.5)), 4),
                     "delta_ci_hi": round(float(np.percentile(st2, 97.5)), 4),
                     "both_right": "", "both_wrong": "", "only_baseline_right": "", "only_candidate_right": "",
                     "margin": 0.01, "verdict": v2})
    for r in cmp_rows:
        print(f"{r['metric']}\n   {r['baseline_value']} -> {r['candidate_value']}  delta {r['delta']:+.4f}  "
              f"95 % paired interval [{r['delta_ci_lo']:+.4f}, {r['delta_ci_hi']:+.4f}]  -> {r['verdict']}")
    print(f"items: both right {both_right}, both wrong {both_wrong}, only 16-bit right {only16}, only 4-bit right {only4}")
    disc = (only16 + only4) / len(d)
    print(f"disagreement rate {100 * disc:.1f} % of items; upper end of the exact 95 % interval for the net share of items lost: {100 * bound:.1f} %")
    for half in (0.02, 0.01):
        if only16 + only4 == 0:      # nothing flipped: how many items must stay flip-free to rule out a loss of `half`?
            print(f"items needed, with no item flipping, to rule out a loss of {half:.2f}: {math.log(0.025) / math.log(1 - half):.0f}")
        else:
            print(f"items needed for a paired interval of +-{half:.2f} at this disagreement rate: {1.96 ** 2 * disc / half ** 2:,.0f}")
    save_csv("compare-fp16-nf4.csv", cmp_rows)
else:
    print("needs a GPU with bitsandbytes: the 16-bit and 4-bit rows are skipped")

# %% [markdown]
# Questions: look at the four counts (both right, both wrong, only one right): how many items carry the whole
# comparison, and what is the width of the paired bootstrap interval when none does? Why does `accuracy_verdict` not
# trust it, and what does the exact interval for the items lost and gained say instead? What does the same check say on perplexity, where there
# are 2,188 stories instead of 70 questions? Is the multiple-choice set or the perplexity the better regression test
# for a 4-bit build, and why? And why are the margins (2 points, 0.01 bits per byte) chosen *before* looking?

# %% [markdown]
# ## 6 · Build: a contamination check by n-gram overlap
#
# **A benchmark is contaminated when its questions, or their answers, are in the training data: the model may then
# recall rather than reason.** The check: take every run of `n` consecutive words of the test item and look for it
# in the training text. One hit means that stretch was in the training data. It needs the training data: for a
# model whose data is secret (the serving model's), you can only check against public corpora and say what you
# checked. Here we have the one corpus we trained on, 20,000 TinyStories training stories of the Vol 3 GPT's split.
#
# Small `n` flags common phrases ("went to the park"); large `n` misses paraphrases. We try three.

# %%
def words(s):
    return re.findall(r"[a-z0-9']+", s.lower())


def ngram_hashes(ws, n):
    return {hashlib.blake2b(" ".join(ws[i:i + n]).encode(), digest_size=8).digest() for i in range(len(ws) - n + 1)}


N_INDEX = 300 if FAST else 20000
NS = (5, 8, 13)
index = {n: set() for n in NS}
t0 = time.time()
for st in train_stories[:N_INDEX]:
    ws = words(st)
    for n in NS:
        index[n] |= ngram_hashes(ws, n)
print(f"indexed {N_INDEX:,} training stories in {time.time() - t0:.0f} s: " + ", ".join(f"{len(index[n]):,} distinct {n}-grams" for n in NS))


def overlap(text, n):
    hs = ngram_hashes(words(text), n)
    return (sum(h in index[n] for h in hs) / len(hs)) if hs else 0.0, len(hs)


def item_text(it):
    return it["context"] + " " + it["options"][it["answer"]]


contam_rows = []
planted = [(" ".join(re.split(r"(?<=[.!?])\s+", s)[:4])) for s in train_stories[:200] if len(re.split(r"(?<=[.!?])\s+", s)) >= 5][:30]
rephrased = [" ".join(w if (k % 10) else "banana" for k, w in enumerate(p.split())) for p in planted]   # every 10th word replaced
groups = [("F: your facts", [item_text(i) for i in ITEMS if i["block"] == "F"]),
          ("S: your story items", [item_text(i) for i in ITEMS if i["block"] == "S"]),
          ("planted: 30 passages copied from the corpus", planted),
          ("planted, every 10th word replaced", rephrased)]
print(f"{'group':44s}" + "".join(f"  flagged @{n:<2d} mean overlap" for n in NS))
for gname, texts in groups:
    row = {"group": gname, "items": len(texts)}
    line = f"{gname:44s}"
    for n in NS:
        res = [overlap(t, n) for t in texts]
        flagged = sum(1 for f, k in res if f > 0)
        row[f"flagged_{n}gram"] = flagged
        row[f"mean_overlap_{n}gram"] = round(float(np.mean([f for f, k in res])), 4)
        line += f"  {flagged:4d}/{len(texts):<3d}  {100 * row[f'mean_overlap_{n}gram']:6.1f} %      "
    contam_rows.append(row)
    print(line)
save_csv("contamination.csv", contam_rows)

# %% [markdown]
# Questions: which `n` separates the planted copies from your own items, and which `n` is fooled by the
# rewording? Which of your story items has the largest overlap, and is that contamination or just a common phrase?
# What would you do with an item that the check flags?

# %% [markdown]
# ## 7 · Build: what to alert on, from the measurements of Lab 6.2
#
# **An alert must fire on what the user feels, and a second one on what warns you before they feel it.** Lab 6.2's
# files hold a load test of the serving model on this card (vLLM 0.34.0, 256 prompt tokens, 256 generated tokens,
# 1 to 64 concurrent users). We read them and ask which thresholds would have fired where. The thresholds below
# are **policies you choose, not measurements**; the numbers they are applied to are measured.
#
# **Read the load test for what it is: a closed loop** (each user waits for its answer before sending the next
# request, Ch 7.1). With at most 64 users and the engine's default limit of 256 running requests, nothing has to wait to
# be admitted, and the cache is never more than 17.2 % full by the arithmetic below. Lab 6.2 did not record
# `vllm:num_requests_waiting`, but by this arithmetic it would have read 0 throughout, and (Lab 7.1's closed loop of 64
# workers did read 0) the 1,769.6 ms p95 at 64 users is requests sharing steps in a full batch, not requests queueing. So
# of the rules printed after the table, the latency rule fires and the two leading ones stay silent on this test.

# %%
LAB62 = find_dir("lab-6-2-batching")
alert_rows = []
if (LAB62 / "requests-raw.csv").exists():
    with (LAB62 / "requests-raw.csv").open() as f:
        raw = list(csv.DictReader(f))
    with (LAB62 / "server-startup.csv").open() as f:
        kv_tokens = next(int(r["value"].replace(",", "")) for r in csv.DictReader(f) if r["server"] == "main" and r["key"] == "kv_cache_tokens")
    SLO_TTFT_MS = 1000.0                                  # example policy: first token within 1 s for 95 % of requests
    print(f"cache of the server: {kv_tokens:,} tokens (server-startup.csv)")
    print(f"{'users':>5s} {'requests':>8s} {'TTFT p50':>9s} {'TTFT p95':>9s} {'> 1 s':>7s} {'TPOT p95':>9s} {'KV used':>8s}  fires: TTFT p95 > 1 s | TTFT p95 > 5x idle")
    base_p95 = None
    for C in sorted({int(r["concurrency"]) for r in raw}):
        rr = [r for r in raw if int(r["concurrency"]) == C]
        ttft = np.array([float(r["ttft_ms"]) for r in rr])
        tpot = np.array([float(r["tpot_ms"]) for r in rr])
        p50, p95 = np.percentile(ttft, 50), np.percentile(ttft, 95)
        base_p95 = base_p95 or p95
        kv = C * (256 + 256) / kv_tokens                  # tokens held at the end of a request, all users at once (arithmetic)
        row = {"users": C, "requests": len(rr), "ttft_p50_ms": round(p50, 1), "ttft_p95_ms": round(p95, 1),
               "share_ttft_over_1s": round(float((ttft > SLO_TTFT_MS).mean()), 3), "tpot_p95_ms": round(np.percentile(tpot, 95), 2),
               "kv_used_at_most": round(kv, 4), "fires_slo_1s": bool(p95 > SLO_TTFT_MS), "fires_5x_idle": bool(p95 > 5 * base_p95)}
        alert_rows.append(row)
        print(f"{C:5d} {len(rr):8d} {p50:7.1f}ms {p95:7.1f}ms {100 * row['share_ttft_over_1s']:6.1f}% {row['tpot_p95_ms']:7.2f}ms "
              f"{100 * kv:7.1f}%  {str(row['fires_slo_1s']):5s} | {row['fires_5x_idle']}")
    save_csv("serving-alerts.csv", alert_rows)
    print(f"\ncontext tokens that fill the cache: {kv_tokens:,}; at 16,384 tokens per request that is {kv_tokens / 16384:.2f} requests, "
          f"at 2,304 tokens (2,048 prompt + 256 answer) {kv_tokens / 2304:.1f} requests")
else:
    print("Lab 6.2's files are not found: run from the repository root (they are in data/lab-6-2-batching/)")

# %% [markdown]
# The metric names below are the ones vLLM 0.34.0 registers (checked in its source, `vllm/v1/metrics/loggers.py`)
# and the HTTP counter of the library its server uses. They are starting points for your own dashboard; the
# thresholds come from your SLO and from the table above.

# %%
RULES = [
    ("latency (user-facing)", "histogram_quantile(0.95, sum by (le) (rate(vllm:time_to_first_token_seconds_bucket[5m]))) > 1", "for 5 m"),
    ("latency (streaming)", "histogram_quantile(0.95, sum by (le) (rate(vllm:request_time_per_output_token_seconds_bucket[5m]))) > <your TPOT SLO>", "for 5 m"),
    ("errors", "sum(rate(http_requests_total{status=\"5xx\"}[5m])) / sum(rate(http_requests_total[5m])) > 0.01", "for 5 m"),
    ("saturation (leading)", "vllm:num_requests_waiting > 0", "for 2 m"),
    ("memory (leading)", "vllm:kv_cache_usage_perc > 0.9", "for 5 m"),
    ("memory (trouble)", "rate(vllm:num_preemptions_total[5m]) > 0", "for 5 m"),
]
for kind, expr, dur in RULES:
    print(f"{kind:24s} {expr}   {dur}")

# %% [markdown]
# ## 8 · Checkpoint
#
# Compare with the book's numbers (Lab 7.3 page): the held-out stories, bits per byte of each model with its interval,
# the accuracy of each model with its interval, the paired difference and the verdict, the contamination counts and
# the table of alerts. Timings differ on your machine; the counts, the accuracies and the bits per byte must match to
# the digits printed.

# %%
print("held-out stories:", len(val_short), "| bytes:", int(val_bytes.sum()))
for r in ppl_rows:
    print(f"  bits/byte {r['bits_per_byte']:.4f} [{r['bpb_ci_lo']:.4f}, {r['bpb_ci_hi']:.4f}] | ppl/token {r['ppl_per_token']:7.3f} | {r['model']} on {r['text']}")
for r in acc_rows:
    if r["format"] == "plain" and r["normalisation"] == "byte" and r["block"] == "all":
        print(f"  accuracy {100 * r['accuracy']:5.1f} % [{100 * r['ci_lo']:5.1f}, {100 * r['ci_hi']:5.1f}] ({r['correct']}/{r['items']}) | {r['model']}")
for r in cmp_rows:
    print(f"  {r['metric']}: delta {r['delta']:+.4f} [{r['delta_ci_lo']:+.4f}, {r['delta_ci_hi']:+.4f}] -> {r['verdict']}")

# %% [markdown]
# ## 9 · Explore
#
# | Knob | Try | Question |
# | --- | --- | --- |
# | Normalisation | change `how` in the headline from `byte` to `sum` and `token` | which one moves accuracy most, and on which block (facts or stories)? |
# | Option order | `make_items(seed=1)` and `2` | does the accuracy change? what would it mean if it did a lot? |
# | Bootstrap resamples | `BOOT_B` 100, 1,000, 100,000 | how many digits of the interval are stable? |
# | Prompt format | `"short"` or `"chat"` for the facts | how big is the gap between formats compared with the gap between 16-bit and 4-bit? |
# | n-gram size | add 3 and 20 to `NS` | where do your own story items stop being "contaminated"? |
# | Story length | change 255 in `short_enough` | does the ranking of the models change on longer stories? |
# | Margin | 0.005 and 0.05 in `regression_verdict` | how does the verdict on 4-bit change with the margin you accept? |
# | Items | delete half of the story items | what happens to the interval, and to the verdict? |

# %% [markdown]
# ## 10 · Failure playground
#
# Three harnesses that run without an error and report something false. For each: read the symptom, decide what is
# wrong, find the evidence in the printed numbers, fix it. The cells run the broken version first.
#
# ### 10a · Evaluating on training data
#
# **Symptom.** A GPT trained for 1,500 steps on 2,000 stories scores far better on those stories than on unseen
# stories (0.8566 against 1.1336 bits per byte), and gets more story questions right when the questions are built
# from them (63.0 % against 46.7 %). A colleague reports the first number as the model's quality.
# **Questions.** Is it a good model? Compare it with the Vol 3 GPT, on its own training stories and on unseen ones
# (section 3): which gap is small, and why? What does the gap of the 2,000-story GPT measure? What did the
# contamination check of section 6 say about such items, and what would you have to know to run it?

# %%
def train_mini(token_stream, steps, batch=16, max_lr=2e-3, warmup=30, seed=0):
    torch.manual_seed(seed)
    m = GPT(GPTConfig(vocab_size=V)).to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=max_lr, betas=(0.9, 0.95), weight_decay=0.1)
    g = torch.Generator().manual_seed(seed)
    data = torch.from_numpy(token_stream)
    m.train()
    with torch.enable_grad():
        for step in range(steps):
            lr = max_lr * (step + 1) / warmup if step < warmup else 0.1 * max_lr + 0.9 * max_lr * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
            for pg in opt.param_groups:
                pg["lr"] = lr
            ix = torch.randint(0, len(data) - T - 1, (batch,), generator=g)
            x = torch.stack([data[i:i + T] for i in ix]).to(DEVICE)
            y = torch.stack([data[i + 1:i + 1 + T] for i in ix]).to(DEVICE)
            with torch.autocast("cuda", dtype=torch.bfloat16) if ON_GPU else torch.autocast("cpu", enabled=False):
                _, loss = m(x, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
    return m.eval()


MINI_N = 100 if FAST else 2000
MINI_STEPS = 20 if FAST else 1500
mini_stories = [s for s in train_stories if short_enough(s)][:MINI_N]
stream = []
for s in mini_stories:
    stream.extend(gpt_encode(s) + [to_new[EOT]])
t0 = time.time()
mini = train_mini(np.array(stream, dtype=np.int64), MINI_STEPS)
print(f"trained a {sum(p.numel() for p in mini.parameters()):,}-weight GPT for {MINI_STEPS} steps on {len(mini_stories):,} stories "
      f"({len(stream):,} tokens, {MINI_STEPS * 16 * T / len(stream):.1f} passes) in {time.time() - t0:.0f} s")


def split_sentences(s):
    return re.split(r"(?<=[.!?])\s+", s)


def corpus_items(pool, n, seed):
    """Story-continuation items from real stories: three opening sentences, the true fourth, and the fourth of three other stories."""
    rng = random.Random(seed)
    good = [s for s in pool if len(split_sentences(s)) >= 5]
    chosen = rng.sample(good, min(n, len(good)))
    items = []
    for k, s in enumerate(chosen):
        sent = split_sentences(s)
        others = rng.sample([o for o in good if o is not s], 3)
        opts = [sent[3]] + [split_sentences(o)[3] for o in others]
        rng.shuffle(opts)
        items.append({"id": f"C{k}", "block": "S", "context": " ".join(sent[:3]), "options": opts, "answer": opts.index(sent[3])})
    return items


N_ITEMS = 40 if FAST else 300
items_seen = [i for i in corpus_items(mini_stories, N_ITEMS * 2, 1) if encodable(i)][:N_ITEMS]
items_unseen = [i for i in corpus_items([s for s in val_stories if short_enough(s)], N_ITEMS * 2, 1) if encodable(i)][:N_ITEMS]
K = min(len(val_short), len(mini_stories))
seen_ids = [gpt_encode(s) for s in mini_stories[:K]]
seen_bytes = np.array([len(s.encode("utf-8")) for s in mini_stories[:K]], dtype=np.float64)
pg_a = []
for who, mdl_ in (("GPT trained on 2,000 stories", mini), ("Vol 3 GPT (all training stories)", vol3)):
    nll_seen, _ = score_stories(lambda x, a, m_=mdl_: m_(x)[0], seen_ids, to_new[EOT], V, 64)
    nll_unseen, _ = score_stories(lambda x, a, m_=mdl_: m_(x)[0], g_val[:K], to_new[EOT], V, 64)
    row = {"model": who, "bpb_seen": round(nll_seen.sum() / seen_bytes.sum() / LN2, 4),
           "bpb_unseen": round(nll_unseen.sum() / val_bytes[:K].sum() / LN2, 4), "stories": K}
    for tag, its in (("seen", items_seen), ("unseen", items_unseen)):
        rows_ = run_mc(lambda ids, m_=mdl_: m_(ids)[0], gpt_encode, [to_new[EOT]], its, "plain")
        a, _ = accuracy(rows_, "byte")
        lo, hi = ci95(bootstrap_stats(len(a), lambda idx, a=a: a[idx].mean(1)))
        row[f"acc_{tag}"] = round(a.mean(), 4)
        row[f"acc_{tag}_ci"] = f"[{lo:.3f}, {hi:.3f}]"
        row[f"items_{tag}"] = len(a)
    pg_a.append(row)
    print(f"{who:34s} bits/byte on its training stories {row['bpb_seen']:.4f}, on unseen {row['bpb_unseen']:.4f} | story-question accuracy "
          f"on items from training stories {100 * row['acc_seen']:.1f} % {row['acc_seen_ci']} ({row['items_seen']}), "
          f"from unseen stories {100 * row['acc_unseen']:.1f} % {row['acc_unseen_ci']} ({row['items_unseen']})")
save_csv("failure-train-eval.csv", pg_a)
ov_seen = float(np.mean([overlap(item_text(i), 8)[0] for i in items_seen]))
ov_unseen = float(np.mean([overlap(item_text(i), 8)[0] for i in items_unseen]))
print(f"mean share of 8-grams found in the {N_INDEX:,}-story corpus index: items from training stories {100 * ov_seen:.1f} %, from unseen stories {100 * ov_unseen:.1f} %")
del mini
free()

# %% [markdown]
# ### 10b · A different prompt format between variants
#
# **Symptom.** "The 4-bit model is 15 points better than the 16-bit one." The 16-bit run used the chat template and the
# 4-bit run used `Question: ... Answer:`. **Questions.** Which numbers in the table show that the *prompt*, not the
# *weights*, made the gap? How big is the gap between formats for the *same* weights? Fix the comparison.

# %%
pg_b = []
for name in [n for n in QWEN_NAMES if "1.5B" in n or not ON_GPU]:
    for fmt in ("plain", "short", "chat"):
        a, _ = accuracy(MC[(name, fmt)], "byte", "F")
        lo, hi = ci95(bootstrap_stats(len(a), lambda idx, a=a: a[idx].mean(1)))
        pg_b.append({"model": name, "format": fmt, "items": len(a), "correct": int(a.sum()), "accuracy": round(a.mean(), 4),
                     "ci_lo": round(lo, 4), "ci_hi": round(hi, 4)})
save_csv("failure-format.csv", pg_b)
print(f"{'model':28s} {'format':6s} {'correct':>7s}  accuracy  95 % interval   (the 40 fact questions, per-byte)")
for r in pg_b:
    print(f"{r['model']:28s} {r['format']:6s} {r['correct']:5d}/{r['items']}  {100 * r['accuracy']:6.1f} %  [{100 * r['ci_lo']:5.1f} %, {100 * r['ci_hi']:5.1f} %]")
if len({r["model"] for r in pg_b}) == 2:
    by = {(r["model"], r["format"]): r["accuracy"] for r in pg_b}
    fake = by[(CAND, "plain")] - by[(BASE, "chat")]
    honest = by[(CAND, "plain")] - by[(BASE, "plain")]
    spread = max(r["accuracy"] for r in pg_b) - min(r["accuracy"] for r in pg_b)
    print(f"\n'16-bit with chat template' vs '4-bit with plain': {100 * fake:+.1f} points | same format (plain): {100 * honest:+.1f} points "
          f"| largest gap between any two cells of the table: {100 * spread:.1f} points")

# %% [markdown]
# ### 10c · Too few items
#
# **Symptom.** "On our 20-question check the two intervals overlap, so the small model is as good as the big one, and the
# 4-bit model is as good as the 16-bit one: quantization is free." **Questions.** For a model that is really worse (the 0.5 B
# sibling), how often do 10, 20 and 40 random questions out of the 70 hide it (overlap, or a tie or reversal)? The 16-bit and
# 4-bit models are tied on every subset: does that prove they are equal? Compare with the perplexity check of section 5.
# Which size of check would you trust, and why?

# %%
pg_c = []
if BASE in QWEN_NAMES and CAND in QWEN_NAMES:
    SMALLN = QWEN_NAMES[0]
    accs = {n: accuracy(MC[(n, "plain")], "byte")[0] for n in (BASE, CAND, SMALLN)}
    rng = np.random.default_rng(7)
    DRAWS, BB = 300, 400
    print("a model that is really worse (the 0.5 B sibling) and a pair no item can separate (16-bit against NF4), on random subsets of the 70 items")
    print(f"{'items':>5s} | 0.5 B not behind the 1.5 B | their 95 % intervals overlap | 16-bit vs NF4: tied")
    for size in (10, 20, 40, 70):
        not_behind = overlap_ = tied = 0
        for _ in range(DRAWS):
            idx = rng.choice(70, size=size, replace=False)
            a_big, a_small = accs[BASE][idx], accs[SMALLN][idx]
            not_behind += a_small.sum() >= a_big.sum()
            tied += accs[CAND][idx].sum() == accs[BASE][idx].sum()
            bs = lambda a_: np.percentile(a_[rng.integers(0, size, size=(BB, size))].mean(1), [2.5, 97.5])
            (l_b, h_b), (l_s, h_s) = bs(a_big), bs(a_small)
            overlap_ += (l_b <= h_s) and (l_s <= h_b)
        pg_c.append({"items": size, "draws": DRAWS, "share_small_model_not_behind": round(not_behind / DRAWS, 3),
                     "share_intervals_overlap": round(overlap_ / DRAWS, 3), "share_16bit_nf4_tied": round(tied / DRAWS, 3)})
        r = pg_c[-1]
        print(f"{size:5d} | {100 * r['share_small_model_not_behind']:24.1f} % | {100 * r['share_intervals_overlap']:27.1f} % | {100 * r['share_16bit_nf4_tied']:.1f} %")
    save_csv("failure-few-items.csv", pg_c)

# %% [markdown]
# ## 11 · Versions tested

# %%
print("Python", platform.python_version(), "|", platform.platform())
print("PyTorch", torch.__version__, "| CUDA runtime", torch.version.cuda, "| transformers", transformers.__version__,
      "| bitsandbytes", getattr(bnb, "__version__", "none"), "| tiktoken", tiktoken.__version__, "| numpy", np.__version__)
print("models:", SERVING[0], SERVING[1], "|", SMALL[0], SMALL[1], "| checkpoint:", CKPT, f"(step {ckpt['step']:,})")
print("data: TinyStories first 120 MB of TinyStories-train.txt, Lab 3.3 split (numpy seed 0, 98 % / 2 %);",
      f"{len(val_short):,} held-out stories of at most 255 GPT-2 tokens; bootstrap {BOOT_B:,} resamples, numpy seed 0")
if ON_GPU:
    print("GPU:", torch.cuda.get_device_name(0), "| compute capability", torch.cuda.get_device_capability(0))
    try:
        drv = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        print("NVIDIA driver", drv)
    except Exception:
        pass
