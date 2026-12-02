"""Shared helpers of the CPU reruns for Ch 3.3 and Ch 3.4 (no GPU, float32).
Run the scripts from the repo root, e.g.
  uv run --with torch --with tiktoken --with numpy python data/lab-3-3-tinygpt/reruns/step0_samples.py
Inputs
  * the 120 MB slice of TinyStories that Lab 3.3 downloads: the first 120,000,000 bytes of
    TinyStories-train.txt (set TS120=<path>; default .work/tinystories-train-head-120mb.txt);
  * data/lab-3-3-tinygpt/tinygpt-reference.pt (the reference checkpoint, committed).
The split and tokenisation repeat the notebook's (random 98 % / 2 % of the stories, numpy seed 0);
the token arrays are cached under RERUN_CACHE (default .work/reruns-cache) after the first run."""
import math, json, os, pathlib, pickle
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, tiktoken
from dataclasses import dataclass

ROOT = pathlib.Path(__file__).resolve().parents[3]
D = ROOT / "data"
CACHE = pathlib.Path(os.environ.get("RERUN_CACHE", ROOT / ".work" / "reruns-cache"))
TS120 = pathlib.Path(os.environ.get("TS120", ROOT / ".work" / "tinystories-train-head-120mb.txt"))
CACHE.mkdir(parents=True, exist_ok=True)


@dataclass
class GPTConfig:
    vocab_size: int; block_size: int = 256; n_layer: int = 4; n_head: int = 4; d_model: int = 128; dropout: float = 0.0


class CausalSelfAttention(nn.Module):
    def __init__(s, c):
        super().__init__(); s.n_head = c.n_head; s.qkv = nn.Linear(c.d_model, 3 * c.d_model); s.proj = nn.Linear(c.d_model, c.d_model); s.drop = nn.Dropout(c.dropout)
        s.register_buffer("mask", torch.tril(torch.ones(c.block_size, c.block_size, dtype=torch.bool)), persistent=False)

    def forward(s, x, manual=False):
        B, T, C = x.shape; q, k, v = s.qkv(x).split(C, dim=2)
        q, k, v = (t.view(B, T, s.n_head, C // s.n_head).transpose(1, 2) for t in (q, k, v))
        if manual:
            att = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1)); att = att.masked_fill(~s.mask[:T, :T], float("-inf")).softmax(dim=-1); y = att @ v
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return s.drop(s.proj(y.transpose(1, 2).reshape(B, T, C)))


class Block(nn.Module):
    def __init__(s, c):
        super().__init__(); s.ln1, s.attn = nn.LayerNorm(c.d_model), CausalSelfAttention(c); s.ln2 = nn.LayerNorm(c.d_model)
        s.mlp = nn.Sequential(nn.Linear(c.d_model, 4 * c.d_model), nn.GELU(), nn.Linear(4 * c.d_model, c.d_model), nn.Dropout(c.dropout))

    def forward(s, x, manual=False):
        x = x + s.attn(s.ln1(x), manual=manual); return x + s.mlp(s.ln2(x))


class GPT(nn.Module):
    def __init__(s, c):
        super().__init__(); s.c = c; s.wte = nn.Embedding(c.vocab_size, c.d_model); s.wpe = nn.Embedding(c.block_size, c.d_model); s.drop = nn.Dropout(c.dropout)
        s.blocks = nn.ModuleList([Block(c) for _ in range(c.n_layer)]); s.ln_f = nn.LayerNorm(c.d_model)
        s.lm_head = nn.Linear(c.d_model, c.vocab_size, bias=False); s.lm_head.weight = s.wte.weight; s.apply(s._init)
        for n, p in s.named_parameters():
            if n.endswith("attn.proj.weight") or n.endswith("mlp.2.weight"): nn.init.normal_(p, std=0.02 / math.sqrt(2 * c.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None: nn.init.zeros_(m.bias)

    def forward(s, idx, targets=None, manual=False):
        B, T = idx.shape; x = s.drop(s.wte(idx) + s.wpe(torch.arange(T, device=idx.device)))
        for b in s.blocks: x = b(x, manual=manual)
        logits = s.lm_head(s.ln_f(x)); loss = None if targets is None else F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss


@torch.no_grad()
def generate(model, idx, n, temperature=0.8, top_k=40, seed=0):
    model.eval(); g = torch.Generator().manual_seed(seed)
    for _ in range(n):
        logits, _ = model(idx[:, -model.c.block_size:]); logits = logits[:, -1, :].float() / temperature
        if top_k:
            kth = logits.topk(top_k).values[:, -1:]; logits = logits.masked_fill(logits < kth, float("-inf"))
        nxt = torch.multinomial(logits.softmax(-1).cpu(), 1, generator=g); idx = torch.cat([idx, nxt], dim=1)
    return idx


ck = torch.load(D / "lab-3-3-tinygpt" / "tinygpt-reference.pt", map_location="cpu", weights_only=True)
used = ck["vocab_gpt2_ids"]; V = len(used); to_new = {t: i for i, t in enumerate(used)}
enc = tiktoken.get_encoding("gpt2"); EOT = enc.eot_token; EOTn = to_new[EOT]
cfg = GPTConfig(vocab_size=V); T = 256


def encode(t): return [to_new[x] for x in enc.encode_ordinary(t)]
def decode(ids): return enc.decode([used[i] for i in ids])


def load():
    m = GPT(cfg); m.load_state_dict(ck["model"]); m.eval(); return m


def stories_split():
    """The notebook's split: stories (stripped), train and validation lists (random 98 % / 2 %, numpy seed 0)."""
    text = TS120.read_bytes().decode("utf-8", errors="ignore")
    stories = [s.strip() for s in text.split("<|endoftext|>")][:-1]
    cut = int(len(stories) * 0.98); order = np.random.default_rng(0).permutation(len(stories))
    return stories, [stories[i] for i in order[:cut]], [stories[i] for i in order[cut:]]


def data():
    """(train_ids, val_ids, val_story_ids) in OUR vocabulary; cached. val_story_ids: [<eot>] + story tokens for each validation story."""
    f = CACHE / "tokens.pkl"
    if f.exists(): return pickle.load(open(f, "rb"))
    _, tr, va = stories_split()
    def arr(sl):
        parts = []
        for k in range(0, len(sl), 20000):
            for p in enc.encode_ordinary_batch(sl[k:k + 20000], num_threads=8): parts.append(np.array(p + [EOT], dtype=np.int64))
        return parts
    trp, vap = arr(tr), arr(va)
    trf, vaf = np.concatenate(trp), np.concatenate(vap)
    assert sorted(set(np.unique(np.concatenate([trf, vaf])).tolist())) == used, "vocabulary differs from the checkpoint's"
    remap = np.zeros(enc.n_vocab, dtype=np.int64); remap[used] = np.arange(V)
    vstories = [np.array([EOTn] + [to_new[t] for t in p[:-1]], dtype=np.int64) for p in vap]
    out = (remap[trf], remap[vaf], vstories)
    pickle.dump(out, open(f, "wb")); return out
