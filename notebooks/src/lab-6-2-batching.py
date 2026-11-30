# %% [markdown]
# # Lab 6.2 · Batching, Scheduling and PagedAttention
#
# **Goal:** measure what batching does to one GPU (decode steps by hand at batch 1 to 64), see why
# serving engines batch at the level of single steps (static against continuous batching), build a
# paged KV cache by hand (blocks, a page table, sharing), then serve the same model with vLLM and
# measure throughput and per-request latency against the number of concurrent users; finally break
# the server three ways (memory setting too high, context too long for the cache, one long prompt
# stalling short ones) and measure prefix caching.
#
# **Runs on:** an NVIDIA GPU with at least 12 GB for the numbers in the book (an RTX 3060 12 GB); a
# free 16 GB Kaggle or Colab T4 should also run it (the memory settings are fractions of the card)
# but this book did not run a T4. The hand-written parts need only `torch` and `transformers`; the
# vLLM parts start a local server on `127.0.0.1` from inside the notebook and stop it again.
# Install: `uv venv && uv pip install vllm nbconvert ipykernel` (vLLM brings a matching PyTorch; the
# first run downloads about 3 GB of weights from Hugging Face, no login needed). Without a GPU only
# the paging build (section 5) runs.
#
# **Versions tested:** printed by the last cell.

# %%
import asyncio
import atexit
import collections
import concurrent.futures
import csv
import gc
import importlib.metadata
import json
import math
import os
import pathlib
import platform
import random
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time
import warnings

import torch

warnings.filterwarnings("ignore")
torch.set_grad_enabled(False)

ON_GPU = torch.cuda.is_available()
DEVICE = "cuda" if ON_GPU else "cpu"
try:
    VLLM_VERSION = importlib.metadata.version("vllm")
except importlib.metadata.PackageNotFoundError:
    VLLM_VERSION = None
HAVE_VLLM = ON_GPU and VLLM_VERSION is not None
print("PyTorch", torch.__version__, "| device:", DEVICE, "| vLLM:", VLLM_VERSION)

# The serving model of Vols 6-7 (data/models.json): Qwen2.5-1.5B-Instruct, Apache-2.0, ungated, at a
# pinned revision so everybody loads the same weights.
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
DTYPE = torch.float16
SERVED, PORT = "qwen", 8011
BASE = f"http://127.0.0.1:{PORT}"  # servers in this lab bind to the loopback address only
MACHINE = torch.cuda.get_device_name(0) if ON_GPU else f"{platform.system()} {platform.machine()} (cpu)"
WORK = pathlib.Path(os.environ.get("LAB_WORK", ".work/lab-6-2"))
WORK.mkdir(parents=True, exist_ok=True)


def sync():
    if ON_GPU:
        torch.cuda.synchronize()


def out_dir():
    forced = os.environ.get("LAB_OUT_DIR")
    if forced:
        d = pathlib.Path(forced)
        d.mkdir(parents=True, exist_ok=True)
        return d
    for candidate in (pathlib.Path("data"), pathlib.Path("../data")):
        if candidate.is_dir():
            d = candidate / "lab-6-2-batching"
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


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


# %% [markdown]
# ## 1 · Predict first
#
# Write your answers down before you run anything below. Lab 6.1 measured a decode step of this model
# on this GPU: 9.18 ms is the time to read the weights once (3,087,428,608 bytes at 336.2 GB/s), and a
# CUDA-graph step took 11.68 ms.
#
# 1. **Batching.** A decode step for `B` users reads the weights once, whatever `B` is. Each user adds
#    `2 x parameters` FLOP of arithmetic and a read of its own cache. At what batch size does the
#    step stop being limited by the weight read and become limited by the cores? What tokens per
#    second does that model predict at `B` = 1, 8 and 64?
# 2. **Latency.** If 64 users are served at once, does each of them wait about 64 times as long per
#    token as a single user, about the same, or in between?
# 3. **Static batching.** Eight requests start together and the batch ends when the longest one ends.
#    Their output lengths are 16, 32, 64, 128, 256 and 512 tokens in some mix. What share of the
#    batch's slot-steps produce a token somebody wants?
# 4. **Cache budget.** A server may use 80 % of the 12 GB card. After the weights and some working
#    memory, how many tokens of KV cache does it hold? (28,672 bytes per token.)
# 5. **Stall.** An 8,192-token prompt arrives while other users are decoding. Lab 6.1 measured 1.26 s
#    to prefill that much. If the server does the whole prompt in one step, how long is every other
#    user's stream frozen?

# %%
PREDICT = {
    "batch_where_cores_limit": None,
    "tokens_per_s_B1_B8_B64": None,
    "per_token_wait_at_64_users_vs_1": None,
    "static_batch_useful_share": None,
    "kv_cache_tokens_at_80pct": None,
    "stall_ms_for_8192_prompt": None,
}
print(PREDICT)

# %% [markdown]
# ## 2 · Load the model, and the two machine numbers
#
# Same model, same pinned revision, same float16 as Lab 6.1. The ceiling uses the bandwidth Ch 4.1
# measured on this card (336.2 GB/s); the speed of the cores is measured here by one large
# float16 matrix multiply, the way Lab 6.1 did.

# %%
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
if ON_GPU:
    try:
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=REVISION, dtype=DTYPE).to(DEVICE).eval()
    except TypeError:  # older transformers
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=REVISION, torch_dtype=DTYPE).to(DEVICE).eval()
    cfg = model.config
    PARAMS = sum(p.numel() for p in model.parameters())
    MODEL_BYTES = sum(p.numel() * p.element_size() for p in model.parameters())
else:
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(MODEL_ID, revision=REVISION)
    PARAMS, MODEL_BYTES = 1_543_714_304, 3_087_428_608  # data/models.json, so the arithmetic below still prints

LAYERS, Q_HEADS, KV_HEADS = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads
HEAD_DIM = getattr(cfg, "head_dim", None) or cfg.hidden_size // Q_HEADS
KV_PER_TOKEN = 2 * LAYERS * KV_HEADS * HEAD_DIM * 2  # key + value, float16
print(f"parameters {PARAMS:,} | weights {MODEL_BYTES:,} bytes | KV cache {KV_PER_TOKEN:,} bytes per token")


def bench(fn, loops=5, repeats=7):
    fn()
    sync()
    res = []
    for _ in range(repeats):
        sync()
        t0 = time.perf_counter()
        for _ in range(loops):
            fn()
        sync()
        res.append((time.perf_counter() - t0) * 1e3 / loops)
    return statistics.median(res)


BW_REF = 336.2e9  # Ch 4.1: best add on the RTX 3060
if ON_GPU:
    A = torch.randn(8192, 8192, device="cuda", dtype=torch.float16)
    PEAK16 = 2 * 8192**3 / (bench(lambda: A @ A) / 1e3)
    del A
    torch.cuda.empty_cache()
else:
    PEAK16 = 26.57e12  # Lab 6.1, RTX 3060
print(f"fp16 matmul speed: {PEAK16 / 1e12:.2f} TFLOP/s | weight read: {MODEL_BYTES / BW_REF * 1e3:.2f} ms "
      f"at {BW_REF / 1e9:.1f} GB/s")


def roofline_step(B, ctx):
    """One decode step for B users each holding ctx tokens of cache: (step ms, memory ms, compute ms).
    Memory: the weights once plus every user's cache. Compute: 2 FLOP per parameter per user (the output
    matrix is multiplied for every token in decode). Attention's own arithmetic is ignored (small)."""
    mem = (MODEL_BYTES + B * ctx * KV_PER_TOKEN) / BW_REF * 1e3
    comp = B * 2 * PARAMS / PEAK16 * 1e3
    return max(mem, comp), mem, comp


ridge_B = (MODEL_BYTES / BW_REF * 1e3) / (2 * PARAMS / PEAK16 * 1e3)
print(f"the weight read equals the arithmetic at about B = {ridge_B:.0f} users (cache read ignored)")
print(f"{'B':>3} {'step ms':>8} {'memory ms':>10} {'compute ms':>11} {'tokens/s':>9}  limited by")
for B in (1, 2, 4, 8, 16, 32, 64, 128):
    s, m, c = roofline_step(B, 384)
    print(f"{B:3d} {s:8.2f} {m:10.2f} {c:11.2f} {B / s * 1e3:9.0f}  {'memory' if m >= c else 'compute'}")

# %% [markdown]
# ## 3 · Build: batched decode by hand
#
# The loop of Lab 6.1, with a batch dimension. All `B` prompts have the same length, so there is no
# padding and no attention mask: the cache is `[B, kv_heads, tokens, head_dim]` per layer and one
# step feeds `B` new tokens, one per user. We measure the time of one decode step as `B` grows.

# %%
STORY = (
    "Once upon a time, in a small village by the sea, there lived a fisherman named Tomas. "
    "Every morning before the sun came up he pushed his old blue boat into the water and rowed out past "
    "the rocks. The sea was quiet that day, and the gulls followed him all the way to the edge of the bay. "
    "When he reached his usual spot he stopped rowing, looked down into the dark water, and saw something "
    "shining at the bottom. It was small and round, and it was glowing like a lantern. "
)
FACTS = (
    "The library opens at nine and closes at five. The bus to the harbour leaves every twenty minutes. "
    "Bread is baked in the village every morning, and the market sells apples, pears and fish. "
)
LONG_TEXT = STORY + (FACTS + STORY) * 400
LONG_IDS = tok(LONG_TEXT).input_ids
print("long text:", len(LONG_IDS), "tokens")


def make_prompt(i, n):
    """A list of n token ids, different for every i: two ids that depend on i, then a window of the long
    text. Distinct first tokens mean the prefix cache cannot reuse one request's work for another."""
    lead = [1000 + (i * 7919) % 100000, 1000 + (i * 104729) % 100000]
    off = (i * 211 + 13) % (len(LONG_IDS) - n)
    return lead + LONG_IDS[off: off + n - 2]


def prompt_batch(B, n):
    return torch.tensor([make_prompt(i, n) for i in range(B)], device=DEVICE)  # [B, n]


@torch.no_grad()
def last_token(hidden):
    return model.lm_head(hidden[:, -1]).argmax(-1)  # [B]


@torch.no_grad()
def decode_batch(ids, n_new):
    """Prefill [B, P] once, then n_new - 1 decode steps of one token per user.
    Returns (tokens [B, n_new], ms of each decode step)."""
    B, P = ids.shape
    out = model.model(input_ids=ids, position_ids=torch.arange(P, device=DEVICE)[None].expand(B, P), use_cache=True)
    cache, nxt = out.past_key_values, last_token(out.last_hidden_state)
    toks, times = [nxt], []
    for i in range(1, n_new):
        sync()
        t0 = time.perf_counter()
        out = model.model(input_ids=nxt[:, None], position_ids=torch.full((B, 1), P + i - 1, device=DEVICE),
                          past_key_values=cache, use_cache=True)
        nxt = last_token(out.last_hidden_state)
        nxt.tolist()  # reading the answer back waits for the GPU
        times.append((time.perf_counter() - t0) * 1e3)
        toks.append(nxt)
    return torch.stack(toks, 1), times


# Checkpoint: user 0 gets the same tokens whether it runs alone or inside a batch of 8.
if ON_GPU:
    alone, _ = decode_batch(prompt_batch(1, 256), 24)
    in_batch, _ = decode_batch(prompt_batch(8, 256), 24)
    same = int((alone[0] == in_batch[0]).sum())
    print(f"user 0 alone vs in a batch of 8: {same} of 24 tokens identical")
    print("continuation:", repr(tok.decode(in_batch[0].tolist())))

# %% [markdown]
# ### 3a · Step time against batch size
#
# Each batch size: a 256-token prompt per user, 48 tokens, the median of three runs; we keep the median
# decode step. The model above gives the ceiling; the measured step is slower because of the Python
# loop (Lab 6.1: 1,198 kernels launched one by one).

# %%
BATCHES = [1, 2, 4, 8, 16, 32, 64]
CTX0, N_STEPS = 256, 48
hand_rows = []
if ON_GPU:
    decode_batch(prompt_batch(2, CTX0), 6)  # warm-up
    print(f"{'B':>3} {'step ms':>8} {'tokens/s':>9} {'per user tok/s':>15} {'roofline ms':>12} {'roofline tok/s':>15}")
    for B in BATCHES:
        ids = prompt_batch(B, CTX0)
        meds = []
        for _ in range(3):
            _, t = decode_batch(ids, N_STEPS)
            meds.append(statistics.median(t[2:]))
        ms = statistics.median(meds)
        r_ms = roofline_step(B, CTX0 + N_STEPS // 2)[0]
        hand_rows.append({
            "machine": MACHINE, "batch": B, "context_start": CTX0, "step_ms": round(ms, 3),
            "tokens_per_s": round(B / ms * 1e3, 1), "per_user_tokens_per_s": round(1e3 / ms, 1),
            "roofline_step_ms": round(r_ms, 3), "roofline_tokens_per_s": round(B / r_ms * 1e3, 1),
            "kv_cache_bytes": B * (CTX0 + N_STEPS // 2) * KV_PER_TOKEN,
        })
        r = hand_rows[-1]
        print(f"{B:3d} {r['step_ms']:8.2f} {r['tokens_per_s']:9.0f} {r['per_user_tokens_per_s']:15.1f} "
              f"{r['roofline_step_ms']:12.2f} {r['roofline_tokens_per_s']:15.0f}")
    save_csv("hand-loop-batch.csv", hand_rows)
    h1 = next(r for r in hand_rows if r["batch"] == 1)
    h64 = next(r for r in hand_rows if r["batch"] == 64)
    print(f"batch 64 against batch 1: step x{h64['step_ms'] / h1['step_ms']:.2f}, throughput x{h64['tokens_per_s'] / h1['tokens_per_s']:.1f}")

# %% [markdown]
# ## 4 · Static batching wastes slots
#
# A *static* batch starts together and ends when its longest member ends: a finished request keeps its
# slot but produces nothing. We run the loop above on 32 requests (128-token prompts, output lengths
# drawn from a seeded mix from 16 to 512 tokens) in 4 static batches of 8, in arrival order. Everything is
# measured: the wall time, and the useful tokens (the ones each request asked for) per second.

# %%
rng = random.Random(0)
MIX_LENGTHS = [16, 32, 64, 128, 256, 512]
MIX_WEIGHTS = [30, 25, 20, 15, 7, 3]
N_MIX, MIX_PROMPT, MIX_WIDTH = 32, 128, 8
MIX_OUT = rng.choices(MIX_LENGTHS, MIX_WEIGHTS, k=N_MIX)
print(f"{N_MIX} requests, output tokens: mean {statistics.mean(MIX_OUT):.1f}, median {statistics.median(MIX_OUT)}, "
      f"max {max(MIX_OUT)}, total {sum(MIX_OUT):,}")
print("per static batch of", MIX_WIDTH, ":", [max(MIX_OUT[i:i + MIX_WIDTH]) for i in range(0, N_MIX, MIX_WIDTH)], "steps")

slot_steps = sum(MIX_WIDTH * max(MIX_OUT[i:i + MIX_WIDTH]) for i in range(0, N_MIX, MIX_WIDTH))
slot_util = sum(MIX_OUT) / slot_steps
print(f"useful tokens {sum(MIX_OUT):,} of {slot_steps:,} slot-steps = {slot_util * 100:.1f} % of the slots do useful work")

static_rows = []
if ON_GPU:
    t0 = time.perf_counter()
    for i in range(0, N_MIX, MIX_WIDTH):
        ids = prompt_batch(MIX_WIDTH, MIX_PROMPT)
        decode_batch(ids, max(MIX_OUT[i:i + MIX_WIDTH]))
    sync()
    wall = time.perf_counter() - t0
    static_rows.append({
        "machine": MACHINE, "method": "hand loop, static batches of 8", "requests": N_MIX,
        "useful_tokens": sum(MIX_OUT), "wall_s": round(wall, 2),
        "useful_tokens_per_s": round(sum(MIX_OUT) / wall, 1), "slot_utilisation": round(slot_util, 3),
    })
    r = static_rows[-1]
    print(f"hand loop, static batches of 8: {r['wall_s']} s -> {r['useful_tokens_per_s']} useful tokens/s")

# %% [markdown]
# ## 5 · Build: a paged KV cache by hand
#
# Reserving one long contiguous strip of memory per request, sized for its longest possible answer,
# wastes most of it and fragments the rest. PagedAttention instead cuts the cache into fixed **blocks**
# of `block_size` tokens, keeps a **page table** per request (a list of block numbers), and lets a block
# be shared by several requests with a **reference count**. Here is the whole idea in one small class,
# for one layer, in float32 so we can check it against ordinary contiguous attention.

# %%
class PagedCache:
    def __init__(self, num_blocks, block_size, kv_heads, head_dim):
        self.bs = block_size
        self.k = torch.zeros(num_blocks, block_size, kv_heads, head_dim)
        self.v = torch.zeros_like(self.k)
        self.free = list(range(num_blocks))[::-1]  # free list
        self.ref = [0] * num_blocks                # how many page tables point at each block
        self.seqs = {}                             # seq id -> {"table": [block ids], "len": tokens}

    def used_blocks(self):
        return sum(1 for r in self.ref if r > 0)

    def new_seq(self, sid):
        self.seqs[sid] = {"table": [], "len": 0}

    def _alloc(self):
        b = self.free.pop()  # raises IndexError when the pool is empty: that is "the cache is full"
        self.ref[b] = 1
        return b

    def append(self, sid, k, v):
        """Store the key and value of one new token ([kv_heads, head_dim] each)."""
        s = self.seqs[sid]
        slot = s["len"] % self.bs
        if slot == 0:                        # last block full (or none yet): take a new one
            s["table"].append(self._alloc())
        b = s["table"][-1]
        if self.ref[b] > 1:                  # copy on write: the block is shared, so copy it before changing it
            nb = self._alloc()
            self.k[nb], self.v[nb] = self.k[b].clone(), self.v[b].clone()
            self.ref[b] -= 1
            s["table"][-1], b = nb, nb
        self.k[b, slot], self.v[b, slot] = k, v
        s["len"] += 1

    def fork(self, sid, new_sid):
        """A second request that starts with the same tokens: share every block, copy nothing."""
        s = self.seqs[sid]
        for b in s["table"]:
            self.ref[b] += 1
        self.seqs[new_sid] = {"table": list(s["table"]), "len": s["len"]}

    def release(self, sid):
        for b in self.seqs.pop(sid)["table"]:
            self.ref[b] -= 1
            if self.ref[b] == 0:
                self.free.append(b)

    def gather(self, sid):
        """The contiguous keys and values of a request, read through its page table."""
        s = self.seqs[sid]
        k = self.k[s["table"]].reshape(-1, *self.k.shape[2:])[: s["len"]]
        v = self.v[s["table"]].reshape(-1, *self.v.shape[2:])[: s["len"]]
        return k, v


def attend(q, k, v):
    """q [q_heads, d]; k, v [T, kv_heads, d]. Grouped-query attention for one new token."""
    g = q.shape[0] // k.shape[1]
    k, v = k.repeat_interleave(g, 1), v.repeat_interleave(g, 1)         # [T, q_heads, d]
    w = torch.softmax(torch.einsum("hd,thd->ht", q, k) / math.sqrt(q.shape[1]), dim=-1)
    return torch.einsum("ht,thd->hd", w, v)


gen = torch.Generator().manual_seed(0)
KVH, QH, D, BS = 2, 4, 8, 16
pc = PagedCache(num_blocks=64, block_size=BS, kv_heads=KVH, head_dim=D)
pc.new_seq("A")
ks, vs = [], []
for t in range(53):
    k, v = torch.randn(KVH, D, generator=gen), torch.randn(KVH, D, generator=gen)
    ks.append(k)
    vs.append(v)
    pc.append("A", k, v)
q = torch.randn(QH, D, generator=gen)
ref_out = attend(q, torch.stack(ks), torch.stack(vs))      # contiguous attention
kk, vv = pc.gather("A")
paged_out = attend(q, kk, vv)                              # attention through the page table
print("A: 53 tokens, block size", BS, "| page table", pc.seqs["A"]["table"], "| blocks used", pc.used_blocks())
print("paged attention equals contiguous attention, max difference:", (paged_out - ref_out).abs().max().item())

pc.fork("A", "B")
print("\nfork A -> B (same 53 tokens): blocks used", pc.used_blocks(), "| B's table", pc.seqs["B"]["table"],
      "| refcounts", [pc.ref[b] for b in pc.seqs["B"]["table"]])
snapshot_A = pc.gather("A")[0].clone()
pc.append("B", torch.randn(KVH, D, generator=gen), torch.randn(KVH, D, generator=gen))  # B writes into the shared tail block
print("B appends one token: blocks used", pc.used_blocks(), "| A's table", pc.seqs["A"]["table"], "| B's table",
      pc.seqs["B"]["table"], "| refcounts", [pc.ref[b] for b in pc.seqs["B"]["table"]])
print("A's keys unchanged by B's write:", torch.equal(snapshot_A, pc.gather("A")[0]))
print("blocks without sharing: 8 (4 for A, 4 for B); with sharing:", pc.used_blocks())
pc.release("B")
pc.release("A")
print("both released: blocks used", pc.used_blocks(), "of 64")

# %% [markdown]
# ### 5a · How much memory the three layouts waste (arithmetic on the mixed workload)
#
# This is a model, not a measurement: for the 32 requests of section 4 (128-token prompt plus the
# drawn output length), how many token slots of cache does each layout reserve for them, against the
# tokens they actually hold at the end? Layout 1 reserves the model's longest context per request
# (the simplest scheme); layout 2 reserves `prompt + the longest output the client allows` (512 here);
# layouts 3 and 4 are paged, with 16-token blocks and with 64-token blocks (the block size this vLLM build chose
# for this model, see 6a), allocated as the sequence grows.

# %%
final_len = [MIX_PROMPT + n for n in MIX_OUT]
needed = sum(final_len)
MAX_CTX, MAX_NEW = 2048, 512
layouts = {
    "reserve 2048 tokens per request": MAX_CTX * N_MIX,
    "reserve prompt + 512 per request": (MIX_PROMPT + MAX_NEW) * N_MIX,
    "paged, 16-token blocks": sum(math.ceil(n / 16) * 16 for n in final_len),
    "paged, 64-token blocks": sum(math.ceil(n / 64) * 64 for n in final_len),
}
frag_rows = []
print(f"tokens actually held at the end: {needed:,} ({needed * KV_PER_TOKEN / 2**20:.1f} MiB)")
for name, slots in layouts.items():
    frag_rows.append({
        "layout": name, "requests": N_MIX, "tokens_held": needed, "token_slots_reserved": slots,
        "reserved_mib": round(slots * KV_PER_TOKEN / 2**20, 1), "wasted_pct": round((1 - needed / slots) * 100, 1),
        "requests_per_8_gib_if_all_held_at_once": int(8 * 2**30 // (slots / N_MIX * KV_PER_TOKEN)),
    })
    r = frag_rows[-1]
    print(f"{name:36s} reserved {r['token_slots_reserved']:7,} slots = {r['reserved_mib']:8.1f} MiB, "
          f"{r['wasted_pct']:5.1f} % wasted | requests that fit in 8 GiB: {r['requests_per_8_gib_if_all_held_at_once']:,}")
save_csv("paging-waste.csv", frag_rows)

# %% [markdown]
# ## 6 · The real library: serve with vLLM and measure
#
# vLLM implements everything above: continuous batching, a paged cache, prefix caching and chunked
# prefill. We run its OpenAI-compatible server as a child process of the notebook, bound to `127.0.0.1`,
# and drive it with a small load generator: a closed loop of `C` simulated users, each sending a request,
# reading the streamed tokens, then sending the next. Every request asks for exactly 256 new tokens
# (`ignore_eos`) so all runs do the same work. We time, per request, from sending to the first streamed
# token (**TTFT**) and the gap between streamed tokens afterwards (**TPOT**).

# %%
HAVE_HTTPX = False
if HAVE_VLLM:
    import httpx
    HAVE_HTTPX = True

VLLM_BIN = str(pathlib.Path(sys.executable).parent / "vllm")
PIDFILE = WORK / "servers.pids"
RUNNING = []


class ServerFailed(Exception):
    pass


class Server:
    def __init__(self, name, proc, log_path, startup_s):
        self.name, self.proc, self.log_path, self.startup_s = name, proc, log_path, startup_s

    def log(self):
        return pathlib.Path(self.log_path).read_text(errors="replace")


def log_tail(path, n=14, pattern=r"(Error|error|ERROR|Traceback|ValueError|OutOfMemory|memory|KV cache)"):
    lines = pathlib.Path(path).read_text(errors="replace").splitlines()
    hits = [l for l in lines if re.search(pattern, l)]
    return "\n".join((hits or lines)[-n:])


def start_server(name, extra=(), max_model_len=16384, util=0.80, wait_s=900):
    """Start `vllm serve` on 127.0.0.1 in its own process group and wait for /health."""
    log_path = WORK / f"server-{name}.log"
    cmd = [VLLM_BIN, "serve", MODEL_ID, "--revision", REVISION, "--host", "127.0.0.1", "--port", str(PORT),
           "--dtype", "float16", "--served-model-name", SERVED, "--max-model-len", str(max_model_len),
           "--gpu-memory-utilization", str(util), *extra]
    print("$", " ".join(cmd[1:]))
    t0 = time.time()
    logf = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
    with PIDFILE.open("a") as f:
        f.write(f"{proc.pid}\n")
    srv = Server(name, proc, log_path, None)
    RUNNING.append(srv)
    while time.time() - t0 < wait_s:
        if proc.poll() is not None:
            RUNNING.remove(srv)
            raise ServerFailed(f"server '{name}' exited with code {proc.returncode} after {time.time() - t0:.0f} s")
        try:
            if httpx.get(f"{BASE}/health", timeout=2).status_code == 200:
                srv.startup_s = time.time() - t0
                print(f"server '{name}' ready after {srv.startup_s:.0f} s")
                return srv
        except Exception:
            pass
        time.sleep(2)
    stop_server(srv)
    raise ServerFailed(f"server '{name}' not ready after {wait_s} s")


def stop_server(srv):
    if srv is None:
        return
    try:
        os.killpg(srv.proc.pid, signal.SIGINT)
        srv.proc.wait(90)
    except Exception:
        pass
    try:
        os.killpg(srv.proc.pid, signal.SIGKILL)  # anything the server's own children left behind
    except ProcessLookupError:
        pass
    srv.proc.wait()
    if srv in RUNNING:
        RUNNING.remove(srv)
    time.sleep(4)
    print(f"server '{srv.name}' stopped; GPU memory free {torch.cuda.mem_get_info()[0] / 2**30:.2f} GiB")


atexit.register(lambda: [stop_server(s) for s in list(RUNNING)])


def startup_facts(srv):
    """The numbers the server prints about its own memory plan, as (key, value, line) rows."""
    out, text = [], srv.log()
    pats = {
        "kv_cache_tokens": r"GPU KV cache size: ([\d,]+) tokens",
        "max_concurrency_line": r"(Maximum concurrency for [\d,]+ tokens per request: [\d.]+x)",
        "model_loading": r"(Model loading took [\d.]+ GiB[^\n]*)",
        "kv_memory_gib": r"Available KV cache memory: ([\d.]+) GiB",
        "memory_plan": r"(Free memory on device[^\n]*?KV cache memory in use is [\d.]+ GiB)",
        "chunked_prefill": r"enable_chunked_prefill=(\w+)",
    }
    for key, pat in pats.items():
        m = re.search(pat, text)
        if m:
            out.append({"server": srv.name, "key": key, "value": (m.group(1) or m.group(0)).strip()})
    return out


def cache_config(srv):
    """What the server's /metrics says about its cache: block size, number of blocks, capacity in tokens."""
    text = httpx.get(f"{BASE}/metrics", timeout=5).text
    out = []
    for key in ("block_size", "num_gpu_blocks", "kv_cache_size_tokens", "kv_cache_max_concurrency", "enable_prefix_caching"):
        m = re.search(rf'{key}="([^"]+)"', text)
        if m:
            out.append({"server": srv.name, "key": key, "value": m.group(1)})
    return out


def free_gib():
    return torch.cuda.mem_get_info()[0] / 2**30


# %%
async def stream_request(client, prompt, max_tokens, kind="", t_ref=None):
    """One streamed completion. Returns the request's timings in ms (None when it failed)."""
    body = {"model": SERVED, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0, "ignore_eos": True,
            "stream": True}
    t_send, stamps, status, err = time.perf_counter(), [], None, ""
    try:
        async with client.stream("POST", f"{BASE}/v1/completions", json=body) as r:
            status = r.status_code
            if status != 200:
                err = (await r.aread()).decode(errors="replace")[:400]
            else:
                async for line in r.aiter_lines():
                    if line.startswith("data:") and "[DONE]" not in line:
                        stamps.append(time.perf_counter())
    except Exception as e:  # connection problems are data, not crashes
        err = repr(e)
    res = {"kind": kind, "status": status, "error": err, "prompt_tokens": len(prompt), "chunks": len(stamps),
           "sent_at_s": round(t_send - (t_ref or t_send), 4)}
    if stamps:
        gaps = [(b - a) * 1e3 for a, b in zip(stamps, stamps[1:])]
        res.update(ttft_ms=(stamps[0] - t_send) * 1e3, e2e_ms=(stamps[-1] - t_send) * 1e3,
                   tpot_ms=(stamps[-1] - stamps[0]) * 1e3 / max(1, len(stamps) - 1),
                   max_gap_ms=max(gaps) if gaps else 0.0)
    return res


def run_async(coro):
    """Run a coroutine to completion from a notebook cell (a thread, so a running event loop is no problem)."""
    with concurrent.futures.ThreadPoolExecutor(1) as ex:
        return ex.submit(asyncio.run, coro).result()


async def closed_loop(prompts, out_lens, concurrency):
    """`concurrency` users; each takes the next request as soon as its last one finished."""
    queue = collections.deque(range(len(prompts)))
    results = [None] * len(prompts)
    async with httpx.AsyncClient(timeout=None, limits=httpx.Limits(max_connections=concurrency + 8)) as client:
        async def user():
            while queue:
                i = queue.popleft()
                results[i] = await stream_request(client, prompts[i], out_lens[i])
        t0 = time.perf_counter()
        await asyncio.gather(*[user() for _ in range(concurrency)])
        wall = time.perf_counter() - t0
    return results, wall


async def waves(prompts, out_lens, width):
    """Like a static batch: `width` requests together, and the next ones start only when ALL have finished."""
    results, t0 = [], time.perf_counter()
    async with httpx.AsyncClient(timeout=None, limits=httpx.Limits(max_connections=width + 8)) as client:
        for i in range(0, len(prompts), width):
            results += await asyncio.gather(*[stream_request(client, prompts[j], out_lens[j])
                                              for j in range(i, min(i + width, len(prompts)))])
    return results, time.perf_counter() - t0


def metrics_snapshot():
    text = httpx.get(f"{BASE}/metrics", timeout=5).text
    out = {}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        m = re.match(r"(vllm:[a-z0-9_]+?)(?:\{[^}]*\})?\s+([-\d.e+]+)$", line)
        if m:
            out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(2))
    return out


# %% [markdown]
# ### 6a · Start the server
#
# Settings: `--gpu-memory-utilization 0.80` (the server may take 80 % of the card), `--max-model-len 16384`
# (the longest prompt plus answer it accepts); everything else is the library's default. The server prints
# how it split the memory: read the lines below against your prediction 4.

# %%
srv = None
startup_rows = []
if HAVE_VLLM:
    print(f"GPU memory free before the server starts: {free_gib():.2f} GiB (this notebook's own CUDA context included)")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"after freeing the notebook's copy of the model: {free_gib():.2f} GiB")
    srv = start_server("main")
    startup_rows += startup_facts(srv) + cache_config(srv)
    print("from /metrics:", {r["key"]: r["value"] for r in startup_rows if r["server"] == "main" and r["key"] in
                             ("block_size", "num_gpu_blocks", "kv_cache_size_tokens")})
    for line in srv.log().splitlines():
        if re.search(r"(Model loading took|Available KV cache memory|GPU KV cache size|Maximum concurrency|"
                     r"Chunked prefill|init engine|Graph capturing finished|attention backend|Using .* backend)", line):
            print(line[-230:])
    KV_TOKENS = int(next((r["value"].replace(",", "") for r in startup_rows if r["key"] == "kv_cache_tokens"), 0))
    VLLM_BLOCK = int(next((r["value"] for r in startup_rows if r["key"] == "block_size"), 16))
    print(f"\nthe server holds {KV_TOKENS:,} tokens of KV cache = {KV_TOKENS * KV_PER_TOKEN / 2**30:.2f} GiB "
          f"at {KV_PER_TOKEN:,} bytes per token")
else:
    print("no GPU or no vLLM installed: skipping the server sections")

# %% [markdown]
# ### 6b · Throughput and latency against the number of concurrent users
#
# For each `C`: `max(8, 3C)` requests of 256 prompt tokens and 256 new tokens, `C` at a time, twice; we keep
# the median of the two runs. Throughput is output tokens divided by the wall time of the whole run
# (ramp-up and drain included). The *roofline* column is the model of section 2 with an average
# context of 384 tokens; it ignores everything but weights, cache and arithmetic, so it is an upper bound.

# %%
SWEEP, P_LEN, O_LEN = [1, 2, 4, 8, 16, 32, 64], 256, 256
conc_rows, raw_rows = [], []
if srv:
    run_async(closed_loop([make_prompt(9000 + i, P_LEN) for i in range(16)], [32] * 16, 8))  # warm-up
    print(f"{'C':>3} {'tok/s':>7} {'TTFT med':>9} {'TTFT p95':>9} {'TPOT med':>9} {'TPOT p95':>9} {'e2e s':>7} "
          f"{'roofline':>9} {'% of roofline':>14}")
    for C in SWEEP:
        n_req, per_rep = max(8, 3 * C), []
        for rep in range(2):
            prompts = [make_prompt(C * 1000 + rep * 500 + i, P_LEN) for i in range(n_req)]
            res, wall = run_async(closed_loop(prompts, [O_LEN] * n_req, C))
            ok = [r for r in res if r["status"] == 200 and r["chunks"] > 0]
            assert len(ok) == n_req, [r["error"] for r in res if r["status"] != 200][:2]
            tokens = sum(r["chunks"] for r in ok)
            per_rep.append({
                "wall": wall, "tok_s": tokens / wall, "ttft": [r["ttft_ms"] for r in ok],
                "tpot": [r["tpot_ms"] for r in ok], "e2e": [r["e2e_ms"] for r in ok],
                "chunks": statistics.median(r["chunks"] for r in ok)})
            for r in ok:
                raw_rows.append({"concurrency": C, "repeat": rep, "prompt_tokens": r["prompt_tokens"],
                                 "chunks": r["chunks"], "ttft_ms": round(r["ttft_ms"], 2),
                                 "tpot_ms": round(r["tpot_ms"], 3), "e2e_ms": round(r["e2e_ms"], 1),
                                 "max_gap_ms": round(r["max_gap_ms"], 2)})
        allttft = [x for p in per_rep for x in p["ttft"]]
        alltpot = [x for p in per_rep for x in p["tpot"]]
        alle2e = [x for p in per_rep for x in p["e2e"]]
        tok_s = statistics.median(p["tok_s"] for p in per_rep)
        r_ms = roofline_step(C, P_LEN + O_LEN // 2)[0]
        conc_rows.append({
            "machine": MACHINE, "engine": f"vLLM {VLLM_VERSION}", "concurrency": C, "requests_per_run": n_req,
            "prompt_tokens": P_LEN, "output_tokens": O_LEN, "chunks_per_request": per_rep[0]["chunks"],
            "throughput_tokens_per_s": round(tok_s, 1),
            "ttft_ms_median": round(statistics.median(allttft), 1), "ttft_ms_p95": round(pct(allttft, 0.95), 1),
            "tpot_ms_median": round(statistics.median(alltpot), 2), "tpot_ms_p95": round(pct(alltpot, 0.95), 2),
            "per_user_tokens_per_s": round(1e3 / statistics.median(alltpot), 1),
            "e2e_s_median": round(statistics.median(alle2e) / 1e3, 2),
            "roofline_step_ms": round(r_ms, 3), "roofline_tokens_per_s": round(C / r_ms * 1e3, 1),
        })
        r = conc_rows[-1]
        print(f"{C:3d} {r['throughput_tokens_per_s']:7.0f} {r['ttft_ms_median']:9.1f} {r['ttft_ms_p95']:9.1f} "
              f"{r['tpot_ms_median']:9.2f} {r['tpot_ms_p95']:9.2f} {r['e2e_s_median']:7.2f} "
              f"{r['roofline_tokens_per_s']:9.0f} {r['throughput_tokens_per_s'] / r['roofline_tokens_per_s'] * 100:13.0f}%")
    save_csv("concurrency.csv", conc_rows)
    save_csv("requests-raw.csv", raw_rows)

# %% [markdown]
# ### 6c · Continuous against waves, and what the cache looked like
#
# The same 32 mixed-length requests as section 4, 8 at a time. *Continuous*: eight users in a closed
# loop, so a slot freed by a short request is refilled at once (what vLLM's scheduler is built for). *Waves*:
# the client releases 8 requests, waits until **all** have finished, then releases the next 8, which is
# how a static batch behaves. Same engine, same requests, same hardware; only the scheduling differs.

# %%
if srv:
    mix_prompts = [make_prompt(5000 + i, MIX_PROMPT) for i in range(N_MIX)]
    run_async(closed_loop(mix_prompts[:8], [16] * 8, 8))  # warm-up
    for label, fn in (("vLLM, continuous (8 in flight)", lambda: run_async(closed_loop(mix_prompts, MIX_OUT, MIX_WIDTH))),
                      ("vLLM, waves of 8 (wait for the slowest)", lambda: run_async(waves(mix_prompts, MIX_OUT, MIX_WIDTH)))):
        res, wall = fn()
        ok = [r for r in res if r["status"] == 200]
        assert len(ok) == N_MIX and all(r["chunks"] == n for r, n in zip(res, MIX_OUT)), "token counts differ"
        static_rows.append({
            "machine": MACHINE, "method": label, "requests": N_MIX, "useful_tokens": sum(MIX_OUT),
            "wall_s": round(wall, 2), "useful_tokens_per_s": round(sum(MIX_OUT) / wall, 1),
            "slot_utilisation": round(slot_util, 3) if "waves" in label else "",
        })
        r = static_rows[-1]
        print(f"{label:42s} {r['wall_s']:7.2f} s -> {r['useful_tokens_per_s']:7.1f} useful tokens/s")
    save_csv("static-vs-continuous.csv", static_rows)
    cont = next(r for r in static_rows if "continuous" in r["method"])
    wav = next(r for r in static_rows if "waves" in r["method"])
    print(f"continuous is {cont['useful_tokens_per_s'] / wav['useful_tokens_per_s']:.2f}x the waves' throughput")

# %% [markdown]
# ### 6d · Prefix caching
#
# Many requests start with the same text (a system prompt, a document, the earlier turns of a chat).
# vLLM hashes every full block of prompt tokens, chained to the blocks before it, and keeps finished
# blocks in an LRU pool; a new request whose first blocks hash the same reuses them and prefills only the
# rest. One user at a time, 2,048-token prompts that end in a 32-token question, 8 requests each:
# **cold**: every request has a different 2,048-token prefix; **warm**: the same prefix every time
# (the first request is cold and is reported separately). The counters come from the server's `/metrics`.

# %%
pc_rows = []
if srv:
    SHARED, QLEN, NREQ = 2048, 32, 8
    def cold_prompt(i):
        return make_prompt(7000 + i, SHARED + QLEN)
    base_shared = make_prompt(8000, SHARED)
    def warm_prompt(i):
        return base_shared + [1000 + (i * 331) % 90000] + LONG_IDS[3000 + 40 * i: 3000 + 40 * i + QLEN - 1]
    for label, builder in (("cold: different prefix every time", cold_prompt), ("warm: same 2,048-token prefix", warm_prompt)):
        m0 = metrics_snapshot()
        res, _ = run_async(closed_loop([builder(i) for i in range(NREQ)], [16] * NREQ, 1))
        m1 = metrics_snapshot()
        t = [r["ttft_ms"] for r in res]
        q = m1.get("vllm:prefix_cache_queries_total", 0) - m0.get("vllm:prefix_cache_queries_total", 0)
        h = m1.get("vllm:prefix_cache_hits_total", 0) - m0.get("vllm:prefix_cache_hits_total", 0)
        pc_rows.append({
            "machine": MACHINE, "case": label, "prompt_tokens": len(builder(0)), "requests": NREQ,
            "first_request_ttft_ms": round(t[0], 1), "later_requests_ttft_ms_median": round(statistics.median(t[1:]), 1),
            "prompt_tokens_queried": int(q), "prompt_tokens_served_from_cache": int(h),
            "cache_hit_pct": round(100 * h / q, 1) if q else ""})
        r = pc_rows[-1]
        print(f"{label:36s} TTFT first {r['first_request_ttft_ms']:7.1f} ms | later (median of {NREQ - 1}) "
              f"{r['later_requests_ttft_ms_median']:7.1f} ms | tokens queried {r['prompt_tokens_queried']:,}, "
              f"from cache {r['prompt_tokens_served_from_cache']:,} ({r['cache_hit_pct']} %)")
    save_csv("prefix-cache.csv", pc_rows)

# %% [markdown]
# ### 6e · Where the limits are, read from the server
#
# A request longer than `--max-model-len` is refused at once, before it costs anything. Read the answer.

# %%
if srv:
    r = httpx.post(f"{BASE}/v1/completions", timeout=60,
                   json={"model": SERVED, "prompt": make_prompt(1, 20000), "max_tokens": 8})
    print("20,000-token prompt against --max-model-len 16384 ->", r.status_code)
    print(r.json().get("error", r.text) if r.headers.get("content-type", "").startswith("application/json") else r.text[:300])
    m = metrics_snapshot()
    print("\nkv cache usage right now (0 to 1):", m.get("vllm:kv_cache_usage_perc", m.get("vllm:gpu_cache_usage_perc")))
    save_csv("server-startup.csv", startup_rows)
    stop_server(srv)
    srv = None

# %% [markdown]
# ## 7 · Checkpoint
#
# Compare with your run. The numbers below are the ones the chapter quotes; yours will differ a little
# (one GPU, one machine) but the shape must match.

# %%
if hand_rows and conc_rows:
    print(f"hand loop: step at B=1 {hand_rows[0]['step_ms']:.2f} ms -> B=64 {hand_rows[-1]['step_ms']:.2f} ms; "
          f"tokens/s {hand_rows[0]['tokens_per_s']:.0f} -> {hand_rows[-1]['tokens_per_s']:.0f}")
    print(f"vLLM: tokens/s at C=1 {conc_rows[0]['throughput_tokens_per_s']:.0f}, at C=64 {conc_rows[-1]['throughput_tokens_per_s']:.0f}; "
          f"TPOT {conc_rows[0]['tpot_ms_median']:.1f} ms -> {conc_rows[-1]['tpot_ms_median']:.1f} ms")
    print(f"KV cache the server reserved: {KV_TOKENS:,} tokens = {KV_TOKENS * KV_PER_TOKEN / 2**30:.2f} GiB")
    print("slot utilisation of static batches of 8 on the mixed workload:", f"{slot_util * 100:.1f} %")
print("your predictions:", PREDICT)

# %% [markdown]
# ## 8 · Explore
#
# | Knob | Try | Question |
# | --- | --- | --- |
# | `SWEEP` | add 96 and 128 | Where does throughput stop growing, and what does TPOT do there? Compare with the roofline column. |
# | `P_LEN`, `O_LEN` | 1,024 in and 64 out; 32 in and 1,024 out | Which of TTFT and TPOT moves, and why? Which workload gets more out of batching? |
# | `--max-num-seqs` | 8 and 256 (add to `start_server(extra=...)`) | With 64 users and a limit of 8, where do the other 56 wait, and which metric shows it? |
# | `--gpu-memory-utilization` | 0.5, 0.7, 0.9 | What changes in "GPU KV cache size", and does throughput at 16 users change? |
# | `--block-size` | 8, 16, 32 | How does block size change the waste of section 5a, and the number of page-table entries? |
# | `--no-enable-prefix-caching` | rerun 6d | What happens to the warm case, and to the cold one? |
# | `MIX_OUT` | all 256 tokens | Do the waves still lose to continuous batching? Why or why not? |
# | block size in `PagedCache` | 1, 4, 64 | How many blocks does the forked request copy on its first write? How many tokens of waste at the end of a sequence? |

# %% [markdown]
# ## 9 · Failure playground
#
# Three ways to break the server. Each cell starts a server (or a pair), catches the failure, and shows the
# last relevant lines. For each: what is the symptom, what does the message say it needs, what is the
# arithmetic, and which one setting do you change?

# %% [markdown]
# ### 9a · "The server dies while starting" (or does it?)
#
# `--gpu-memory-utilization` is a fraction of the card's *total* memory that the server may use. Three
# experiments. (i) Ask for 0.99 on an otherwise empty card. (ii) Ask for the ordinary 0.80 while another
# program on the same GPU (here: this notebook, holding 3 GiB) has taken memory first. (iii) The same as (ii)
# with the extensible KV cache turned off (`--disable-extensible-kv-cache`), which is how earlier vLLM versions
# sized the cache. Predict each outcome first: starts, or refuses? What is the KV cache size?

# %%
fail_rows = []


def try_start(case, name, util, extra=(), pattern=r"(ValueError|Error|memory)"):
    try:
        s = start_server(name, util=util, extra=extra, wait_s=400)
        info = startup_facts(s)
        tokens = next((r["value"] for r in info if r["key"] == "kv_cache_tokens"), "?")
        print(f"  -> started; KV cache {tokens} tokens")
        fail_rows.append({"case": case, "result": "started", "message": f"KV cache {tokens} tokens"})
        stop_server(s)
    except ServerFailed as e:
        print(" ", e)
        print(log_tail(WORK / f"server-{name}.log", 6, pattern))
        fail_rows.append({"case": case, "result": "failed",
                          "message": log_tail(WORK / f"server-{name}.log", 2, pattern).replace("\n", " | ")[-500:]})


if HAVE_VLLM:
    print(f"free GPU memory before: {free_gib():.2f} GiB of {torch.cuda.mem_get_info()[1] / 2**30:.2f} GiB")
    try_start("0.99, empty card", "gpu-util-099", 0.99)
    hog = torch.empty(3 * 2**30, dtype=torch.uint8, device="cuda")
    print(f"\nanother program now holds 3 GiB; free GPU memory {free_gib():.2f} GiB")
    try_start("0.80, 3 GiB already taken", "gpu-util-080-shared", 0.80)
    try_start("0.80, 3 GiB already taken, extensible KV cache off", "gpu-util-080-shared-fixed", 0.80,
              extra=["--disable-extensible-kv-cache"], pattern=r"(ValueError|Free memory)")
    del hog
    torch.cuda.empty_cache()

# %% [markdown]
# Questions: the setting is a fraction of what, and when is it checked against what is *free*? Which
# of the three runs refused to start, and what did the message tell you to do? Why did the other two start
# anyway, and what did the cache size do? What does the extensible cache not protect against (a program that
# allocates after the server has started)? Which value would you choose on a card you share, and what would
# you change instead?

# %% [markdown]
# ### 9b · "It refuses to start: the context is larger than the cache"
#
# We ask for the model's full 32,768-token context but give the KV cache a budget of 300 MiB.
# At 28,672 bytes per token, how many tokens is that, and how many does one maximum-length request need?
# Work it out *before* you run the cell.

# %%
if HAVE_VLLM:
    try:
        s = start_server("tiny-kv", extra=["--kv-cache-memory-bytes", str(300 * 2**20)], max_model_len=32768, wait_s=400)
        stop_server(s)
        res = "started"
    except ServerFailed as e:
        res = "failed"
        print(e)
        print(log_tail(WORK / "server-tiny-kv.log", 8, r"(ValueError|KV cache|max seq len|estimated maximum)"))
    fail_rows.append({"case": "max_model_len 32768 with a 300 MiB KV cache", "result": res,
                      "message": log_tail(WORK / "server-tiny-kv.log", 2, r"(ValueError|KV cache)").replace("\n", " | ")[-500:]})
    save_csv("failure-startup.csv", fail_rows)

# %% [markdown]
# Questions: what does the message say the model needs, what does it say is available, and what maximum
# length does it suggest? Check its numbers against 28,672 bytes per token. Name two different fixes: one
# that keeps the context and one that keeps the memory budget.

# %% [markdown]
# ### 9c · "One long prompt freezes everybody"
#
# Four users are streaming a long answer. Then an 8,192-token prompt arrives, followed by short requests
# (128 tokens in, 16 out) every 100 ms. We measure the short requests' TTFT, and the longest gap in
# the four streams, with and without the long prompt. The server runs three times with a different
# per-step token budget (`--max-num-batched-tokens`): 16,384 (the long prompt fits in one step), the default
# (2,048 for this version on this card) and 512.

# %%
async def stall_run(with_long, seed=0, long_len=8192, n_bg=4, bg_out=400, n_short=12, gap_s=0.1):
    async with httpx.AsyncClient(timeout=None, limits=httpx.Limits(max_connections=40)) as client:
        bg = [asyncio.create_task(stream_request(client, make_prompt(900 + i, 64), bg_out, "bg")) for i in range(n_bg)]
        await asyncio.sleep(1.0)  # all four are decoding
        t_ref = time.perf_counter()
        tasks = []
        if with_long:
            tasks.append(asyncio.create_task(stream_request(client, make_prompt(77 + 1000 * seed, long_len), 8, "long", t_ref)))
        await asyncio.sleep(gap_s)
        for k in range(n_short):
            tasks.append(asyncio.create_task(stream_request(client, make_prompt(300 + k, 128), 16, "short", t_ref)))
            await asyncio.sleep(gap_s)
        res = await asyncio.gather(*tasks, *bg)
    return res


stall_rows = []
if HAVE_VLLM:
    # the default budget of `vllm serve` for this version on a card under 70 GB is 2048 (vllm/engine/arg_utils.py)
    for label, budget, extra in (("budget 16384", 16384, ["--max-num-batched-tokens", "16384"]),
                                 ("default budget", 2048, []),
                                 ("budget 512", 512, ["--max-num-batched-tokens", "512"])):
        s = start_server("stall-" + label.replace(" ", "-"), extra=extra)
        startup_rows += startup_facts(s)
        run_async(closed_loop([make_prompt(9500 + i, 256) for i in range(8)], [16] * 8, 4))  # warm-up
        for phase, with_long in (("without long prompt", False), ("with 8,192-token prompt", True)):
            for rep in range(3):  # a different long prompt each time, or the prefix cache would serve the repeat
                res = run_async(stall_run(with_long, seed=rep))
                short = [r for r in res if r["kind"] == "short"]
                bg = [r for r in res if r["kind"] == "bg"]
                lg = [r for r in res if r["kind"] == "long"]
                stall_rows.append({
                    "machine": MACHINE, "server": label, "max_num_batched_tokens": budget, "phase": phase, "repeat": rep,
                    "short_ttft_ms_median": round(statistics.median(r["ttft_ms"] for r in short), 1),
                    "short_ttft_ms_max": round(max(r["ttft_ms"] for r in short), 1),
                    "stream_max_gap_ms": round(max(r["max_gap_ms"] for r in bg), 1),
                    "long_ttft_ms": round(lg[0]["ttft_ms"], 1) if lg else ""})
                r = stall_rows[-1]
                print(f"  {phase:26s} run {rep}: short TTFT median {r['short_ttft_ms_median']:8.1f} ms, max "
                      f"{r['short_ttft_ms_max']:8.1f} ms | longest gap in a stream {r['stream_max_gap_ms']:8.1f} ms | "
                      f"long prompt TTFT {r['long_ttft_ms']}")
        stop_server(s)
    save_csv("long-prompt-stall.csv", stall_rows)
    save_csv("server-startup.csv", startup_rows)

# %% [markdown]
# Questions: how long was the stall, and does it match your prediction 5? Which setting makes it
# shorter, and what does it cost the long prompt itself? Why does a smaller per-step budget help the
# short requests but delay the long one? (Hint: what does the scheduler fill the step with first?)

# %% [markdown]
# ## 10 · Versions tested

# %%
print("Python", platform.python_version(), "|", platform.platform())
print("PyTorch", torch.__version__, "| CUDA runtime", torch.version.cuda)
import transformers  # noqa: E402
print("transformers", transformers.__version__, "| vLLM", VLLM_VERSION, "| httpx", importlib.metadata.version("httpx") if HAVE_HTTPX else None)
print("model", MODEL_ID, "revision", REVISION, "| dtype float16")
if ON_GPU:
    print("GPU:", torch.cuda.get_device_name(0), "| compute capability", torch.cuda.get_device_capability(0))
    try:
        print("NVIDIA driver", subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                              capture_output=True, text=True).stdout.strip())
    except Exception:
        pass
leftover = subprocess.run(["pgrep", "-f", "vllm serve"], capture_output=True, text=True).stdout.split()
print("vLLM servers still running from this notebook:", [p for p in leftover if int(p) in {s.proc.pid for s in RUNNING}])
