# %% [markdown]
# # Lab 6.1 · Prefill, Decode and the KV Cache
#
# **Goal:** write the text-generation loop by hand for a real open model, with and without a KV
# cache; measure time per token against position, time to first token against prompt length, decode
# speed against the memory-bandwidth ceiling, and the cache's size in bytes against the formula; then
# break the loop three ways.
#
# **Runs on:** an NVIDIA GPU with at least 8 GB (free Kaggle or Colab T4; the book's numbers come
# from an RTX 3060 12 GB). Without a GPU every cell still runs on the CPU with the 0.5 B sibling of the
# model, much smaller sizes and float32, so you can read the code and the printed tables; the
# bandwidth story is a GPU story. Install: `uv run --with torch --with transformers --with matplotlib
# jupyter lab` (the first run downloads about 3 GB of weights from Hugging Face, no login needed).
#
# **Versions tested:** printed by the last cell.

# %%
import copy
import csv
import gc
import math
import os
import pathlib
import platform
import statistics
import subprocess
import time
import warnings

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

warnings.filterwarnings("ignore")  # transformers 5 renames `past_key_values` (still accepted) and warns on every call
transformers.logging.set_verbosity_error()

torch.set_grad_enabled(False)  # an inference lab: never build autograd graphs (they would keep activations alive)

ON_GPU = torch.cuda.is_available() and os.environ.get("LAB_DEVICE", "cuda") == "cuda"
DEVICE = "cuda" if ON_GPU else "cpu"

# The serving model of Vols 6-7 (data/models.json): Qwen2.5-1.5B-Instruct, Apache-2.0, ungated, pinned
# to an exact revision so everybody loads the same weights. Without a GPU: its 0.5 B sibling.
MODELS = {
    "gpu": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
    "cpu": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
}
MODEL_ID, REVISION = MODELS["gpu" if ON_GPU else "cpu"]
DTYPE = torch.float16 if ON_GPU else torch.float32
SMALL = not ON_GPU  # CPU path: smaller sizes so every cell finishes in a minute or two
print("PyTorch", torch.__version__, "| transformers", transformers.__version__, "| device:", DEVICE)
print("model:", MODEL_ID, "@", REVISION[:10], "| dtype:", str(DTYPE).replace("torch.", ""))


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
            d = candidate / "lab-6-1-kvcache"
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
# Write your answers down before you run anything below. The cells that follow print the real
# numbers next to them.
#
# 1. **Ceiling.** The model has `P` parameters, each `b` bytes. Your GPU moves `B` bytes per second.
#    At most how many tokens per second can one user get, ignoring everything but reading the weights?
# 2. **Recompute.** Generating 512 tokens from a 32-token prompt *without* a cache re-reads and
#    re-processes the whole sequence at every step. How many token positions are processed in total,
#    against how many with a cache?
# 3. **Cache size.** Per token, the cache stores one key and one value vector for every layer and every
#    key/value head. How many bytes per token for this model? (Look at its `config.json` first.)
# 4. **First token.** Will the first token of a 4,096-token prompt take about as long as a later
#    token, 10 times as long, or 100 times as long?
# 5. **Growth.** With a cache, will the time per token at position 4,096 be the same as at position 64?
#
# Keep your numbers in the dict below; the last cell of the Explore section prints them again.

# %%
PREDICT = {
    "ceiling_tokens_per_s": None,
    "positions_no_cache": None,
    "positions_with_cache": None,
    "kv_bytes_per_token": None,
    "first_token_4096_vs_later_token": None,
    "decode_pos4096_vs_pos64": None,
}
print(PREDICT)

# %% [markdown]
# ## 2 · Load the model and read its shape
#
# Everything the cache needs is in the model's configuration: the number of layers, how many
# key/value heads each has, and how wide a head is. Hugging Face `transformers` loads the weights; the
# loop that generates text is ours.

# %%
tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=REVISION, dtype=DTYPE).to(DEVICE).eval()
cfg = model.config

LAYERS = cfg.num_hidden_layers
Q_HEADS = cfg.num_attention_heads
KV_HEADS = cfg.num_key_value_heads
HEAD_DIM = getattr(cfg, "head_dim", None) or cfg.hidden_size // Q_HEADS
D_MODEL = cfg.hidden_size
VOCAB = cfg.vocab_size
ITEM = torch.finfo(DTYPE).bits // 8  # bytes per number

PARAMS = sum(p.numel() for p in model.parameters())  # tied weights are counted once
MODEL_BYTES = sum(p.numel() * p.element_size() for p in model.parameters())
EMBED_PARAMS = VOCAB * D_MODEL
BODY_PARAMS = PARAMS - EMBED_PARAMS  # what a token's forward pass multiplies (tied embeddings)

print(f"layers {LAYERS} | query heads {Q_HEADS} | key/value heads {KV_HEADS} | head_dim {HEAD_DIM} "
      f"| d_model {D_MODEL} | vocab {VOCAB:,}")
print(f"tie_word_embeddings {cfg.tie_word_embeddings} | max_position_embeddings {cfg.max_position_embeddings:,}")
print(f"parameters {PARAMS:,} ({PARAMS / 1e9:.3f} B) | of which embedding matrix {EMBED_PARAMS:,}")
print(f"weights in memory {MODEL_BYTES:,} bytes = {MODEL_BYTES / 1e9:.3f} GB = {MODEL_BYTES / 2**30:.3f} GiB")


def kv_bytes(tokens, batch=1, kv_heads=None, layers=LAYERS, head_dim=HEAD_DIM, item=ITEM):
    """The formula: 2 (key and value) x layers x kv_heads x head_dim x bytes x tokens x batch."""
    kv_heads = KV_HEADS if kv_heads is None else kv_heads
    return 2 * layers * kv_heads * head_dim * item * tokens * batch


per_token = kv_bytes(1)
per_token_mha = kv_bytes(1, kv_heads=Q_HEADS)
print(f"KV cache per token: {per_token:,} bytes = {per_token / 1024:.2f} KiB "
      f"(if every query head had its own key/value: {per_token_mha:,} bytes, {per_token_mha / per_token:.0f}x more)")

# %% [markdown]
# ## 3 · Build: the generation loop by hand
#
# `model(...)` returns the scores of the next token at every position. For generation we need the
# scores at the *last* position only, so we call the stack of layers (`model.model`), take the last
# hidden vector, and multiply it by the output matrix (`model.lm_head`) ourselves. Taking the last
# position before the output matrix matters: scoring all positions would build a `[tokens, vocab]`
# table, 151,936 numbers per token. Failure playground 7c shows what that costs.
#
# **Loop A, no cache.** Every step feeds the *whole* sequence again and keeps one answer.
# **Loop B, with a cache.** One *prefill* step feeds the whole prompt and keeps every layer's keys and
# values; every later *decode* step feeds one token and reads the cache.
#
# Greedy decoding (always the highest score) makes the two loops comparable: they must produce the
# same tokens. We ignore the end-of-text token so every run produces exactly `n_new` tokens.

# %%
STORY = (
    "Once upon a time, in a small village by the sea, there lived a fisherman named Tomas. "
    "Every morning before the sun came up he pushed his old blue boat into the water and rowed out past "
    "the rocks. The sea was quiet that day, and the gulls followed him all the way to the edge of the bay. "
    "When he reached his usual spot he stopped rowing, looked down into the dark water, and saw something "
    "shining at the bottom. It was small and round, and it was glowing like a lantern. "
)
# A long text to cut prompts of any length from: the story, then a list of facts, repeated.
FACTS = (
    "The library opens at nine and closes at five. The bus to the harbour leaves every twenty minutes. "
    "Bread is baked in the village every morning, and the market sells apples, pears and fish. "
)
LONG_TEXT = STORY + (FACTS + STORY) * 400
LONG_IDS = tok(LONG_TEXT, return_tensors="pt").input_ids[0]
print("long text:", len(LONG_IDS), "tokens; story alone:", len(tok(STORY).input_ids), "tokens")


def prompt_ids(n, batch=1):
    """The first n tokens of the long text, as a [batch, n] tensor on the device."""
    return LONG_IDS[:n].unsqueeze(0).repeat(batch, 1).to(DEVICE)


@torch.no_grad()
def last_token(hidden):
    """Scores for the next token from the LAST position only, then the greedy choice."""
    return model.lm_head(hidden[:, -1]).argmax(-1)  # [batch]


@torch.no_grad()
def generate_no_cache(ids, n_new):
    """Loop A. Returns (tokens, ms per step). Step i feeds ALL len(ids) + i tokens."""
    ids, times = ids.clone(), []
    for _ in range(n_new):
        sync()
        t0 = time.perf_counter()
        hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
        nxt = last_token(hidden)
        nxt_cpu = nxt.tolist()  # reading the answer back also waits for the GPU
        times.append((time.perf_counter() - t0) * 1e3)
        ids = torch.cat([ids, nxt[:, None]], dim=1)
    return ids, times


@torch.no_grad()
def generate_cache(ids, n_new):
    """Loop B. Returns (tokens, ms per step, the cache). Step 0 is the prefill, the rest are decode."""
    P = ids.shape[1]
    out_ids, times = ids.clone(), []
    sync()
    t0 = time.perf_counter()
    out = model.model(input_ids=ids, position_ids=torch.arange(P, device=DEVICE)[None], use_cache=True)
    cache = out.past_key_values
    nxt = last_token(out.last_hidden_state)
    nxt.tolist()
    times.append((time.perf_counter() - t0) * 1e3)  # time to first token (TTFT)
    out_ids = torch.cat([out_ids, nxt[:, None]], dim=1)
    for i in range(1, n_new):
        sync()
        t0 = time.perf_counter()
        out = model.model(
            input_ids=nxt[:, None],                               # ONE new token
            position_ids=torch.full((ids.shape[0], 1), P + i - 1, device=DEVICE),  # its position
            past_key_values=cache,                                # everything before it
            use_cache=True,
        )
        nxt = last_token(out.last_hidden_state)
        nxt.tolist()
        times.append((time.perf_counter() - t0) * 1e3)
        out_ids = torch.cat([out_ids, nxt[:, None]], dim=1)
    return out_ids, times, cache


# Checkpoint 1: both loops write the same text.
story_ids = tok(STORY, return_tensors="pt").input_ids.to(DEVICE)
N_CHECK = 24
a, _ = generate_no_cache(story_ids, N_CHECK)
b, _, _ = generate_cache(story_ids, N_CHECK)
print("identical tokens:", torch.equal(a, b), f"({N_CHECK} new tokens)")
print("continuation:", repr(tok.decode(b[0, story_ids.shape[1]:])))

# %% [markdown]
# ### The work, counted
#
# Without a cache, step `i` processes `P + i` positions; with one, the prefill processes `P` and every
# decode step processes 1. Count them for 512 new tokens after a 32-token prompt:

# %%
P0, N_NEW = 32, (96 if SMALL else 512)
no_cache_positions = sum(P0 + i for i in range(N_NEW))
cache_positions = P0 + (N_NEW - 1)
print(f"prompt {P0}, {N_NEW} new tokens")
print(f"positions processed, no cache : {no_cache_positions:,}")
print(f"positions processed, cache    : {cache_positions:,}  "
      f"({no_cache_positions / cache_positions:.0f}x fewer)")

# %% [markdown]
# ## 4 · Measure
#
# ### 4a · Time per token against position, with and without the cache
#
# Three repeats per loop; the table keeps the median per position. One CSV row per position.

# %%
REPEATS = 2 if SMALL else 3
ids0 = prompt_ids(P0)
generate_cache(ids0, 8)  # warm-up: kernels, allocator
generate_no_cache(ids0, 4)

runs_nc, runs_c = [], []
for r in range(REPEATS):
    _, t = generate_no_cache(ids0, N_NEW)
    runs_nc.append(t)
    _, t, _ = generate_cache(ids0, N_NEW)
    runs_c.append(t)

rows = []
for i in range(N_NEW):
    pos = P0 + i  # tokens in the context when this token is produced
    rows.append({"machine": MACHINE, "mode": "no_cache", "step": i, "context_tokens": pos,
                 "ms": round(statistics.median(r[i] for r in runs_nc), 3)})
    rows.append({"machine": MACHINE, "mode": "cache", "step": i, "context_tokens": pos,
                 "ms": round(statistics.median(r[i] for r in runs_c), 3)})
save_csv("time-per-token.csv", rows)

nc = [r["ms"] for r in rows if r["mode"] == "no_cache"]
cc = [r["ms"] for r in rows if r["mode"] == "cache"]
print(f"{'step':>5} {'context':>8} {'no cache ms':>12} {'cache ms':>9}")
for i in (0, 1, 2, 8, 32, 64, 128, 256, N_NEW - 1):
    if i < N_NEW:
        print(f"{i:5d} {P0 + i:8d} {nc[i]:12.2f} {cc[i]:9.2f}")
print(f"total time for {N_NEW} tokens: no cache {sum(nc) / 1e3:.2f} s | cache {sum(cc) / 1e3:.2f} s "
      f"| cache is {sum(nc) / sum(cc):.1f}x faster overall")
print(f"decode only (steps 1..): median cache step {statistics.median(cc[1:]):.2f} ms "
      f"= {1e3 / statistics.median(cc[1:]):.1f} tokens/s")

# %% [markdown]
# ### 4b · Time to first token against prompt length
#
# **TTFT** is the time from "prompt handed in" to "first token available". It is the prefill step plus
# one read-back. Prefill does `2 x parameters` FLOP per prompt token, so beyond some length the
# cores, not the weight read, set the time. We compute both limits first:
#
# ```text
# weight read   = model bytes / bandwidth                      (a floor, independent of length)
# prefill compute = FLOP / measured fp16 matmul speed           (grows with length)
# FLOP ~ 2 x body parameters x L  +  4 x layers x q_heads x head_dim x L^2 / 2   (causal attention)
# ```
#
# First, the two machine numbers, measured here the way Lab 4.1 measured them.

# %%
def bench(fn, loops=20, repeats=7):
    """Median ms per call: warm up, run `loops` calls between two syncs, repeat, take the median."""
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


if ON_GPU:
    x = torch.empty(2**27, device="cuda", dtype=torch.float32)  # 512 MiB
    y = torch.empty_like(x)
    ms = bench(lambda: torch.add(x, 1.0, out=y), loops=10)
    BW = 2 * x.numel() * 4 / (ms / 1e3)  # read x, write y
    del x, y
    A = torch.randn(8192, 8192, device="cuda", dtype=torch.float16)
    ms = bench(lambda: A @ A, loops=5)
    PEAK16 = 2 * 8192**3 / (ms / 1e3)  # FLOP/s
    del A
    torch.cuda.empty_cache()
else:
    BW, PEAK16 = float("nan"), float("nan")
BW_REF = 336.2e9  # Ch 4.1: best add on the RTX 3060
print(f"bandwidth measured here: {BW / 1e9:.1f} GB/s   (Ch 4.1 on the RTX 3060: {BW_REF / 1e9:.1f})")
print(f"fp16 matmul measured here: {PEAK16 / 1e12:.2f} TFLOP/s")
# The ceiling uses the book's 336.2 GB/s on the RTX 3060 (Ch 4.1, a 3 GiB add), your own measurement elsewhere;
# on CPU it shows the RTX 3060 numbers, labelled.
CEIL_BW = BW_REF if (not ON_GPU or "3060" in torch.cuda.get_device_name(0)) else BW
print(f"weight read floor: {MODEL_BYTES / CEIL_BW * 1e3:.2f} ms -> ceiling "
      f"{CEIL_BW / MODEL_BYTES:.1f} tokens/s at {CEIL_BW / 1e9:.1f} GB/s")


def prefill_flop(L):
    return 2 * BODY_PARAMS * L + 4 * LAYERS * Q_HEADS * HEAD_DIM * L * L / 2


@torch.no_grad()
def ttft_ms(L, repeats):
    ids = prompt_ids(L)
    pos = torch.arange(L, device=DEVICE)[None]

    def once():
        sync()
        t0 = time.perf_counter()
        out = model.model(input_ids=ids, position_ids=pos, use_cache=True)
        last_token(out.last_hidden_state).tolist()
        return (time.perf_counter() - t0) * 1e3

    once()
    return statistics.median(once() for _ in range(repeats))


LENGTHS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]
if SMALL:
    LENGTHS = [1, 4, 16, 64, 256, 1024]
rows = []
for L in LENGTHS:
    ms = ttft_ms(L, repeats=7 if L <= 1024 else 3)
    rows.append({
        "machine": MACHINE, "prompt_tokens": L, "ttft_ms": round(ms, 3),
        "prefill_tokens_per_s": round(L / (ms / 1e3), 1),
        "flop": int(prefill_flop(L)),
        "compute_ms_at_measured_peak": round(prefill_flop(L) / PEAK16 * 1e3, 3) if ON_GPU else "",
        "weight_read_ms": round(MODEL_BYTES / CEIL_BW * 1e3, 3),
    })
    r = rows[-1]
    print(f"L = {L:6d}  TTFT {r['ttft_ms']:9.2f} ms  prefill {r['prefill_tokens_per_s']:9.1f} tok/s  "
          f"compute floor {r['compute_ms_at_measured_peak']}  weight-read floor {r['weight_read_ms']}")
save_csv("ttft.csv", rows)

# %% [markdown]
# ### 4c · Decode speed against the bandwidth ceiling
#
# Decode reads every weight once per token, plus the whole cache so far:
#
# ```text
# ceiling(T) = ( model bytes + KV bytes at T tokens ) / bandwidth          (ms per token)
# ```
#
# We prefill a context of `T` tokens, then time 32 decode steps and take the median. Two versions of the
# same step: **eager**, the loop of section 3, where Python launches every kernel one by one; and a
# **CUDA graph**, where the whole step is recorded once and replayed with a single launch. The graph
# needs a cache whose tensors never move (`StaticCache`), sized here for `T` + 40 tokens.

# %%
@torch.no_grad()
def decode_ms(T, steps=32, batch=1):
    """Median wall ms of one eager decode step at context length T (after a prefill of T tokens)."""
    ids = prompt_ids(T, batch)
    out = model.model(input_ids=ids, use_cache=True)
    cache = out.past_key_values
    nxt = last_token(out.last_hidden_state)
    del out
    times = []
    for i in range(steps):
        sync()
        t0 = time.perf_counter()
        o = model.model(input_ids=nxt[:, None], position_ids=torch.full((batch, 1), T + i, device=DEVICE),
                        past_key_values=cache, use_cache=True)
        nxt = last_token(o.last_hidden_state)
        nxt.tolist()
        times.append((time.perf_counter() - t0) * 1e3)
    del cache, o
    return statistics.median(times[2:])  # drop two warm-up steps


@torch.no_grad()
def graph_decode(T, steps=32):
    """Median wall ms of one decode step replayed from a CUDA graph, and the tokens it wrote.
    Greedy decoding from the same prompt as `decode_ms`, so the tokens can be compared."""
    from transformers import StaticCache
    ids = prompt_ids(T)
    cache = StaticCache(config=cfg, max_cache_len=T + steps + 8)
    out = model.model(input_ids=ids, position_ids=torch.arange(T, device=DEVICE)[None],
                      past_key_values=cache, use_cache=True)
    first = last_token(out.last_hidden_state)
    tok_s = first[:, None].clone()                       # static input: the graph always reads these addresses
    pos_s = torch.full((1, 1), T, device=DEVICE)

    def step():
        o = model.model(input_ids=tok_s, position_ids=pos_s, past_key_values=cache, use_cache=True)
        return last_token(o.last_hidden_state)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):                        # warm-up (allocations, kernel selection) off the graph
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):                        # record one step
        out_s = step()
    for layer in cache.layers:                           # the warm-up steps advanced the cache; rewind to T
        layer.cumulative_length.fill_(T)
    toks, times = [first.item()], []
    for i in range(steps):
        pos_s.fill_(T + i)
        sync()
        t0 = time.perf_counter()
        graph.replay()
        tok_s.copy_(out_s[:, None])
        toks.append(out_s.item())
        times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times[2:]), toks


@torch.no_grad()
def eager_tokens(T, steps=32):
    out = model.model(input_ids=prompt_ids(T), use_cache=True)
    cache, nxt = out.past_key_values, last_token(out.last_hidden_state)
    toks = [nxt.item()]
    for i in range(steps):
        o = model.model(input_ids=nxt[:, None], position_ids=torch.full((1, 1), T + i, device=DEVICE),
                        past_key_values=cache, use_cache=True)
        nxt = last_token(o.last_hidden_state)
        toks.append(nxt.item())
    return toks


# %%
def cuda_kernels(T, static=False, k_top=6):
    """Profile one eager decode step at context T with the growing cache (or, with static=True, the
    pre-allocated one). Returns (kernel count, GPU busy ms, CPU issue ms, top kernels as (name, ms, launches))."""
    from torch.profiler import ProfilerActivity, profile
    if static:
        from transformers import StaticCache
        cache = StaticCache(config=cfg, max_cache_len=T + 40)
        out = model.model(input_ids=prompt_ids(T), position_ids=torch.arange(T, device=DEVICE)[None],
                          past_key_values=cache, use_cache=True)
    else:
        out = model.model(input_ids=prompt_ids(T), use_cache=True)
        cache = out.past_key_values
    nxt = last_token(out.last_hidden_state)
    del out
    pos = [T]

    @torch.no_grad()
    def step():
        o = model.model(input_ids=nxt[:, None], position_ids=torch.full((1, 1), pos[0], device=DEVICE),
                        past_key_values=cache, use_cache=True)
        pos[0] += 1
        return last_token(o.last_hidden_state)

    step(); step(); sync()
    t0 = time.perf_counter()
    step()
    issue_ms = (time.perf_counter() - t0) * 1e3  # Python returns once everything is queued
    sync()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        step()
        sync()
    by_name, total_us, n = {}, 0.0, 0
    for e in prof.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            us = e.device_time if hasattr(e, "device_time") else e.cuda_time
            d = by_name.setdefault(e.name, [0.0, 0])
            d[0] += us
            d[1] += 1
            total_us += us
            n += 1
    top = sorted(((name, v[0] / 1e3, v[1]) for name, v in by_name.items()), key=lambda x: -x[1])[:k_top]
    return n, total_us / 1e3, issue_ms, top


def free_memory():
    gc.collect()
    if ON_GPU:
        torch.cuda.empty_cache()


# %%
CONTEXTS = [16, 128, 512, 1024, 2048, 4096, 8192, 16384]
if SMALL:
    CONTEXTS = [16, 128, 512, 1024]
ceil_of = lambda T: (MODEL_BYTES + kv_bytes(T)) / CEIL_BW * 1e3
print(f"ceiling = ({MODEL_BYTES:,} bytes + cache) / {CEIL_BW / 1e9:.1f} GB/s")

# Pass 1: eager wall time. Done first on purpose: after the profiler has run once, every later call
# in the process is slower (the profiler's hooks stay installed), which would inflate these numbers.
decode_ms(16, steps=6)  # warm-up
eager = {T: decode_ms(T) for T in CONTEXTS}
for T in CONTEXTS:
    print(f"context {T:6d} | eager {eager[T]:6.2f} ms/token = {1e3 / eager[T]:5.1f} tok/s | "
          f"ceiling {ceil_of(T):.2f} ms = {1e3 / ceil_of(T):.1f} tok/s | eager is {100 * ceil_of(T) / eager[T]:.1f} % of it")

# Pass 2: the same step replayed from a CUDA graph.
graph = {}
if ON_GPU:
    for T in CONTEXTS:
        try:
            g_ms, g_toks = graph_decode(T)
            graph[T] = (g_ms, g_toks == eager_tokens(T))
        except Exception as e:  # an older transformers without the StaticCache layout used here
            print("graph decode skipped:", type(e).__name__, str(e)[:120])
        free_memory()
        if T in graph:
            print(f"context {T:6d} | graph {graph[T][0]:6.2f} ms/token = {1e3 / graph[T][0]:5.1f} tok/s "
                  f"(same tokens as eager: {graph[T][1]}) | {100 * ceil_of(T) / graph[T][0]:.1f} % of the ceiling")

# Pass 3: what the GPU was busy with (profiler), per context.
busy, k_rows = {}, []
if ON_GPU:
    for T in CONTEXTS:
        busy[T] = cuda_kernels(T)
        free_memory()
        for name, kms, cnt in busy[T][3]:
            k_rows.append({"machine": MACHINE, "cache": "growing", "context_tokens": T, "kernel": name[:150],
                           "total_ms": round(kms, 3), "launches": cnt})
        print(f"context {T:6d} | {busy[T][0]} kernels | GPU busy {busy[T][1]:6.2f} ms | Python issue {busy[T][2]:6.2f} ms")
    n_s, busy_s, issue_s, top_s = cuda_kernels(CONTEXTS[-1], static=True)
    for name, kms, cnt in top_s:
        k_rows.append({"machine": MACHINE, "cache": "static", "context_tokens": CONTEXTS[-1], "kernel": name[:150],
                       "total_ms": round(kms, 3), "launches": cnt})
    print(f"static cache at {CONTEXTS[-1]}: {n_s} kernels | GPU busy {busy_s:.2f} ms")
    free_memory()

rows = []
for T in CONTEXTS:
    g = graph.get(T)
    rows.append({
        "machine": MACHINE, "context_tokens": T, "kv_bytes": kv_bytes(T),
        "eager_ms": round(eager[T], 3), "eager_tokens_per_s": round(1e3 / eager[T], 2),
        "gpu_busy_ms": round(busy[T][1], 3) if T in busy else "",
        "cpu_issue_ms": round(busy[T][2], 3) if T in busy else "",
        "kernels_per_step": busy[T][0] if T in busy else "",
        "graph_ms": round(g[0], 3) if g else "",
        "graph_tokens_per_s": round(1e3 / g[0], 2) if g else "",
        "graph_tokens_match_eager": g[1] if g else "",
        "ceiling_ms": round(ceil_of(T), 3), "ceiling_tokens_per_s": round(1e3 / ceil_of(T), 2),
        "eager_pct_of_ceiling": round(100 * ceil_of(T) / eager[T], 1),
        "graph_pct_of_ceiling": round(100 * ceil_of(T) / g[0], 1) if g else "",
    })
save_csv("decode-vs-context.csv", rows)
if k_rows:
    save_csv("decode-kernels.csv", k_rows)
    for cache_kind, T in (("growing", CONTEXTS[0]), ("growing", CONTEXTS[-1]), ("static", CONTEXTS[-1])):
        print(f"top GPU kernels, {cache_kind} cache, context {T}:")
        for r in [r for r in k_rows if r["context_tokens"] == T and r["cache"] == cache_kind]:
            print(f"    {r['total_ms']:7.3f} ms  x{r['launches']:<4d} {r['kernel'][:100]}")

# %% [markdown]
# Read the columns against each other. The eager wall time per token barely moves with the context and sits
# well above what the GPU was busy for: Python needs longer to *issue* about a thousand kernels than the
# GPU needs to run them, so the GPU waits for Python. (The issue time is measured while the profiler records, which
# slows Python down: at some contexts it is even longer than the unprofiled loop's wall time. Treat it as an upper
# estimate.) The graph removes the issue cost, and what is left is the GPU's own time. Which kernels grow with the context, and what do they do? (The two loops use different
# caches, a growing one and a pre-allocated one, and different attention kernels; compare numbers within
# a column first.)

# %% [markdown]
# ### 4d · The cache's bytes, measured against the formula
#
# `torch.cuda.memory_allocated()` counts the bytes of every live tensor. Prefill a prompt, throw away
# everything except the cache, and the difference from before is the cache. (On CPU there is no such
# counter; the cell then adds up the tensors of the cache directly.)

# %%
def cache_tensors_bytes(cache):
    return sum(t.numel() * t.element_size() for layer in cache.layers for t in (layer.keys, layer.values))


@torch.no_grad()
def measured_cache_bytes(tokens, batch):
    gc.collect()
    if ON_GPU:
        torch.cuda.empty_cache()
        sync()
        before = torch.cuda.memory_allocated()
    out = model.model(input_ids=prompt_ids(tokens, batch), use_cache=True)
    cache = out.past_key_values
    del out
    if ON_GPU:
        sync()
        delta = torch.cuda.memory_allocated() - before
    else:
        delta = cache_tensors_bytes(cache)
    direct = cache_tensors_bytes(cache)
    del cache
    return delta, direct


rows = []
CASES = [(1, 1), (1, 16), (1, 128), (1, 1024), (1, 4096), (4, 1024), (8, 1024), (1, 8192)]
if SMALL:
    CASES = [(1, 1), (1, 16), (1, 128), (4, 128), (1, 1024)]
print(f"{'batch':>5} {'tokens':>7} {'measured B':>14} {'formula B':>14} {'ratio':>7} {'MHA formula B':>15}")
for batch, T in CASES:
    delta, direct = measured_cache_bytes(T, batch)
    f = kv_bytes(T, batch)
    rows.append({"machine": MACHINE, "batch": batch, "tokens": T, "measured_bytes": delta,
                 "tensor_bytes": direct, "formula_bytes": f, "ratio": round(delta / f, 5),
                 "if_every_head_had_kv_bytes": kv_bytes(T, batch, kv_heads=Q_HEADS)})
    print(f"{batch:5d} {T:7d} {delta:14,} {f:14,} {delta / f:7.4f} {rows[-1]['if_every_head_had_kv_bytes']:15,}")
save_csv("kv-bytes.csv", rows)

# %%
# Growth, one decode step at a time: each step should add exactly one token's worth of bytes.
@torch.no_grad()
def growth_per_step(T=256, steps=6):
    out = model.model(input_ids=prompt_ids(T), use_cache=True)
    cache, nxt = out.past_key_values, last_token(out.last_hidden_state)
    del out
    gc.collect()
    sync()
    prev = torch.cuda.memory_allocated() if ON_GPU else cache_tensors_bytes(cache)
    deltas = []
    for i in range(steps):
        o = model.model(input_ids=nxt[:, None], position_ids=torch.full((1, 1), T + i, device=DEVICE),
                        past_key_values=cache, use_cache=True)
        nxt = last_token(o.last_hidden_state)
        del o
        sync()
        now = torch.cuda.memory_allocated() if ON_GPU else cache_tensors_bytes(cache)
        deltas.append(now - prev)
        prev = now
    return deltas


print("bytes added per decode step:", growth_per_step(), "| formula for one token:", per_token)

# %% [markdown]
# ## 5 · Checkpoint
#
# Your run should show (numbers differ by GPU; the *shapes* must match):
#
# - the no-cache and cache loops write **identical** tokens;
# - **without a cache the time per token grows with the position**; with a cache it stays nearly flat and
#   far lower, and the whole 512-token run is many times faster;
# - **TTFT grows with the prompt**: nearly flat for short prompts (the weight read), then in proportion
#   to the length (compute), and a 4,096-token prompt's first token takes many times a later token;
# - **decode tokens/s is a fraction of the ceiling** `bandwidth / model bytes`: the eager loop is nowhere
#   near it and flat in the context, the CUDA-graph step is much closer and grows with the context, and the
#   kernel and timing counts say where the difference goes (Python issuing ~1,000 kernels per token);
# - **measured cache bytes equal the formula** to within allocator rounding, and `2 x layers x kv_heads x
#   head_dim x bytes` per token for this model is the number from section 2.

# %% [markdown]
# ## 6 · Explore
#
# | Knob | Try | Question |
# | --- | --- | --- |
# | `P0`, `N_NEW` | prompt 32 vs 512, 128 vs 1024 new tokens | At which length does the no-cache step cost twice the cache step? Does the ratio of total times keep growing? |
# | `DTYPE` | `torch.float32` (needs the 0.5 B model on a 12 GB card) | What happens to model bytes, the ceiling and the measured tokens/s? Do all three move by the same factor? |
# | batch in `decode_ms(T, batch=...)` | 1, 2, 4, 8, 16 | The weights are read once per step whatever the batch. What happens to ms per step and to tokens per second? What grows? (Ch 6.2) |
# | `kv_bytes(..., kv_heads=...)` | `KV_HEADS` vs `Q_HEADS` | How many times bigger would the cache be if every query head had its own key/value pair? At which context does that matter on a 12 GB card? |
# | `LENGTHS` | add 24,000 and 32,000 | Where does the TTFT curve stop being a straight line, and why? (attention's `L^2` term) |
# | the prompt text | one token repeated 512 times vs the story | Does TTFT or decode time depend on *what* the tokens are? Why not? |

# %%
print("your predictions:", PREDICT)
cc_ms = statistics.median(cc[1:])
print("measured:")
print(f"  ceiling tokens/s                       {CEIL_BW / MODEL_BYTES:.1f}")
print(f"  positions processed, no cache / cache  {no_cache_positions:,} / {cache_positions:,}")
print(f"  KV bytes per token                     {per_token:,}")
print(f"  decode step at context {P0} + n            {cc_ms:.2f} ms")

# %% [markdown]
# ## 7 · Failure playground
#
# Each cell is a decode loop with one bug. It runs, it prints, it does not crash. For each one: write
# down what you see, what you suspect, which print statement would test the suspicion, and the fix.
# Do not look at the loop of section 3 until you have a hypothesis.

# %% [markdown]
# ### 7a · "The model keeps saying the same thing"
#
# Symptom below. Questions: How many different tokens does the output contain? What does the model
# *see* at each step? Print the cache length before and after each step.

# %%
@torch.no_grad()
def decode_a(ids, n_new):
    P = ids.shape[1]
    out = model.model(input_ids=ids, position_ids=torch.arange(P, device=DEVICE)[None], use_cache=True)
    cache = out.past_key_values
    nxt = last_token(out.last_hidden_state)
    toks = [nxt.item()]
    for i in range(1, n_new):
        step_cache = copy.deepcopy(cache)  # a helper "to be safe"
        o = model.model(input_ids=nxt[:, None], position_ids=torch.full((1, 1), P + i - 1, device=DEVICE),
                        past_key_values=step_cache, use_cache=True)
        nxt = last_token(o.last_hidden_state)
        toks.append(nxt.item())
    return toks


good, _, _ = generate_cache(story_ids, 40)
good_toks = good[0, story_ids.shape[1]:].tolist()
bad_toks = decode_a(story_ids, 40)
print("correct :", repr(tok.decode(good_toks)))
print("buggy   :", repr(tok.decode(bad_toks)))
print("distinct tokens: correct", len(set(good_toks)), "| buggy", len(set(bad_toks)))

# %% [markdown]
# ### 7b · "Same prompt, same weights, different text"
#
# Symptom below. Nothing crashes and the loop is as fast as before. Questions: how long does the
# buggy output agree with the correct one? Compare token by token. Which number in the call encodes
# "where am I in the sequence", and what did the cached keys assume it was?

# %%
@torch.no_grad()
def decode_b(ids, n_new):
    P = ids.shape[1]
    out = model.model(input_ids=ids, position_ids=torch.arange(P, device=DEVICE)[None], use_cache=True)
    cache = out.past_key_values
    nxt = last_token(out.last_hidden_state)
    toks = [nxt.item()]
    for i in range(1, n_new):
        o = model.model(input_ids=nxt[:, None], position_ids=torch.full((1, 1), i - 1, device=DEVICE),
                        past_key_values=cache, use_cache=True)
        nxt = last_token(o.last_hidden_state)
        toks.append(nxt.item())
    return toks


N_B = 60
good, _, _ = generate_cache(story_ids, N_B)
good_toks = good[0, story_ids.shape[1]:].tolist()
bad_toks = decode_b(story_ids, N_B)
first_diff = next((i for i, (x, y) in enumerate(zip(good_toks, bad_toks)) if x != y), None)
same = sum(x == y for x, y in zip(good_toks, bad_toks))
print("correct :", repr(tok.decode(good_toks)))
print("buggy   :", repr(tok.decode(bad_toks)))
print(f"first difference at new token {first_diff}; tokens equal at the same index: {same} of {N_B}")
save_csv("position-bug.csv", [{
    "machine": MACHINE, "model": MODEL_ID, "new_tokens": N_B, "first_difference_at": first_diff,
    "equal_tokens": same, "prompt_tokens": story_ids.shape[1],
}])

# %% [markdown]
# ### 7c · "It fits, so why does it crash?"
#
# **Work out where it breaks before you run anything.** Free memory after the weights are loaded is
# printed below. (1) How many tokens of KV cache fit, per sequence and for a batch of sequences of
# 4,096 tokens? (2) Prefill scoring *every* position (the lazy `model(ids)`) builds a
# `[tokens, vocab]` table of fp16 scores: at what prompt length does that table alone fill the free
# memory? Write both predictions down. Then run the cells and compare.

# %%
if ON_GPU:
    gc.collect()
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    print(f"total {total / 2**30:.2f} GiB | free after loading the weights {free / 2**30:.2f} GiB ({free:,} bytes)")
    print(f"KV cache bytes per token: {per_token:,}")
else:
    print("no GPU: the memory arithmetic below needs one; read the cells and answer the questions")

# %%
def try_alloc_kv(batch, tokens):
    """Allocate the cache's tensors (empty) for `batch` sequences of `tokens` tokens; True if it fits."""
    try:
        bufs = [torch.empty(batch, KV_HEADS, tokens, HEAD_DIM, device=DEVICE, dtype=DTYPE) for _ in range(2 * LAYERS)]
        del bufs
        return True
    except torch.cuda.OutOfMemoryError:
        return False
    finally:
        gc.collect()
        torch.cuda.empty_cache()


if ON_GPU:
    free, _ = torch.cuda.mem_get_info()
    T = 4096
    predicted = free / kv_bytes(T)
    rows = []
    print(f"predicted maximum batch at {T} tokens (cache only): {predicted:.1f}")
    for frac in (0.90, 0.97, 1.03, 1.10):
        b = max(1, int(predicted * frac))
        ok = try_alloc_kv(b, T)
        rows.append({"kind": "kv_cache_batch", "tokens_per_sequence": T, "batch": b, "tokens_total": b * T,
                     "kv_bytes": kv_bytes(T, b), "free_bytes": free, "fits": ok})
        print(f"batch {b:4d} x {T} tokens = {kv_bytes(T, b) / 2**30:6.2f} GiB of cache -> "
              f"{'fits' if ok else 'OutOfMemoryError'}")

# %%
if ON_GPU:
    free, _ = torch.cuda.mem_get_info()
    logits_per_token = VOCAB * ITEM
    print(f"scoring every position: {logits_per_token:,} bytes per token -> table fills free memory at "
          f"~{free / logits_per_token:,.0f} tokens")
    for L in (8192, 16384, 32768):
        gc.collect()
        torch.cuda.empty_cache()
        need = L * logits_per_token
        try:
            with torch.no_grad():
                out = model(input_ids=prompt_ids(L), use_cache=False)
            res = "fits"
            del out
        except torch.cuda.OutOfMemoryError as e:
            res = "OutOfMemoryError"
        rows.append({"kind": "all_position_logits", "tokens_per_sequence": L, "batch": 1, "tokens_total": L,
                     "kv_bytes": need, "free_bytes": free, "fits": res == "fits"})
        print(f"prompt {L:6d}: logits table {need / 2**30:6.2f} GiB -> {res}")
        gc.collect()
        torch.cuda.empty_cache()
    save_csv("oom.csv", rows)
else:
    print("no GPU: skipped")

# %% [markdown]
# Questions: which was closer to your prediction, the cache or the score table? What limits a *single
# user's* context on this model: the cache, or something else? Which one limits a server with 64 users?
# Fix the second crash by changing one argument of the call (hint: look for `logits_to_keep`).

# %% [markdown]
# ## 8 · Versions tested

# %%
print("Python", platform.python_version(), "|", platform.platform())
print("PyTorch", torch.__version__, "| CUDA runtime", torch.version.cuda, "| transformers", transformers.__version__)
print("model", MODEL_ID, "revision", REVISION, "| dtype", str(DTYPE).replace("torch.", ""))
if ON_GPU:
    print("GPU:", torch.cuda.get_device_name(0), "| compute capability", torch.cuda.get_device_capability(0))
    try:
        drv = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip()
        print("NVIDIA driver", drv)
    except Exception:
        pass
