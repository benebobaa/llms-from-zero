# %% [markdown]
# # Lab 6.3 · Quantization and Speculative Decoding
#
# **Goal:** quantize one weight matrix by hand and measure the error; load the serving model in 16, 8 and
# 4 bits and measure weight memory, decode speed and perplexity on a fixed text; write speculative
# decoding by hand with a small draft model and measure its acceptance rate and speed-up; then break
# each of the three ideas once.
#
# **Runs on:** an NVIDIA GPU with at least 12 GB for everything (the book's numbers come from an RTX 3060
# 12 GB); a free 16 GB Kaggle or Colab T4 runs it too, without the 7 B cell (set `LAB_7B=0`) and with CUDA-graph
# speeds that differ. Without a GPU the cells that need one are skipped and the by-hand sections run on the
# CPU with the 0.5 B sibling of the model, a short text and float32. Install: `uv run --with torch
# --with transformers --with bitsandbytes --with accelerate --with pandas --with pyarrow --with matplotlib
# jupyter lab` (the first run downloads about 3 GB of weights, plus 1 GB for the draft model and 15 GB for the
# optional 7 B model; no login needed).
#
# **Versions tested:** printed by the last cell.

# %%
import csv
import gc
import math
import os
import pathlib
import platform
import random
import statistics
import subprocess
import time
import warnings

import torch
import torch.nn.functional as F
import transformers
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

warnings.filterwarnings("ignore")
transformers.logging.set_verbosity_error()
torch.set_grad_enabled(False)  # an inference lab

try:
    import bitsandbytes as bnb
    from transformers import BitsAndBytesConfig
    HAVE_BNB = torch.cuda.is_available()
except Exception as e:  # not installed, or no CUDA build for this machine
    bnb, HAVE_BNB = None, False
    print("bitsandbytes not available:", type(e).__name__)

ON_GPU = torch.cuda.is_available() and os.environ.get("LAB_DEVICE", "cuda") == "cuda"
DEVICE = "cuda" if ON_GPU else "cpu"
FAST = os.environ.get("LAB_FAST", "0") == "1"      # tiny settings: a quick check that every cell runs
RUN_7B = ON_GPU and os.environ.get("LAB_7B", "1") == "1" and not FAST
TINY = (not ON_GPU) or FAST                         # short text, few windows

# The serving model of Vols 6-7 and its 0.5 B sibling (data/models.json), pinned to exact revisions.
SERVING = ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306")
DRAFT = ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775")
BIG = ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28")  # Apache-2.0, 7.6 B parameters
MODEL_ID, REVISION = SERVING if ON_GPU else DRAFT     # without a GPU the 0.5 B model is the subject
DTYPE = torch.float16 if ON_GPU else torch.float32
BW = 336.2e9   # bytes/s: the RTX 3060's measured bandwidth (Ch 4.1); the ceiling arithmetic of this lab uses it
print("PyTorch", torch.__version__, "| transformers", transformers.__version__, "| device:", DEVICE,
      "| tiny" if TINY else "", "| bitsandbytes", getattr(bnb, "__version__", "none"))
print("model:", MODEL_ID, "@", REVISION[:10], "| dtype:", str(DTYPE).replace("torch.", ""))


def sync():
    if ON_GPU:
        torch.cuda.synchronize()


def free():
    gc.collect()
    if ON_GPU:
        torch.cuda.empty_cache()


def out_dir():
    forced = os.environ.get("LAB_OUT_DIR")
    if forced:
        d = pathlib.Path(forced)
        d.mkdir(parents=True, exist_ok=True)
        return d
    for candidate in (pathlib.Path("data"), pathlib.Path("../data")):
        if candidate.is_dir():
            d = candidate / "lab-6-3-quant"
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
# 1. **Bytes.** The serving model has 1,543,714,304 parameters; 233,373,696 of them are the embedding matrix,
#    which the output layer shares. If every *other* weight is stored in 8 bits, then in 4 bits (plus one
#    16-bit scale for each 64 weights), how many bytes is the model? Assume the embedding matrix stays in
#    16 bits (library defaults leave it alone).
# 2. **Ceiling.** At the RTX 3060's 336.2 GB/s, what is the decode ceiling in tokens per second for the 4-bit
#    model? And will the Python loop of Lab 6.1 (about 50 tokens/s in 16 bits) reach it?
# 3. **One outlier.** In a weight matrix where one weight is 50 times larger than the typical one, which is
#    worse in 4 bits: one scale for the whole matrix, or one scale for each group of 128 weights? By how much?
# 4. **Perplexity.** Going from 16 to 8 to 4 bits, perplexity on a fixed text rises by about: under 1 %,
#    about 5 %, about 30 %, or more? (Your answer for each step.)
# 5. **Draft and verify.** A draft model proposes `k = 4` tokens; each is accepted with probability 0.7 (if the
#    ones before it were). How many tokens does one round produce on average? If the draft step costs 0.3 of
#    a target step, and verifying 5 tokens costs one target step, what is the speed-up?
# 6. **Distribution.** In greedy decoding, will speculative decoding write exactly the same tokens as the
#    target model alone? Why, or why not?

# %%
PREDICT = {
    "bytes_8bit": None, "bytes_4bit": None, "ceiling_4bit_tokens_per_s": None,
    "per_tensor_vs_group_with_outlier": None, "ppl_rise_8bit": None, "ppl_rise_4bit": None,
    "tokens_per_round": None, "speedup": None, "greedy_identical": None,
}
print(PREDICT)

# %% [markdown]
# ## 2 · Build: quantize by hand
#
# **The idea.** A weight is a 16-bit float. We want 8 or 4 bits. Pick a *scale* `s` and store the integer
# `q = round(w / s)`; to use the weight, multiply back: `w ≈ q · s`. With a symmetric scheme, `s = max|w| / q_max`
# (`q_max = 127` for int8, `7` for int4), so the biggest weight lands exactly on the top integer.
# An asymmetric scheme also stores a *zero point* `z`, `q = round(w / s) + z`, and uses the whole range
# `[min, max]`; it helps for values that are not centred on 0 (activations after a ReLU, say).
#
# **How many scales.** One scale for the whole matrix (*per-tensor*) is simplest. One per row (*per-channel*)
# or one per `g` consecutive weights (*per-group*, `g` = 128, 64, 32, ...) costs extra storage (one 16-bit
# scale per group: 16/128 = 0.125 bits per weight at `g = 128`) but follows the values more closely.

# %%
def quantize(w, bits=8, group=None, sym=True):
    """Fake-quantize `w` (2-D): round to integers with scales, return (dequantized, q, scale, zero).
    group=None: one scale per tensor; group="row": per row; group=g: one per g consecutive weights in a row."""
    rows, cols = w.shape
    g = rows * cols if group is None else (cols if group == "row" else group)
    if group is None:
        blocks = w.reshape(1, -1)
    else:
        assert cols % g == 0, (cols, g)
        blocks = w.reshape(-1, g)
    if sym:
        qmax = 2 ** (bits - 1) - 1
        scale = blocks.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / qmax
        zero = torch.zeros_like(scale)
        q = torch.clamp(torch.round(blocks / scale), -qmax, qmax)
    else:
        lo, hi = blocks.amin(dim=1, keepdim=True), blocks.amax(dim=1, keepdim=True)
        scale = (hi - lo).clamp_min(1e-12) / (2**bits - 1)
        zero = torch.round(-lo / scale)
        q = torch.clamp(torch.round(blocks / scale) + zero, 0, 2**bits - 1)
    deq = ((q - zero) * scale).reshape(rows, cols)
    return deq, q.to(torch.int32), scale, zero


# A worked example on 8 numbers, the last one an outlier. Two groups of 4.
WORKED = torch.tensor([[0.12, -0.31, 0.05, 0.27, -0.08, 0.19, -0.22, 1.60]])
print("weights      ", [round(v, 3) for v in WORKED[0].tolist()])
for label, bits, group, sym in (("int8 per-tensor", 8, None, True), ("int4 per-tensor", 4, None, True),
                                ("int4 groups of 4", 4, 4, True), ("int4 per-tensor asym", 4, None, False)):
    deq, q, scale, zero = quantize(WORKED, bits, group, sym)
    err = (deq - WORKED).abs()
    print(f"{label:22s} scale {[round(s, 4) for s in scale.flatten().tolist()]} zero {[int(z) for z in zero.flatten().tolist()]}")
    print(f"{'':22s} q      {q.flatten().tolist()}")
    print(f"{'':22s} back   {[round(v, 3) for v in deq[0].tolist()]}  max error {err.max().item():.3f}  "
          f"mean error {err.mean().item():.3f}")

# %% [markdown]
# ### A real weight matrix
#
# We read single tensors straight from the model's `safetensors` file, so the full model is never loaded.
# First a scan of every linear layer: how large is the biggest weight compared with the typical one
# (`max |w| / std`)? That ratio decides how much a single scale wastes.

# %%
WEIGHT_FILE = hf_hub_download(MODEL_ID, "model.safetensors", revision=REVISION)


def linear_names(f):
    return [n for n in f.keys() if n.endswith("_proj.weight")]


rows_scan = []
with safe_open(WEIGHT_FILE, framework="pt") as f:
    names = linear_names(f)
    for n in names[: (24 if FAST else None)]:
        w = f.get_tensor(n).float()
        rows_scan.append({"name": n, "rows": w.shape[0], "cols": w.shape[1], "std": round(w.std().item(), 5),
                          "max_abs": round(w.abs().max().item(), 4),
                          "max_over_std": round((w.abs().max() / w.std()).item(), 1)})
save_csv("weight-scan.csv", rows_scan)
ratios = sorted(r["max_over_std"] for r in rows_scan)
print(f"{len(rows_scan)} linear weight matrices | max/std: min {ratios[0]}, median {ratios[len(ratios) // 2]}, max {ratios[-1]}")
worst = max(rows_scan, key=lambda r: r["max_over_std"])
typical = sorted(rows_scan, key=lambda r: r["max_over_std"])[len(rows_scan) // 2]
print("typical :", typical)
print("largest :", worst)

# %%
def read_weight(name):
    with safe_open(WEIGHT_FILE, framework="pt") as f:
        return f.get_tensor(name).float()


SCHEMES = [(8, None), (8, "row"), (8, 128), (8, 32), (4, None), (4, "row"), (4, 128), (4, 64), (4, 32), (4, 16)]
g = torch.Generator().manual_seed(0)
quant_rows = []
for label, rec in (("typical", typical), ("largest max/std", worst)):
    W = read_weight(rec["name"])
    X = torch.randn(W.shape[1], 64, generator=g)             # 64 random input vectors
    Y = W @ X
    print(f"\n{label}: {rec['name']}  shape {tuple(W.shape)}  max/std {rec['max_over_std']}")
    print(f"{'scheme':16s} {'weight error':>13s} {'output error':>13s} {'bits/weight':>12s}")
    for bits, group in SCHEMES:
        deq, q, scale, zero = quantize(W, bits, group)
        w_err = ((deq - W).norm() / W.norm()).item()
        y_err = ((deq @ X - Y).norm() / Y.norm()).item()
        gsize = W.numel() if group is None else (W.shape[1] if group == "row" else group)
        bpw = bits + 16 / gsize                                # one 16-bit scale per group
        name = f"int{bits} " + ("per-tensor" if group is None else "per-row" if group == "row" else f"group {group}")
        print(f"{name:16s} {100 * w_err:12.2f}% {100 * y_err:12.2f}% {bpw:12.3f}")
        quant_rows.append({"matrix": label, "name": rec["name"], "bits": bits,
                           "group": "tensor" if group is None else group, "weight_error_pct": round(100 * w_err, 3),
                           "output_error_pct": round(100 * y_err, 3), "bits_per_weight": round(bpw, 4),
                           "max_over_std": rec["max_over_std"]})
save_csv("quant-error.csv", quant_rows)

# %% [markdown]
# Questions: how does the error change with the group size, and at what price? Why is the *largest max/std*
# matrix hurt more by one scale for the whole tensor? How many of the 255 int8 levels (or 15 int4 levels) does
# a typical weight of that matrix actually use under per-tensor scaling? (Compute it: count the distinct
# values of `q` that carry 99 % of the weights.)

# %% [markdown]
# ### Which scheme hurts the model? Quantize every linear layer, measure perplexity
#
# Fake quantization: round every linear weight to the grid and put the *dequantized* number back, so the
# model keeps running in 16 bits. It saves no memory and no time. What it shows is the *quality* of the
# scheme alone. Perplexity is `exp(mean negative log-probability of the true next token)` on a fixed text:
# lower is better, and `1` would mean the model is never surprised.
#
# The fixed text is the test split of WikiText-2 (raw), the usual benchmark for this. The model has very
# likely seen Wikipedia text in training, so the absolute number says nothing about new text; the
# *differences* between schemes on the same text are the point.

# %%
WIN = 1024 if not TINY else 256
N_WIN = 64 if not TINY else 4
FALLBACK_TEXT = False
try:
    import pandas as pd
    WT_FILE = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset")
    TEXT = "\n\n".join(pd.read_parquet(WT_FILE)["text"].tolist())
    TEXT_NAME = "WikiText-2 raw, test split (Salesforce/wikitext, snapshot " + WT_FILE.split("snapshots/")[1][:10] + ")"
except Exception as e:
    FALLBACK_TEXT = True
    TEXT = ("Once upon a time, in a small village by the sea, there lived a fisherman named Tomas. Every morning "
            "before the sun came up he pushed his old blue boat into the water and rowed out past the rocks. ") * 200
    TEXT_NAME = "FALLBACK: a short story repeated (WikiText-2 could not be loaded: " + type(e).__name__ + ")"

tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
TEXT_IDS = tok(TEXT, return_tensors="pt").input_ids[0]
USED = TEXT_IDS[: WIN * N_WIN]
print("text:", TEXT_NAME)
print(f"{len(TEXT):,} characters = {len(TEXT.encode()):,} bytes = {len(TEXT_IDS):,} tokens; "
      f"used: {N_WIN} windows of {WIN} tokens = {len(USED):,} tokens")


@torch.no_grad()
def perplexity(mdl, ids=None, window=WIN, n_win=N_WIN, tokenizer=None, device=None):
    """Mean cross-entropy of the true next token over non-overlapping windows. Returns a dict with
    ppl, mean NLL (nats), tokens scored, and (if a tokenizer is given) the bytes of the scored tokens."""
    ids = USED if ids is None else ids
    device = device or next(mdl.parameters()).device
    nll, n, nbytes = 0.0, 0, 0
    for w in range(n_win):
        x = ids[w * window:(w + 1) * window][None].to(device)
        if x.shape[1] < window:
            break
        logits = mdl(input_ids=x).logits[0, :-1].float()
        nll += F.cross_entropy(logits, x[0, 1:], reduction="sum").item()
        n += x.shape[1] - 1
        if tokenizer is not None:
            nbytes += len(tokenizer.decode(x[0, 1:].tolist()).encode())
    return {"ppl": math.exp(nll / n), "nll": nll / n, "tokens": n, "bytes": nbytes, "nll_sum": nll}


def apply_scheme(mdl, bits, group, sym=True):
    """Replace every linear weight by its fake-quantized version, read fresh from the file each time (so
    nothing accumulates). bits=None restores the original weights."""
    params = dict(mdl.named_parameters())
    with safe_open(WEIGHT_FILE, framework="pt") as f:
        for n in linear_names(f):
            w = f.get_tensor(n).float().to(params[n].device)
            if bits is not None:
                w, *_ = quantize(w, bits, group, sym)
            params[n].copy_(w.to(params[n].dtype))


def load_plain():
    return AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=REVISION, dtype=DTYPE).to(DEVICE).eval()


model = load_plain()
SIM = [("16-bit (original)", None, None), ("int8 per-tensor", 8, None), ("int8 group 128", 8, 128),
       ("int4 per-tensor", 4, None), ("int4 per-row", 4, "row"), ("int4 group 128", 4, 128), ("int4 group 32", 4, 32)]
if TINY:
    SIM = [s for s in SIM if s[0] in ("16-bit (original)", "int8 group 128", "int4 per-tensor", "int4 group 128")]
sim_rows, base_ppl = [], None
for label, bits, group in SIM:
    apply_scheme(model, bits, group)
    r = perplexity(model)
    base_ppl = base_ppl or r["ppl"]
    gsize = None if bits is None else (1536 if group == "row" else group)
    sim_rows.append({"scheme": label, "bits": 16 if bits is None else bits,
                     "group": "" if group is None else group, "ppl": round(r["ppl"], 4),
                     "ppl_vs_16bit_pct": round(100 * (r["ppl"] / base_ppl - 1), 2), "tokens": r["tokens"]})
    print(f"{label:20s} perplexity {r['ppl']:10.3f}  ({100 * (r['ppl'] / base_ppl - 1):+8.2f} % vs 16-bit)")
apply_scheme(model, None, None)
save_csv("scheme-perplexity.csv", sim_rows)

# %% [markdown]
# ## 3 · Build: the real thing, 16 vs 8 vs 4 bits
#
# `bitsandbytes` is a library that quantizes a model *as it loads*:
#
# - **8-bit** is LLM.int8() (Dettmers et al.): the weights are stored as int8 with one scale per row; at run
#   time the few input features with huge activations (the outliers, section 5) are multiplied in 16 bits, the
#   rest in int8.
# - **4-bit** is NF4 (the "normal float" of QLoRA): 16 levels placed where normally distributed weights are
#   dense, with one scale per block of 64 weights. Weights are stored two per byte and dequantized to
#   16 bits inside the matrix-vector kernel.
#
# Both leave the embedding matrix (and so the tied output layer) in 16 bits. The loader is a one-line
# change: `quantization_config=BitsAndBytesConfig(...)`. We measure with the same hand loop as Lab 6.1: a
# prefill of 32 tokens, then one token per step with a growing cache, greedy.

# %%
STORY = (
    "Once upon a time, in a small village by the sea, there lived a fisherman named Tomas. "
    "Every morning before the sun came up he pushed his old blue boat into the water and rowed out past "
    "the rocks. The sea was quiet that day, and the gulls followed him all the way to the edge of the bay. "
)
STORY_IDS = tok(STORY, return_tensors="pt").input_ids[0][:32]
print("decode prompt:", len(STORY_IDS), "tokens")
AR = torch.arange(4096, device=DEVICE)


def core_of(m):
    return getattr(m, "model", None) or m.transformer  # Qwen: .model; GPT-2: .transformer


class EagerRunner:
    """The hand loop of Lab 6.1: a growing cache, one Python call per forward pass. `feed(tokens, start)` runs
    the tokens at positions start.. and returns the greedy next token at each position, [1, n]."""

    def __init__(self, mdl):
        self.m, self.core, self.cache = mdl, core_of(mdl), None

    def prefill(self, ids):
        P = ids.shape[1]
        out = self.core(input_ids=ids, position_ids=AR[:P][None], use_cache=True)
        self.cache = out.past_key_values
        return self.m.lm_head(out.last_hidden_state[:, -1]).argmax(-1)

    def feed(self, tok_, start):
        n = tok_.shape[1]
        o = self.core(input_ids=tok_, position_ids=AR[start:start + n][None], past_key_values=self.cache, use_cache=True)
        return self.m.lm_head(o.last_hidden_state).argmax(-1)

    def truncate(self, n):
        cur = self.cache.get_seq_length()
        if n < cur:
            self.cache.crop(n - cur)  # forget everything after the first n positions (transformers 5 counts negatively)


class GraphRunner:
    """The same, replayed from CUDA graphs over a pre-allocated cache: one graph per width (tokens per call).
    The cache never moves. A static cache writes new keys at `cumulative_length` and then advances it, so inside
    the graph we first set that counter from a one-number tensor, `start_s`, which each call fills in. That is
    also how "forgetting" the rejected draft tokens works: the next call simply writes over them."""

    def __init__(self, mdl, max_len):
        from transformers import StaticCache
        self.m, self.core, self.max_len = mdl, core_of(mdl), max_len
        self.cache = StaticCache(config=mdl.config, max_cache_len=max_len)
        self.start_s = torch.zeros((), dtype=torch.long, device=DEVICE)
        self.graphs = {}

    def prefill(self, ids):
        P = ids.shape[1]
        for layer in self.cache.layers:   # a new request starts writing at position 0 again
            layer.cumulative_length.fill_(0)
        out = self.core(input_ids=ids, position_ids=AR[:P][None], cache_position=AR[:P],
                        past_key_values=self.cache, use_cache=True)
        return self.m.lm_head(out.last_hidden_state[:, -1]).argmax(-1)

    def _capture(self, n, start):
        tok_s = torch.zeros(1, n, dtype=torch.long, device=DEVICE)

        def step():
            for layer in self.cache.layers:
                layer.cumulative_length.copy_(self.start_s)
            pos = self.start_s + AR[:n]
            o = self.core(input_ids=tok_s, position_ids=pos[None], cache_position=pos,
                          past_key_values=self.cache, use_cache=True)
            return self.m.lm_head(o.last_hidden_state).argmax(-1)

        self.start_s.fill_(start)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):  # warm-up off the graph: allocations, kernel selection
            for _ in range(3):
                step()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_s = step()
        self.graphs[n] = (graph, tok_s, out_s)

    def feed(self, tok_, start):
        n = tok_.shape[1]
        if n not in self.graphs:
            self._capture(n, start)  # writes scratch values at positions start..start+n-1, overwritten right below
        graph, tok_s, out_s = self.graphs[n]
        tok_s.copy_(tok_)
        self.start_s.fill_(start)
        graph.replay()
        return out_s

    def truncate(self, n):
        pass  # nothing to do: the next call writes from its own `start`


def make_runner(mdl, kind, max_len=4096):
    return GraphRunner(mdl, max_len) if kind == "graph" else EagerRunner(mdl)


@torch.no_grad()
def plain_generate(runner, prompt, n_new):
    """Greedy decoding, one token per call. Returns (tokens, mean ms per token, first two steps left out)."""
    P = prompt.shape[1]
    cur = runner.prefill(prompt)
    out = [cur.item()]
    cur = cur[:, None]
    times = []
    for i in range(1, n_new):
        t0 = time.perf_counter()
        o = runner.feed(cur, P + i - 1)
        out.append(o.item())                      # reading the token waits for the GPU
        times.append((time.perf_counter() - t0) * 1e3)
        cur = o
    return out, statistics.mean(times[2:]) if len(times) > 3 else statistics.mean(times)  # first steps: warm-up, graph capture


# %%
def measure_decode(mdl, kind, n_new=96, repeats=3):
    """Median ms per token of the hand loop (kind='eager') or the graph replay (kind='graph')."""
    prompt = STORY_IDS[None].to(DEVICE)
    best, toks = [], None
    for r in range(repeats + 1):  # the first repeat is a warm-up
        runner = make_runner(mdl, kind, max_len=len(STORY_IDS) + n_new + 8)
        toks, ms = plain_generate(runner, prompt, n_new)
        if r > 0:
            best.append(ms)
        del runner
    return statistics.median(best), toks


TASKS = [  # a quick sanity check, not a benchmark: 14 questions with a checkable answer
    ("What is the capital of Japan? Answer with one word.", "tokyo"),
    ("What is 12 times 12? Answer with just the number.", "144"),
    ("Which planet is known as the Red Planet? One word.", "mars"),
    ("What is the chemical symbol for gold? Answer with just the symbol.", "au"),
    ("How many days are in a leap year? Just the number.", "366"),
    ("Who wrote the play Romeo and Juliet? Give only the name.", "shakespeare"),
    ("What is the opposite of 'cold'? One word.", "hot"),
    ("What is the square root of 81? Just the number.", "9"),
    ("What is the largest ocean on Earth? One or two words.", "pacific"),
    ("What is 15 plus 27? Just the number.", "42"),
    ("What is 347 plus 589? Just the number.", "936"),
    ("What is 23 times 19? Just the number.", "437"),
    ("What is the capital of Australia? One word.", "canberra"),
    ("What is the 10th prime number? Just the number.", "29"),
]


def chat_ids(tokenizer, user, device=None):
    text = tokenizer.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
    return tokenizer(text, return_tensors="pt").input_ids.to(device or DEVICE)


def task_score(mdl, tokenizer):
    ok = 0
    for q, a in TASKS:
        runner = EagerRunner(mdl)
        toks, _ = plain_generate(runner, chat_ids(tokenizer, q), 12)
        ok += a in tokenizer.decode(toks).lower()
    return ok


def load_format(kind, spec=SERVING, compute=torch.float16):
    mid, rev = spec
    if kind == "fp16":
        return AutoModelForCausalLM.from_pretrained(mid, revision=rev, dtype=DTYPE,
                                                    **({"device_map": {"": 0}} if ON_GPU else {})).eval()
    if kind == "int8":
        q = BitsAndBytesConfig(load_in_8bit=True)
    elif kind == "nf4":
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=compute)
    return AutoModelForCausalLM.from_pretrained(mid, revision=rev, dtype=compute, quantization_config=q,
                                                device_map={"": 0}).eval()


def bytes_read_per_token(mdl, alloc):
    """Every weight is read once per token, except the input embedding when it is not tied to the output layer
    (a lookup of one row)."""
    emb = mdl.get_input_embeddings().weight
    return alloc - (0 if mdl.config.tie_word_embeddings else emb.numel() * emb.element_size())


formats, fp16_tokens = [], None
if ON_GPU and HAVE_BNB:
    model = None
    free()
    plan = [("16-bit float", "fp16", SERVING), ("8-bit (LLM.int8)", "int8", SERVING), ("4-bit (NF4)", "nf4", SERVING)]
    for label, kind, spec in plan:
        base = torch.cuda.memory_allocated()
        mdl = load_format(kind, spec)
        sync()
        alloc = torch.cuda.memory_allocated() - base
        row = {"format": label, "model": spec[0], "weight_bytes": alloc, "footprint_bytes": mdl.get_memory_footprint()}
        torch.cuda.reset_peak_memory_stats()
        r = perplexity(mdl)
        row.update(ppl=round(r["ppl"], 4), peak_bytes_eval=torch.cuda.max_memory_allocated() - base, ppl_tokens=r["tokens"])
        row["eager_ms"], toks = measure_decode(mdl, "eager")
        if kind == "fp16":
            fp16_tokens = toks
        row["same_prefix_as_16bit"] = next((i for i, (a, b) in enumerate(zip(toks, fp16_tokens)) if a != b), len(toks))
        try:
            row["graph_ms"], gtoks = measure_decode(mdl, "graph")
            row["graph_same_as_eager"] = gtoks == toks
        except Exception as e:  # an 8-bit layer decides on the fly which columns are outliers: not capturable
            row["graph_ms"], row["graph_same_as_eager"] = "", ""
            print(f"  [{label}] graph decode skipped: {type(e).__name__}: {str(e)[:100]}")
        row["tasks_correct"] = task_score(mdl, tok)
        row["bytes_read_per_token"] = bytes_read_per_token(mdl, alloc)
        row["ceiling_ms"] = round(row["bytes_read_per_token"] / BW * 1e3, 3)
        formats.append(row)
        print(f"{label:18s} weights {alloc / 1e9:6.3f} GB | ppl {row['ppl']:8.3f} | eager {row['eager_ms']:6.2f} ms "
              f"| graph {row['graph_ms'] if row['graph_ms'] == '' else round(row['graph_ms'], 2)} ms "
              f"| ceiling {row['ceiling_ms']:.2f} ms | tasks {row['tasks_correct']}/{len(TASKS)} "
              f"| same tokens as 16-bit for {row['same_prefix_as_16bit']}/96")
        del mdl
        free()
        print(f"  allocated after freeing: {torch.cuda.memory_allocated() / 1e6:.1f} MB")
else:
    print("no GPU or no bitsandbytes: the real 8-bit and 4-bit loads are skipped (section 2's simulation ran)")

# %% [markdown]
# ### The bigger model: what 4 bits buy
#
# Fewer bytes per weight is also a way to run a model that does not fit. `Qwen/Qwen2.5-7B-Instruct`
# (Apache-2.0) has 7,615,616,512 parameters: 15.2 GB in 16 bits, more than the card has. We try it in 16
# bits first (this is expected to fail), then in 4 bits. This cell downloads 15 GB the first time.

# %%
big_rows = []
if RUN_7B and HAVE_BNB:
    free()
    base = torch.cuda.memory_allocated()
    try:
        t = load_format("fp16", BIG)
        res16 = "loaded"
        del t
    except Exception as e:
        res16 = type(e).__name__
        print("7 B in 16 bits:", type(e).__name__, "-", str(e).split("\n")[0][:160])
    free()
    print("allocated after the failed load:", torch.cuda.memory_allocated() / 1e6, "MB")
    mdl = load_format("nf4", BIG)
    sync()
    alloc = torch.cuda.memory_allocated() - base
    big_tok = AutoTokenizer.from_pretrained(BIG[0], revision=BIG[1])
    same_tok = big_tok("Once upon a time, 12345 héllo").input_ids == tok("Once upon a time, 12345 héllo").input_ids
    torch.cuda.reset_peak_memory_stats()
    r = perplexity(mdl)
    compute = "float16"
    if math.isnan(r["ppl"]):  # float16 overflows in some 7 B activations: compute in bfloat16 instead
        del mdl
        free()
        mdl = load_format("nf4", BIG, compute=torch.bfloat16)
        torch.cuda.reset_peak_memory_stats()
        r = perplexity(mdl)
        compute = "bfloat16"
    row = {"format": "7B 4-bit (NF4)", "model": BIG[0], "weight_bytes": alloc, "footprint_bytes": mdl.get_memory_footprint(),
           "ppl": round(r["ppl"], 4), "peak_bytes_eval": torch.cuda.max_memory_allocated() - base, "ppl_tokens": r["tokens"],
           "fp16_load_result": res16, "compute_dtype": compute, "same_tokenizer_as_1p5b": same_tok}
    row["eager_ms"], toks = measure_decode(mdl, "eager")
    row["same_prefix_as_16bit"] = ""
    try:
        row["graph_ms"], _ = measure_decode(mdl, "graph")
    except Exception as e:
        row["graph_ms"] = ""
        print("  graph decode skipped:", type(e).__name__, str(e)[:100])
    row["tasks_correct"] = task_score(mdl, big_tok)
    row["bytes_read_per_token"] = bytes_read_per_token(mdl, alloc)
    row["ceiling_ms"] = round(row["bytes_read_per_token"] / BW * 1e3, 3)
    big_rows.append(row)
    print({k: v for k, v in row.items()})
    del mdl
    free()
formats += big_rows
if formats:
    cols = []
    for r_ in formats:
        for k in r_:
            if k not in cols:
                cols.append(k)
    save_csv("formats.csv", [{k: r_.get(k, "") for k in cols} for r_ in formats])

# %% [markdown]
# Questions: how many bytes did each format save, and is it the 2x and 4x the bit counts suggest (what is left in
# 16 bits)? Which format is closest to its bandwidth ceiling, and which is far from it? Why is the 8-bit model
# *slower* than the 16-bit one? Is the 7 B model in 4 bits better than the 1.5 B in 16 bits on perplexity, and what
# does it cost in bytes?

# %% [markdown]
# ### Why a quantized matrix is not automatically faster: one matrix-vector product
#
# Decode multiplies one vector by each weight matrix: bytes in, one multiply-add per weight. A 4-bit matrix holds a
# quarter of the bytes, but only a kernel that *unpacks the 4-bit numbers while reading them* gets the speed. We
# time one `[8960, 1536]` matrix (a feed-forward layer of this model, 27.5 MB in 16 bits) three ways: 16-bit; our own
# 4-bit (packed two per byte, scale per 128) unpacked to 16 bits in PyTorch and then multiplied; and the
# library's fused 4-bit kernel.

# %%
micro = []
if ON_GPU and HAVE_BNB:
    W16 = read_weight("model.layers.10.mlp.up_proj.weight").to("cuda", torch.float16)
    x16 = torch.randn(1, W16.shape[1], generator=torch.Generator().manual_seed(0)).to("cuda", torch.float16)

    def bench_ms(fn, loops=50, repeats=7):
        fn()
        sync()
        res = []
        for _ in range(repeats):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(loops):
                fn()
            e1.record()
            sync()
            res.append(e0.elapsed_time(e1) / loops)
        return statistics.median(res)

    # our 4-bit: symmetric, groups of 128 along each row, two values per byte
    deq, q, scale, zero = quantize(W16.float(), 4, 128)
    qi = (q.reshape(W16.shape).to(torch.int16) + 8).to(torch.uint8)                    # 1..15
    packed = (qi[:, 0::2] | (qi[:, 1::2] << 4)).contiguous()                           # [rows, cols/2] bytes
    scales = scale.reshape(W16.shape[0], -1).to(torch.float16)                         # [rows, cols/128]

    def unpack(packed, scales):
        lo, hi = (packed & 0xF).to(torch.float16) - 8, (packed >> 4).to(torch.float16) - 8
        w = torch.stack([lo, hi], dim=-1).reshape(packed.shape[0], -1)
        return (w.reshape(w.shape[0], -1, 128) * scales[:, :, None]).reshape(w.shape[0], -1)

    print("own unpack vs the fake-quantized matrix: largest difference",
          f"{(unpack(packed, scales).float() - deq).abs().max().item():.2e}")
    err_own = ((F.linear(x16, unpack(packed, scales)).float() - F.linear(x16, W16).float()).norm()
               / F.linear(x16, W16).float().norm()).item()
    qW, state = bnb.functional.quantize_4bit(W16, blocksize=64, quant_type="nf4")
    y_ref = F.linear(x16, W16)
    y_bnb = bnb.matmul_4bit(x16, qW.t(), state)
    err_bnb = ((y_bnb.float() - y_ref.float()).norm() / y_ref.float().norm()).item()
    stored16 = W16.numel() * 2
    stored_own = packed.numel() + scales.numel() * 2
    stored_bnb = qW.numel() + state.absmax.numel() * 4
    for label, fn, nbytes, err in (
        ("16-bit F.linear", lambda: F.linear(x16, W16), stored16, 0.0),
        ("own 4-bit: unpack to 16-bit, then F.linear", lambda: F.linear(x16, unpack(packed, scales)), stored_own, err_own),
        ("bitsandbytes NF4 fused kernel", lambda: bnb.matmul_4bit(x16, qW.t(), state), stored_bnb, err_bnb),
    ):
        ms = bench_ms(fn)
        micro.append({"method": label, "stored_bytes": nbytes, "ms": round(ms, 4), "effective_GBps": round(nbytes / (ms / 1e3) / 1e9, 1),
                      "output_error_pct": round(100 * err, 3)})
        print(f"{label:44s} stored {nbytes / 1e6:6.2f} MB | {ms * 1e3:7.1f} us | {nbytes / (ms / 1e3) / 1e9:6.1f} GB/s of stored bytes "
              f"| output error {100 * err:.2f} %")
    save_csv("dequant-microbench.csv", micro)
    del W16, x16, packed, scales, qW, state
    free()
else:
    print("needs a GPU and bitsandbytes: skipped")

# %% [markdown]
# ## 4 · Why activations are harder than weights
#
# So far only *weights* were rounded; the numbers flowing between layers (activations) stayed in 16 bits. That is
# **weight-only** quantization, the kind that pays off in decode (bytes of weights dominate). **Weight and
# activation** quantization (W8A8) also does the multiplication in int8, which pays off in prefill (compute-bound),
# but activations have a problem weights do not: a few *channels* are huge, for every token. We record, for every
# linear layer, the largest absolute value per input channel over 512 tokens of text.

# %%
if model is None:
    model = load_plain()
n_tok = 512 if not TINY else 128
x_ids = TEXT_IDS[:n_tok][None].to(DEVICE)
chan_max, captured = {}, {}


def make_hook(name):
    def hook(mod, args):
        x = args[0].detach()
        chan_max[name] = x.abs().amax(dim=tuple(range(x.ndim - 1))).float().cpu()
        if name in WANT:
            captured[name] = x[0].float().cpu()
    return hook


WANT = set()
hooks = [m.register_forward_pre_hook(make_hook(n)) for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and n.endswith("_proj")]
model(input_ids=x_ids)
for h in hooks:
    h.remove()
act_rows = []
for n, cm in chan_max.items():
    med = cm.median().item()
    act_rows.append({"layer": n, "channels": cm.numel(), "max_channel_absmax": round(cm.max().item(), 2),
                     "median_channel_absmax": round(med, 4), "max_over_median": round(cm.max().item() / med, 1),
                     "worst_channel": int(cm.argmax())})
save_csv("activation-outliers.csv", act_rows)
act_rows.sort(key=lambda r: -r["max_over_median"])
print(f"{len(act_rows)} linear layers; largest channel / median channel of the same layer (512 tokens):")
for r in act_rows[:5]:
    print(" ", r)
print("  median layer:", act_rows[len(act_rows) // 2])

# %% [markdown]
# The layers with the largest ratio are where W8A8 hurts. We take the worst one, read its weight, and compare
# four ways to compute `y = x Wᵀ` with int8 numbers against the 16-bit answer: (a) weights int8 per row, activations
# kept in 16 bits (weight-only); (b) activations int8 with *one scale per tensor*; (c) activations int8 with one scale
# per token; (d) LLM.int8()'s decomposition: the input channels whose largest value is above a threshold of 6 are
# multiplied in 16 bits, everything else in int8.

# %%
worst_layer = act_rows[0]["layer"]
WANT.add(worst_layer)
hooks = [m.register_forward_pre_hook(make_hook(n)) for n, m in model.named_modules() if n == worst_layer]
model(input_ids=x_ids)
for h in hooks:
    h.remove()
Xa = captured[worst_layer]                                      # [tokens, in_features] float32
Wl = read_weight(worst_layer + ".weight")                       # [out, in]
Yref = Xa @ Wl.T


def int8_rows(w):                                               # per-row symmetric int8, dequantized
    return quantize(w, 8, "row")[0]


def int8_act(x, per="tensor"):
    if per == "tensor":
        s = x.abs().max() / 127
        return torch.round(x / s).clamp(-127, 127) * s
    s = x.abs().amax(dim=1, keepdim=True) / 127
    return torch.round(x / s).clamp(-127, 127) * s


Wq = int8_rows(Wl)
outlier = Xa.abs().amax(dim=0) > 6.0
y_decomp = int8_act(Xa[:, ~outlier]) @ Wq[:, ~outlier].T + Xa[:, outlier] @ Wl[:, outlier].T
rel = lambda y: 100 * ((y - Yref).norm() / Yref.norm()).item()
w8a8 = [
    {"method": "weights int8 per row, activations 16-bit", "output_error_pct": round(rel(Xa @ Wq.T), 3)},
    {"method": "weights int8 per row, activations int8 per tensor", "output_error_pct": round(rel(int8_act(Xa) @ Wq.T), 3)},
    {"method": "weights int8 per row, activations int8 per token", "output_error_pct": round(rel(int8_act(Xa, 'token') @ Wq.T), 3)},
    {"method": f"LLM.int8 split: {int(outlier.sum())} outlier channels in 16-bit, rest int8", "output_error_pct": round(rel(y_decomp), 3)},
]
print(f"layer {worst_layer}: {Xa.shape[0]} tokens x {Xa.shape[1]} channels; largest |x| {Xa.abs().max():.1f}, "
      f"median channel max {Xa.abs().amax(dim=0).median():.3f}")
for r in w8a8:
    print(f"{r['method']:70s} output error {r['output_error_pct']:8.3f} %")
for r in w8a8:
    r["layer"] = worst_layer
save_csv("w8a8-error.csv", w8a8)
del Xa, Wl, Wq, captured
if ON_GPU:
    model = None
free()

# %% [markdown]
# Questions: which channel is the outlier, and is it the same for every token? Why does *one scale per token*
# not fix it? What does the split of (d) cost in bytes and in speed?

# %% [markdown]
# ## 5 · Build: speculative decoding
#
# **The idea.** Decode reads all the weights to produce *one* token, but Ch 4.1 and Ch 6.1 showed that a pass over
# `k + 1` tokens costs almost the same as a pass over one (the weights are read once either way). So let a cheap
# *draft* model write `k` tokens, then let the big *target* model score all of them in **one** pass and keep the
# longest prefix it agrees with, plus one token of its own:
#
# ```text
# draft:   d1 d2 d3 d4                         (k = 4 cheap steps, one token each)
# target:  [last, d1, d2, d3, d4] in one pass  ->  its own choice at each of the 5 positions
# accept:  d1, d2 match; d3 does not           ->  emit d1, d2 and the target's token at that position
# ```
#
# Every round emits at least one token (the target's own), at most `k + 1`. In **greedy** decoding the emitted
# tokens are exactly the ones the target alone would have written. With sampling, an accept/reject rule keeps
# the *distribution* exact (the next cell checks it). The speed-up depends on the **acceptance rate** `α` (the
# chance a drafted token is accepted) and on the cost ratio `c` of one draft step to one target step:
#
# ```text
# tokens per round    E = (1 - α^(k+1)) / (1 - α)           (if each token is accepted with chance α, independently)
# time per round      k · t_draft + t_verify                 (t_verify ≈ t_target)
# speed-up            S = E · t_target / (k · t_draft + t_verify)  ≈  E / (c · k + 1)
# ```

# %%
def expected_tokens(alpha, k):
    return (k + 1) if alpha >= 1 else (1 - alpha ** (k + 1)) / (1 - alpha)


def predicted_speedup(alpha, k, t_draft, t_target, t_verify=None):
    t_verify = t_target if t_verify is None else t_verify
    return expected_tokens(alpha, k) * t_target / (k * t_draft + t_verify)


print("worked example (your Predict 5): alpha 0.7, k 4 ->", round(expected_tokens(0.7, 4), 3), "tokens per round; c = 0.3 ->",
      round(predicted_speedup(0.7, 4, 0.3, 1.0), 3), "x")

# %% [markdown]
# ### The output distribution is unchanged: the sampling rule, checked
#
# With sampling, the draft draws a token `x ~ q`. The target has its own distribution `p`. Accept `x` with
# probability `min(1, p(x) / q(x))`; if rejected, draw from the *residual* `max(0, p - q)` (renormalised). The
# claim: the result is distributed exactly as `p`, whatever `q` is. Five tokens, 2 million draws:

# %%
p = torch.tensor([0.50, 0.20, 0.15, 0.10, 0.05])
q = torch.tensor([0.20, 0.40, 0.10, 0.25, 0.05])
gen = torch.Generator().manual_seed(0)
N = 2_000_000
x = torch.multinomial(q, N, replacement=True, generator=gen)
accept = torch.rand(N, generator=gen) < torch.minimum(torch.ones(5), p / q)[x]
resid = torch.clamp(p - q, min=0)
resid = resid / resid.sum()
y = torch.where(accept, x, torch.multinomial(resid, N, replacement=True, generator=gen))
emp = torch.bincount(y, minlength=5).float() / N
emp_q = torch.bincount(x, minlength=5).float() / N
alpha_theory = torch.minimum(p, q).sum().item()
exact_rows = [{"token": i, "p_target": p[i].item(), "q_draft": q[i].item(), "empirical_after_rule": round(emp[i].item(), 5),
               "empirical_draft_alone": round(emp_q[i].item(), 5)} for i in range(5)]
save_csv("spec-sampling-exact.csv", exact_rows)
print(f"{'token':>5} {'p (target)':>11} {'q (draft)':>10} {'after the rule':>15} {'draft alone':>12}")
for r in exact_rows:
    print(f"{r['token']:5d} {r['p_target']:11.3f} {r['q_draft']:10.3f} {r['empirical_after_rule']:15.4f} {r['empirical_draft_alone']:12.4f}")
print(f"largest |empirical - p|: {(emp - p).abs().max().item():.5f}  (draft alone: {(emp_q - p).abs().max().item():.5f})")
print(f"acceptance chance sum(min(p, q)) = {alpha_theory:.3f}; measured {accept.float().mean().item():.4f}")

# %% [markdown]
# ### Greedy speculative decoding by hand
#
# State between rounds: both models' caches hold every committed token except the last one (`last`), which is the
# next input. One round:
#
# 1. the draft runs `k` single-token steps from `last`, each taking the previous draft token as input;
# 2. the target runs one pass over `[last, d1 .. dk]` and returns its greedy choice at each of the `k + 1` positions;
# 3. `m` = how many drafted tokens equal the target's choices, in order; emit `d1 .. dm` and the target's token `p_m`;
# 4. both caches forget everything after the committed prefix (the rejected drafts).
#
# We run the loop twice. `eager` is the Python loop of Lab 6.1. `graph` replays CUDA graphs, because (Lab 6.1) the
# eager loop's time is set by Python issuing about 1,200 kernels, not by the GPU, and then a draft step costs as much
# as a target step.

# %%
@torch.no_grad()
def spec_generate(tgt, drf, prompt, n_new, k, drf_prompt=None):
    """Greedy speculative decoding. tgt, drf: runners. Returns (tokens, ms per token after the first, stats)."""
    P = prompt.shape[1]
    first = tgt.prefill(prompt)
    drf.prefill(prompt if drf_prompt is None else drf_prompt)
    out = [first.item()]
    last, n = out[0], P + 1                 # n = committed length; the caches hold n - 1 positions
    drafted = torch.zeros(1, k, dtype=torch.long, device=DEVICE)
    ver = torch.zeros(1, k + 1, dtype=torch.long, device=DEVICE)
    reach = [0] * (k + 1)                   # rounds that accepted at least i drafted tokens
    rounds = 0
    sync()
    t0 = time.perf_counter()
    while len(out) < n_new:
        cur = torch.tensor([[last]], device=DEVICE)
        ver[:, 0:1].copy_(cur)
        for i in range(k):
            o = drf.feed(cur, n - 1 + i)
            drafted[:, i:i + 1].copy_(o)
            cur = o
        ver[:, 1:].copy_(drafted)
        p_l = tgt.feed(ver, n - 1)[0].tolist()   # one read-back per round
        d_l = drafted[0].tolist()
        m = 0
        while m < k and d_l[m] == p_l[m]:
            m += 1
        new = d_l[:m] + [p_l[m]]
        out += new
        last = new[-1]
        for i in range(m + 1):
            reach[i] += 1
        rounds += 1
        tgt.truncate(n + m)                  # keep committed[: n + m]
        if m == k:                           # the draft never read d_k: feed it so the draft cache is complete
            drf.feed(drafted[:, k - 1:k], n + k - 1)
        else:
            drf.truncate(n + m)
        n += m + 1
    sync()
    ms = (time.perf_counter() - t0) * 1e3
    emitted = len(out) - 1
    accepted = emitted - rounds                  # every round emits its accepted drafts plus one token of the target's own
    attempts = accepted + (rounds - reach[k])    # each accepted draft was a successful try; each round that stopped early, one failed try
    stats = {"rounds": rounds, "emitted": emitted, "tokens_per_round": emitted / rounds,
             "accept_rate": accepted / attempts,             # alpha: chance a drafted token is accepted, given the ones before it were
             "accepted_share": accepted / (rounds * k),      # drafted tokens that were accepted, over all drafted tokens
             "reach": reach}
    return out[:n_new], ms / emitted, stats


# %%
PROMPTS = [  # varied work; each answer is long enough that no run ends early
    "Explain in about 150 words why the sky is blue.",
    "Write a Python function that returns the n-th Fibonacci number, with a docstring and two examples.",
    "List twelve fruits, one per line, with a short description of each.",
    "Tell me a story of about 150 words about a fisherman who finds a glowing pearl.",
    "Translate into French, then explain each word choice: 'The library opens at nine and closes at five.'",
    "What is 17 times 23? Show every step of the long multiplication in detail.",
]
N_NEW = 128 if not FAST else 48
KS = [1, 2, 3, 4, 6, 8] if not FAST else [2, 4]
if FAST:
    PROMPTS = PROMPTS[:2]

spec_rows, reach_rows = [], []
draft_model = tgt_model = None
verify_rows = []
if ON_GPU:
    tgt_model = load_plain()
    draft_model = AutoModelForCausalLM.from_pretrained(DRAFT[0], revision=DRAFT[1], dtype=DTYPE).to(DEVICE).eval()
    print("target", sum(p_.numel() for p_ in tgt_model.parameters()), "parameters; draft",
          sum(p_.numel() for p_ in draft_model.parameters()), "parameters; same vocabulary:",
          tgt_model.config.vocab_size == draft_model.config.vocab_size)
    pids = [chat_ids(tok, p_) for p_ in PROMPTS]

    # (a) what one forward pass costs against the number of tokens in it (graph replay, context about 200)
    def verify_cost(mdl, label):
        gr = GraphRunner(mdl, 512)
        gr.prefill(TEXT_IDS[:200][None].to(DEVICE))
        for n_tok_ in ([1, 2, 3, 5, 9, 17, 33, 65, 129] if not FAST else [1, 5, 9]):
            tk = TEXT_IDS[200:200 + n_tok_][None].to(DEVICE)
            gr.feed(tk, 200)
            sync()
            ts = []
            for _ in range(30):
                t0 = time.perf_counter()
                gr.feed(tk, 200)
                sync()
                ts.append((time.perf_counter() - t0) * 1e3)
            verify_rows.append({"model": label, "tokens_in_pass": n_tok_, "ms": round(statistics.median(ts), 3)})
            print(f"{label:22s} one pass over {n_tok_:4d} tokens: {verify_rows[-1]['ms']:7.3f} ms")
        del gr
        free()

    verify_cost(tgt_model, "1.5B 16-bit")
    if HAVE_BNB:
        q4 = load_format("nf4")
        verify_cost(q4, "1.5B 4-bit (NF4)")
        del q4
        free()
    save_csv("verify-cost.csv", verify_rows)

# %%
diff_cases = {}


def step_cost(mdl, kind):
    """Median over 3 runs of the mean ms per plain decode step (48 tokens)."""
    return statistics.median(plain_generate(make_runner(mdl, kind, 1024), pids[0], 48)[1] for _ in range(3))


def run_grid(tgt, label, kinds, ks, prompt_ids_):
    """Speculative decoding of every prompt at every k against plain decoding of the same target."""
    for kind in kinds:
        t_t, t_d = step_cost(tgt, kind), step_cost(draft_model, kind)
        print(f"[{label}] {kind:6s}: one target step {t_t:.2f} ms | one draft step {t_d:.2f} ms | c = {t_d / t_t:.2f}")
        t_r, d_r = make_runner(tgt, kind, 1024), make_runner(draft_model, kind, 1024)  # graphs are captured once and reused
        for k in ks:
            spec_generate(t_r, d_r, pids[0], 24, k)             # warm-up: captures the graphs of this k
        for pi in prompt_ids_:
            plain_toks, plain_ms = plain_generate(t_r, pids[pi], N_NEW)
            for k in ks:
                toks, ms, st = spec_generate(t_r, d_r, pids[pi], N_NEW, k)
                t_v = next((v["ms"] for v in verify_rows if v["model"] == label and v["tokens_in_pass"] == k + 1), t_t) if kind == "graph" else t_t
                row = {"target": label, "mode": kind, "prompt": pi, "k": k, "alpha": round(st["accept_rate"], 4),
                       "accepted_share": round(st["accepted_share"], 4), "tokens_per_round": round(st["tokens_per_round"], 3),
                       "predicted_tokens_per_round": round(expected_tokens(st["accept_rate"], k), 3), "rounds": st["rounds"],
                       "plain_ms_per_token": round(plain_ms, 3), "spec_ms_per_token": round(ms, 3),
                       "speedup": round(plain_ms / ms, 3),
                       "predicted_speedup": round(predicted_speedup(st["accept_rate"], k, t_d, t_t, t_v), 3),
                       "identical_to_plain": toks == plain_toks,
                       "first_difference": next((i for i, (a_, b_) in enumerate(zip(toks, plain_toks)) if a_ != b_), -1)}
                spec_rows.append(row)
                if not row["identical_to_plain"]:
                    diff_cases[(label, kind, pi, k)] = (toks, plain_toks)
                reach_rows.extend({"target": label, "mode": kind, "prompt": pi, "k": k, "i": i, "rounds_reaching": v}
                                  for i, v in enumerate(st["reach"]))
                print(f"  {kind:6s} prompt {pi} k {k}: alpha {row['alpha']:.2f} | {row['tokens_per_round']:.2f} tok/round "
                      f"(formula {row['predicted_tokens_per_round']:.2f}) | plain {plain_ms:.2f} vs spec {ms:.2f} ms/token = "
                      f"{row['speedup']:.2f}x (formula {row['predicted_speedup']:.2f}x) | identical {row['identical_to_plain']}")
        del t_r, d_r
        free()


if ON_GPU:
    run_grid(tgt_model, "1.5B 16-bit", ("eager", "graph"), KS, range(len(pids)))
    if HAVE_BNB and not FAST:
        q4 = load_format("nf4")
        run_grid(q4, "1.5B 4-bit (NF4)", ("graph",), [2, 4], range(len(pids)))
        del q4
        free()
    save_csv("spec-decode.csv", spec_rows)
    save_csv("acceptance-by-position.csv", reach_rows)
else:
    print("needs a GPU (and a draft model smaller than the target): skipped")

# %% [markdown]
# Questions: for which prompts is the acceptance rate high, and why would it be? Does a larger `k` always help? In
# which mode does speculative decoding win, and why is the eager mode different? Compare the *predicted* tokens per
# round and speed-up (formula with your measured `α` and `c`) with the measured ones: which of the two predictions is
# closer, and what does the formula leave out? With a 4-bit target, what does the table of one-pass costs (above) say
# about the verify pass?

# %% [markdown]
# ### Is the output really the same?
#
# In exact arithmetic, greedy speculative decoding writes the target's tokens. On a GPU in 16 bits, a pass over
# `k + 1` tokens and a pass over one token use different kernels and add numbers in a different order, so the two
# can disagree when the target's top two scores are almost equal. For every run that did not match, we look at the
# token where it first differed and ask the 16-bit target for its two scores there.

# %%
if ON_GPU:
    diff_rows = []
    print(f"{sum(1 for r in spec_rows if not r['identical_to_plain'])} of {len(spec_rows)} runs differ from plain decoding")
    for (label, kind, pi, k), (toks, plain_toks) in diff_cases.items():
        if label != "1.5B 16-bit":
            continue
        j = next(i for i, (a_, b_) in enumerate(zip(toks, plain_toks)) if a_ != b_)
        ctx = torch.cat([pids[pi][0], torch.tensor(plain_toks[:j], dtype=torch.long, device=DEVICE)])[None]
        logits = tgt_model(input_ids=ctx).logits[0, -1].float()
        top2 = logits.topk(2).values
        diff_rows.append({"mode": kind, "prompt": pi, "k": k, "first_difference": j, "plain_token": plain_toks[j],
                          "spec_token": toks[j], "logit_plain_token": round(logits[plain_toks[j]].item(), 3),
                          "logit_spec_token": round(logits[toks[j]].item(), 3), "top1_minus_top2": round((top2[0] - top2[1]).item(), 3)})
        print(diff_rows[-1])
    if diff_rows:
        save_csv("spec-differences.csv", diff_rows)
    print()
    print(f"{'target':17s} {'mode':6s} {'k':>2s} {'alpha':>6s} | tokens per round: {'formula':>7s} {'measured':>8s} | speed-up: {'formula':>7s} {'measured':>8s}")
    for label in dict.fromkeys(r["target"] for r in spec_rows):
        for kind in dict.fromkeys(r["mode"] for r in spec_rows if r["target"] == label):
            for k in sorted({r["k"] for r in spec_rows if r["target"] == label and r["mode"] == kind}):
                rs = [r for r in spec_rows if r["target"] == label and r["mode"] == kind and r["k"] == k]
                m = lambda key: statistics.mean(r[key] for r in rs)
                print(f"{label:17s} {kind:6s} {k:2d} {m('alpha'):6.3f} | {'':17s}{m('predicted_tokens_per_round'):7.2f} {m('tokens_per_round'):8.2f} "
                      f"| {'':9s}{m('predicted_speedup'):7.2f}x {m('speedup'):7.2f}x")

# %% [markdown]
# ### The library path
#
# `transformers` has this built in: pass `assistant_model=` to `generate()`. It uses the same growing-cache eager
# loop as our `eager` mode, so it is the fair comparison for it.

# %%
if ON_GPU:
    lib_rows = []
    pid = pids[0]
    kw = dict(max_new_tokens=N_NEW, min_new_tokens=N_NEW, do_sample=False, pad_token_id=tok.eos_token_id)
    draft_model.generation_config.num_assistant_tokens = 4
    draft_model.generation_config.num_assistant_tokens_schedule = "constant"
    for rep in range(2):
        sync()
        t0 = time.perf_counter()
        a = tgt_model.generate(input_ids=pid, **kw)
        sync()
        t_plain = time.perf_counter() - t0
        t0 = time.perf_counter()
        b = tgt_model.generate(input_ids=pid, assistant_model=draft_model, **kw)
        sync()
        t_spec = time.perf_counter() - t0
    same = torch.equal(a, b)
    lib_rows.append({"path": "transformers generate(assistant_model=...), k=4, prompt 0, greedy",
                     "plain_s": round(t_plain, 3), "assisted_s": round(t_spec, 3), "speedup": round(t_plain / t_spec, 3),
                     "identical_tokens": same, "new_tokens": N_NEW})
    print(lib_rows[-1])
    save_csv("spec-library.csv", lib_rows)

# %% [markdown]
# ## 6 · Explore
#
# | Knob | Try | Question |
# | --- | --- | --- |
# | Group size in section 2 | 256, 16, 8 | Where does the extra storage for scales start to cost more than the error it removes? |
# | Bits | int3, int2 (change `quantize` bits) | At which bit width does the perplexity of section 2's simulation leave the "usable" range? |
# | Symmetric vs asymmetric | `sym=False` in `apply_scheme` | Which weights gain from a zero point, and why do few of them? |
# | Text for perplexity | a different text; window 256 vs 2048 | Which numbers stay comparable between formats and which do not? |
# | Number of draft tokens `k` | 1 to 16 | Where does the measured speed-up peak, and does the formula predict where? |
# | Prompt type | code, a list, free story, arithmetic | Which text gets the highest acceptance, and what does that say about when a draft model is a good idea? |
# | Draft quantized | load the draft in NF4 | Does a 4-bit draft keep its acceptance rate? What does it cost in speed? |
# | Sampling | write the accept/reject rule into `spec_generate` | Does the acceptance rate rise or fall against greedy, and is the first token still the target's? |

# %% [markdown]
# ## 7 · Failure playground
#
# Three pre-broken cells. For each: read the symptom, write down what you think is wrong and how you would prove
# it, then fix it. The questions are under each cell; the answers are in the Instructor Companion.

# %% [markdown]
# ### 7a · One scale for the whole tensor
#
# A teammate quantizes a feed-forward weight matrix of the model to 4 bits with a single scale for the whole matrix
# (nothing else is changed) and reports: "the layer's output is nearly all zeros".

# %%
Wb = read_weight(typical["name"])
Wb[17, 5] = 40 * Wb.std()                        # one weight, 40 standard deviations out (the real largest max/std is in section 2)
Xb = torch.randn(Wb.shape[1], 64, generator=torch.Generator().manual_seed(1))
deq_b, q_b, scale_b, _ = quantize(Wb, 4)
print("matrix", tuple(Wb.shape), "| largest |w| / std =", round((Wb.abs().max() / Wb.std()).item(), 1))
print("output error:", f"{100 * ((deq_b @ Xb - Wb @ Xb).norm() / (Wb @ Xb).norm()).item():.1f} %")
print("share of weights stored as the integer 0:", f"{100 * (q_b == 0).float().mean().item():.2f} %")
print("scale:", f"{scale_b.item():.5f}", "| std of the weights:", f"{Wb.std().item():.5f}")

# %% [markdown]
# Questions: what is the step size of the 4-bit grid compared with the typical weight, and what does rounding do to
# every weight smaller than half a step? Why is one weight enough to do this? Which quantity of the scan in section 2
# warns you before you quantize? Fix it without changing the number of bits, and say what it costs.

# %% [markdown]
# ### 7b · Perplexities that cannot be compared
#
# Two reports land on your desk. (1) "GPT-2 (124 M) has perplexity X and Qwen2.5-0.5B has perplexity Y on WikiText-2,
# so Qwen is Z times better." (2) "Model B has perplexity 23.7, model A has 16.2: B is 46 % worse." Run the cell that
# reproduces the numbers, and read the columns of the table before you believe either report.

# %%
def sub_model(spec, dtype=None):
    return AutoModelForCausalLM.from_pretrained(spec[0], revision=spec[1] if len(spec) > 1 else None,
                                                dtype=dtype or DTYPE).to(DEVICE).eval()


cmp_rows = []
free()
q05 = model if not ON_GPU else sub_model(DRAFT)
tok05 = AutoTokenizer.from_pretrained(DRAFT[0], revision=DRAFT[1])
gpt2_tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
gpt2 = sub_model(("openai-community/gpt2", None), dtype=torch.float32 if not ON_GPU else DTYPE)
g_ids = gpt2_tok(TEXT, return_tensors="pt").input_ids[0]
for name, mdl, tk, ids in (("GPT-2 124M", gpt2, gpt2_tok, g_ids), ("Qwen2.5-0.5B", q05, tok05, TEXT_IDS)):
    r = perplexity(mdl, ids, window=WIN, n_win=N_WIN, tokenizer=tk)
    cmp_rows.append({"comparison": "different models, same text", "model": name, "window": WIN, "tokens": r["tokens"],
                     "bytes": r["bytes"], "ppl": round(r["ppl"], 3), "bits_per_byte": round(r["nll_sum"] / r["bytes"] / math.log(2), 4)})
for w_ in ((256, 1024) if not TINY else (64, 256)):  # the same model at two window sizes
    r = perplexity(q05, TEXT_IDS, window=w_, n_win=max(1, (WIN * N_WIN) // w_), tokenizer=tok05)
    cmp_rows.append({"comparison": "same model, different window", "model": "Qwen2.5-0.5B", "window": w_, "tokens": r["tokens"],
                     "bytes": r["bytes"], "ppl": round(r["ppl"], 3), "bits_per_byte": round(r["nll_sum"] / r["bytes"] / math.log(2), 4)})
print(f"the whole text: {len(TEXT_IDS):,} Qwen tokens, {len(g_ids):,} GPT-2 tokens, {len(TEXT.encode()):,} bytes")
print(f"{'comparison':32s} {'model':14s} {'window':>6s} {'tokens':>8s} {'bytes':>8s} {'ppl':>9s} {'bits/byte':>10s}")
for r in cmp_rows:
    print(f"{r['comparison']:32s} {r['model']:14s} {r['window']:6d} {r['tokens']:8d} {r['bytes']:8d} {r['ppl']:9.3f} {r['bits_per_byte']:10.4f}")
save_csv("ppl-comparability.csv", cmp_rows)
del gpt2
if ON_GPU:
    del q05
free()

# %% [markdown]
# Questions: perplexity is `exp` of the loss *per token*. What is a token for GPT-2, and what is one for Qwen, and
# how many of each does the same text have (the notebook printed the counts in section 2)? So what exactly does a
# ratio of the two perplexities compare? What would you report instead (the table has a column that does not depend
# on the tokenizer), and what must you hold fixed when you compare a 16-bit and a 4-bit model of the *same*
# family? Which of the two reports (1) and (2) can you trust, and under what conditions?

# %% [markdown]
# ### 7c · A draft that does not speak the target's language
#
# A teammate wants a faster 1.5 B model and has a 124 M GPT-2 lying around, which is certainly cheap. They plug it
# in as the draft. First the crash they saw (run on the CPU, where an error is an error and not a corrupted GPU),
# then the "fix" they shipped.

# %%
gpt2_cpu = AutoModelForCausalLM.from_pretrained("openai-community/gpt2", dtype=torch.float32).eval()
qwen_ids = chat_ids(tok, PROMPTS[0], "cpu")
print("largest token id the target's tokenizer produced for the prompt:", int(qwen_ids.max()),
      "| GPT-2 vocabulary size:", gpt2_cpu.config.vocab_size)
try:
    gpt2_cpu(input_ids=qwen_ids)
except Exception as e:
    print("crash:", type(e).__name__, "-", str(e)[:100])
del gpt2_cpu
free()


class ClampedRunner:
    """The 'fix': squeeze every id into the draft's vocabulary so that nothing is out of range."""

    def __init__(self, inner, vocab):
        self.inner, self.vocab = inner, vocab

    def prefill(self, ids):
        return self.inner.prefill(ids.clamp(max=self.vocab - 1))

    def feed(self, tok_, start):
        return self.inner.feed(tok_.clamp(max=self.vocab - 1), start)

    def truncate(self, n):
        self.inner.truncate(n)


# %%
if ON_GPU:
    bad = sub_model(("openai-community/gpt2", None))
    rows7c = []
    t_r = make_runner(tgt_model, "eager", 1024)
    d_r = ClampedRunner(make_runner(bad, "eager", 1024), bad.config.vocab_size)
    toks, ms, st = spec_generate(t_r, d_r, pids[0], 64, 4)
    _, plain_ms = plain_generate(make_runner(tgt_model, "eager", 1024), pids[0], 64)
    rows7c.append({"draft": "GPT-2 124M, ids clamped to its vocabulary", "k": 4, "alpha": round(st["accept_rate"], 4),
                   "tokens_per_round": round(st["tokens_per_round"], 3), "plain_ms_per_token": round(plain_ms, 3),
                   "spec_ms_per_token": round(ms, 3), "speedup": round(plain_ms / ms, 3)})
    print(rows7c[-1])
    print("the same words, two tokenizers:", gpt2_tok.tokenize("Explain why")[:6], "vs", tok.tokenize("Explain why")[:6])
    try:
        tgt_model.generate(input_ids=pids[0], assistant_model=bad, max_new_tokens=8, do_sample=False)
        print("library: generate(assistant_model=GPT-2) ran without an error")
    except Exception as e:
        print("library:", type(e).__name__, "-", str(e).split(chr(10))[0][:200])
    save_csv("spec-failure.csv", rows7c)
    del bad
    free()
else:
    print("needs a GPU: skipped")

# %% [markdown]
# Questions: why did the first call crash, and why does the second not? What is the acceptance rate, and what does it
# tell you about how the target judges the draft's tokens? Without any crash, how would you notice this in
# production (which two numbers)? What property must a draft and a target share, and what does the library line above
# say about it?

# %% [markdown]
# ## 8 · Where the time went (profiler)
#
# This section runs last on purpose: after the profiler has run once, every later call in the process is slower
# (Lab 6.1). We profile one decode step of each format: how many kernels it launches, how long the GPU is busy, and how
# long Python needs to issue them. The issue time is measured while the profiler records every operation, which slows
# Python down (about 1.4 times in the book's run): compare it between formats, and compare it with the unprofiled loop
# time of section 5 before you call it "the loop's time".

# %%
@torch.no_grad()
def profile_step(mdl, ctx=32):
    from torch.profiler import ProfilerActivity, profile
    runner = EagerRunner(mdl)
    prompt = TEXT_IDS[:ctx][None].to(DEVICE)
    cur = runner.prefill(prompt)[:, None]
    pos = [ctx]

    def step():
        o = runner.feed(cur, pos[0])
        pos[0] += 1
        return o

    step(); step(); sync()
    t0 = time.perf_counter()
    step()
    issue_ms = (time.perf_counter() - t0) * 1e3
    sync()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        step()
        sync()
    total, n, by = 0.0, 0, {}
    for e in prof.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            us = e.device_time if hasattr(e, "device_time") else e.cuda_time
            total += us
            n += 1
            d = by.setdefault(e.name, [0.0, 0])
            d[0] += us
            d[1] += 1
    top = sorted(((k_, v[0] / 1e3, v[1]) for k_, v in by.items()), key=lambda x: -x[1])[:3]
    return n, total / 1e3, issue_ms, top


prof_rows = []
if ON_GPU and HAVE_BNB:
    del tgt_model, draft_model
    free()
    for label, kind in (("16-bit float", "fp16"), ("8-bit (LLM.int8)", "int8"), ("4-bit (NF4)", "nf4")):
        mdl = load_format(kind)
        profile_step(mdl)  # warm-up
        n, busy, issue, top = profile_step(mdl)
        prof_rows.append({"format": label, "kernels": n, "gpu_busy_ms": round(busy, 3), "python_issue_ms": round(issue, 3),
                          "top_kernel": top[0][0][:60], "top_kernel_ms": round(top[0][1], 3), "top_kernel_launches": top[0][2]})
        print(f"{label:18s} {n:5d} kernels | GPU busy {busy:6.2f} ms | Python issue {issue:6.2f} ms | top: {top[0][0][:50]} {top[0][1]:.2f} ms x{top[0][2]}")
        del mdl
        free()
    save_csv("decode-profile.csv", prof_rows)

# %% [markdown]
# ## 9 · Versions tested

# %%
print("Python", platform.python_version(), "|", platform.platform())
print("PyTorch", torch.__version__, "| CUDA runtime", torch.version.cuda, "| transformers", transformers.__version__,
      "| bitsandbytes", getattr(bnb, "__version__", "none"))
print("models:", SERVING[0], SERVING[1], "|", DRAFT[0], DRAFT[1], "|", BIG[0], BIG[1])
print("text:", TEXT_NAME, "| scored tokens per format:", len(USED) - N_WIN, f"({N_WIN} windows of {WIN})")
if ON_GPU:
    print("GPU:", torch.cuda.get_device_name(0), "| compute capability", torch.cuda.get_device_capability(0))
    try:
        drv = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip()
        print("NVIDIA driver", drv)
    except Exception:
        pass
