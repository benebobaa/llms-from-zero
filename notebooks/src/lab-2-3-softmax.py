# %% [markdown]
# # Lab 2.3 · Softmax, Cross-Entropy and Sampling
#
# **Goal:** build numerically stable softmax, log-softmax and cross-entropy by hand in PyTorch and
# check them against `F.cross_entropy`; verify temperature, top-k, top-p and seeded CDF sampling
# on the five-token example; measure repeated 4-grams in 200-token outputs of GPT-2 small; and
# break the pipeline three ways (`float16` overflow to `NaN`, silent double softmax stalling near
# `9.825`, and greedy repetition loops next to high-temperature word salad).
#
# **Runs on:** any laptop, CPU only (about 2–3 minutes; faster on a GPU); also Kaggle or Colab.
# Run locally with `uv run --with torch --with transformers --with tiktoken --with matplotlib jupyter lab`.
# The notebook downloads GPT-2 small (`gpt2`, 124M parameters, ~548 MB) from Hugging Face once and caches it.
#
# **Versions tested:** printed by the last cell.

# %%
import csv
import math
import pathlib
import platform
import time

import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
print(
    "PyTorch", torch.__version__,
    "| transformers", transformers.__version__,
    "| tiktoken", tiktoken.__version__,
)


def out_dir():
    for candidate in (pathlib.Path("data"), pathlib.Path("../data")):
        if candidate.is_dir():
            d = candidate / "lab-2-3-softmax"
            d.mkdir(parents=True, exist_ok=True)
            return d
    return pathlib.Path(".")


def save_csv(name, fieldnames, rows):
    path = out_dir() / name
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("saved", path)

# %% [markdown]
# ## 1 · Predict first
#
# Write down your answers before running anything.
#
# 1. A freshly initialised GPT-2-sized model (`V = 50,257`) outputs logits near zero, giving roughly
#    `1 / V` probability to every token. What should its step-zero cross-entropy loss (`−log(1/V)`)
#    and perplexity (`e^loss`) be?
# 2. If you add `+10` to every logit in `[4.0, 2.5, 2.0, 1.0, −1.0]`, how do the softmax
#    probabilities change?
# 3. In `float16`, the largest finite number is `65,504` (`log 65,504 ≈ 11.09`). What will naive
#    `e^z / sum(e^z)` return on `[12, 14, 11]` in `float16`?
# 4. Suppose a bug calls `F.softmax` on logits before passing them to `F.cross_entropy` (which
#    applies `log_softmax` again) with `V = 50,257`. Even if the first softmax puts `1.0` on the
#    true token and `0.0` on every other token, what is the lowest loss the double softmax can reach?
# 5. When GPT-2 small generates 200 tokens from the same prompt, will greedy decoding (`T = 0`) or
#    sampling (`T = 1.0`, or `T = 0.7` with `top-p = 0.9`) produce a higher share of repeated
#    4-grams? What do you expect to see at `T = 2.0` with no filter?

# %% [markdown]
# ## 2 · Build: stable softmax, log-softmax, and cross-entropy by hand
#
# First we write naive softmax, max-subtracted softmax, log-softmax (via log-sum-exp), and
# cross-entropy by hand, check them on the chapter's five-token example, and compare against
# PyTorch's `F.softmax`, `F.log_softmax`, and `F.cross_entropy`.

# %%
TOKENS = ['" time"', '" day"', '" sunny"', '" little"', '" banana"']
z5 = torch.tensor([4.0, 2.5, 2.0, 1.0, -1.0], dtype=torch.float64)


def softmax_naive(z, dim=-1):
    ez = torch.exp(z)
    return ez / ez.sum(dim=dim, keepdim=True)


def softmax_stable(z, dim=-1):
    m = z.max(dim=dim, keepdim=True).values
    ez = torch.exp(z - m)
    return ez / ez.sum(dim=dim, keepdim=True)


def log_softmax_stable(z, dim=-1):
    m = z.max(dim=dim, keepdim=True).values
    shifted = z - m
    return shifted - torch.log(torch.exp(shifted).sum(dim=dim, keepdim=True))


def cross_entropy_hand(logits, targets):
    """Mean negative log-likelihood over [N, V] raw logits and [N] integer targets."""
    log_p = log_softmax_stable(logits, dim=-1)
    rows = torch.arange(logits.shape[0], device=logits.device)
    return -log_p[rows, targets].mean()


ez5 = torch.exp(z5)
p5 = softmax_stable(z5)
print("Five-token example:")
print(f"{'Token':12s} {'logit z':>8s} {'e^z':>10s} {'p':>10s} {'loss -log p':>13s} {'ppl e^loss':>11s}")
for tok, zi, ezi, pi in zip(TOKENS, z5, ez5, p5):
    loss_i = -math.log(float(pi))
    print(f"{tok:12s} {float(zi):+8.1f} {float(ezi):10.3f} {float(pi):10.4f} {loss_i:13.3f} {math.exp(loss_i):11.2f}")
print(f"sum(e^z) = {float(ez5.sum()):.3f}   sum(p) = {float(p5.sum()):.4f}")
print(f"ratio p(time)/p(day) = {float(p5[0] / p5[1]):.2f}   e^1.5 = {math.exp(1.5):.2f}")

# Shift invariance: add +10 to every logit
p5_shifted = softmax_stable(z5 + 10.0)
print(f"shift invariance max |softmax(z+10) - softmax(z)| = {float((p5_shifted - p5).abs().max()):.2e}")

# Two-class softmax == sigmoid
two_class = softmax_stable(torch.tensor([2.0, 0.0], dtype=torch.float64))
sig2 = 1.0 / (1.0 + math.exp(-2.0))
print(f"softmax([2, 0]) = {[round(float(x), 4) for x in two_class]}   sigmoid(2) = {sig2:.4f}")

# %% [markdown]
# Next we check the gradient `∇_z loss = p − onehot(y)` when the true next token is `" day"`
# (index 1), compare our hand-written functions against PyTorch on a GPT-2-sized batch
# (`V = 50,257`), and run the **step-zero check**.

# %%
# Gradient check on the five-token example with true token = " day" (index 1)
z_grad = z5.clone().detach().requires_grad_(True)
loss_day = cross_entropy_hand(z_grad.unsqueeze(0), torch.tensor([1]))
loss_day.backward()
onehot_day = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
expected_grad = p5 - onehot_day
print("Gradient for true token = ' day' (index 1):")
for tok, g_auto, g_formula in zip(TOKENS, z_grad.grad, expected_grad):
    print(f"  {tok:12s}  autograd {float(g_auto):+.4f}   p - onehot {float(g_formula):+.4f}")
print(f"sum of gradients = {float(z_grad.grad.sum()):+.2e}   max diff = {float((z_grad.grad - expected_grad).abs().max()):.2e}")

# Compare against PyTorch on a GPT-2-sized batch [64, 50257]
V = 50257
torch.manual_seed(0)
batch_logits = torch.randn(64, V, dtype=torch.float32) * 3.0
batch_targets = torch.randint(0, V, (64,))

diff_sm = float((softmax_stable(batch_logits) - F.softmax(batch_logits, dim=-1)).abs().max())
diff_lsm = float((log_softmax_stable(batch_logits) - F.log_softmax(batch_logits, dim=-1)).abs().max())
ce_hand = float(cross_entropy_hand(batch_logits, batch_targets))
ce_torch = float(F.cross_entropy(batch_logits, batch_targets))
print("\nHand-written vs PyTorch on [64, 50257] float32 logits:")
print(f"  softmax max abs diff      : {diff_sm:.2e}")
print(f"  log_softmax max abs diff  : {diff_lsm:.2e}")
print(f"  cross_entropy hand        : {ce_hand:.6f}")
print(f"  F.cross_entropy           : {ce_torch:.6f}")
print(f"  cross_entropy abs diff    : {abs(ce_hand - ce_torch):.2e}")

# Step-zero check (V = 50,257)
zero_logits = torch.zeros(64, V)
small_logits = torch.randn(64, V) * 0.01
loss_zero = float(F.cross_entropy(zero_logits, batch_targets))
loss_small = float(F.cross_entropy(small_logits, batch_targets))
print("\nStep-zero check (V = 50,257):")
print(f"  exact log(50,257)         : {math.log(V):.4f}   perplexity {V}")
print(f"  all-zero logits loss      : {loss_zero:.4f}   perplexity {math.exp(loss_zero):.1f}")
print(f"  small random (std=0.01)   : {loss_small:.4f}   perplexity {math.exp(loss_small):.1f}")

# %% [markdown]
# ## 3 · Build: temperature, top-k, top-p, and seeded sampling
#
# Now we apply temperature (`z / T`), `top-k` filtering, `top-p` (nucleus) filtering, and explicit
# CDF sampling to the five-token example, check every table from Ch 2.3, verify the `V = 50,257`
# high-temperature tail collapse, and draw 10,000 samples to compare empirical frequencies against
# exact probabilities.

# %%
def apply_top_k(logits, k):
    if k <= 0 or k >= logits.shape[-1]:
        return logits
    top_vals, _ = torch.topk(logits, k, dim=-1)
    cutoff = top_vals[..., -1:].expand_as(logits)
    return logits.masked_fill(logits < cutoff, float("-inf"))


def apply_top_p(probs, p):
    if p >= 1.0:
        return probs
    sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
    cum_p = torch.cumsum(sorted_p, dim=-1)
    # Keep every token until the cumulative sum first reaches or passes p
    remove_sorted = (cum_p - sorted_p) >= p
    remove_sorted[..., 0] = False  # always keep at least the top token
    kept_sorted = sorted_p.masked_fill(remove_sorted, 0.0)
    kept = torch.zeros_like(probs).scatter(-1, sorted_idx, kept_sorted)
    return kept / kept.sum(dim=-1, keepdim=True)


def distribution(logits, temperature=1.0, top_k=0, top_p=1.0):
    scaled = logits / temperature
    if top_k > 0:
        scaled = apply_top_k(scaled, top_k)
    probs = softmax_stable(scaled, dim=-1)
    if top_p < 1.0:
        probs = apply_top_p(probs, top_p)
    return probs


def effective_choices(probs):
    nz = probs[probs > 0]
    H = float(-(nz * torch.log(nz)).sum())
    return math.exp(H)


def sample_cdf(probs, n_draws, generator):
    cdf = torch.cumsum(probs, dim=-1)
    cdf[-1] = 1.0
    u = torch.rand(n_draws, generator=generator, dtype=probs.dtype)
    return torch.searchsorted(cdf, u, right=False)


print("Temperature table on the five-token example:")
print(f"{'T':>5s}  " + "  ".join(f"{t:>9s}" for t in TOKENS) + "   e^H")
for T in (0.5, 1.0, 2.0, 3.0):
    pt = distribution(z5, temperature=T)
    vals = "  ".join(f"{float(x):9.4f}" if float(x) >= 1e-4 else f"{float(x):9.5f}" for x in pt)
    print(f"{T:5.1f}  {vals}  {effective_choices(pt):5.2f}")

print("\nFilter tables on the five-token example:")
for label, kw in [
    ("T=1.0, top-k=2", dict(temperature=1.0, top_k=2, top_p=1.0)),
    ("T=1.0, top-p=0.9", dict(temperature=1.0, top_k=0, top_p=0.9)),
    ("T=3.0, top-p=0.9", dict(temperature=3.0, top_k=0, top_p=0.9)),
]:
    pf = distribution(z5, **kw)
    print(f"  {label:18s}: " + "  ".join(f"{t}={float(x):.4f}" for t, x in zip(TOKENS, pf)) + f"   e^H={effective_choices(pf):.2f}")

# High-T tail collapse for V = 50,257 (0.90 on token 0, 0.10 split across 50,256 tail tokens)
p_real = torch.full((V,), 0.10 / (V - 1), dtype=torch.float64)
p_real[0] = 0.90
z_real = torch.log(p_real)
p_real_t2 = softmax_stable(z_real / 2.0)
print(f"\nTail collapse at V = {V:,}: T=1.0 top token = {float(p_real[0])*100:.1f}%  ->  T=2.0 top token = {float(p_real_t2[0])*100:.2f}%")

# Sample 10,000 draws and compare empirical frequencies with exact probabilities
N_DRAWS = 10_000
gen = torch.Generator().manual_seed(42)
sampling_rows = []
print(f"\nSampling {N_DRAWS:,} draws (seed 42):")
for cfg_name, kw in [
    ("T=1.0", dict(temperature=1.0, top_k=0, top_p=1.0)),
    ("T=2.0", dict(temperature=2.0, top_k=0, top_p=1.0)),
    ("T=1.0, top-p=0.9", dict(temperature=1.0, top_k=0, top_p=0.9)),
]:
    pt = distribution(z5, **kw)
    draws = sample_cdf(pt, N_DRAWS, gen)
    counts = torch.bincount(draws, minlength=len(TOKENS))
    freqs = counts.double() / N_DRAWS
    max_err = float((freqs - pt).abs().max())
    print(f"  {cfg_name:18s}  max |empirical - exact| = {max_err:.4f}")
    for tok, exact_p, cnt, emp_p in zip(TOKENS, pt, counts, freqs):
        print(f"    {tok:10s}  exact {float(exact_p):.4f}   empirical {float(emp_p):.4f} ({int(cnt):5d}/{N_DRAWS})")
        sampling_rows.append({
            "config": cfg_name,
            "token": tok.strip('"'),
            "exact_prob": f"{float(exact_p):.6f}",
            "empirical_freq": f"{float(emp_p):.6f}",
            "count": int(cnt),
            "n_draws": N_DRAWS,
        })

save_csv("sampling-10k.csv", ["config", "token", "exact_prob", "empirical_freq", "count", "n_draws"], sampling_rows)

# %% [markdown]
# ## 4 · Measure: repetition in 200-token outputs of GPT-2 small
#
# Chapter 2.3 claims that greedy decoding loops on longer continuations while sampling escapes
# repetition. Here we measure it directly on GPT-2 small (`gpt2`, 124M parameters, `V = 50,257`).
#
# For five prompts and three decoding rules (`greedy`, `T = 1.0`, and `T = 0.7, top-p = 0.9`), we
# generate **200 new tokens** (`min_new_tokens = max_new_tokens = 200`) and compute the **repeated
# 4-gram share** over the 197 token 4-grams in each continuation:
#
# `repeated_4gram_share = 1 − (unique 4-grams / total 4-grams)`
#
# A share of `0.0` means no 4-token phrase repeated; `0.80` means 80% of all 4-grams were repeats
# of an earlier 4-gram. Note that we pass `top_k=0` explicitly so Hugging Face does not add a
# hidden default filter.

# %%
t_load = time.perf_counter()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tok_gpt2 = AutoTokenizer.from_pretrained("gpt2")
model_gpt2 = AutoModelForCausalLM.from_pretrained("gpt2")
model_gpt2.eval()
if device.type == "cpu":
    # Clone parameter storage off the read-only safetensors mmap (avoids arm64 Accelerate SIGBUS).
    with torch.no_grad():
        for param in model_gpt2.parameters():
            param.data = param.data.clone()
model_gpt2.to(device)

n_params = sum(p.numel() for p in model_gpt2.parameters())
# lm_head shares weights with transformer.wte in GPT-2 small
head_params = model_gpt2.lm_head.weight.numel()
print(
    f"Loaded gpt2 on {device} in {time.perf_counter() - t_load:.2f}s | "
    f"total params = {n_params:,} | output matrix = {head_params:,} ({head_params / n_params * 100:.1f}%)"
)

PROMPTS = [
    ("p1", "Once upon a time, in a quiet little village,"),
    ("p2", "The most important thing to understand about computer memory is"),
    ("p3", "In 1969, engineers working on the guidance computer discovered that"),
    ("p4", "She opened the heavy wooden door and saw"),
    ("p5", "Scientists studying ocean currents reported this week that"),
]


def repeat_4gram_stats(token_ids):
    grams = [tuple(token_ids[i : i + 4]) for i in range(len(token_ids) - 3)]
    unique = len(set(grams))
    counts = {}
    for g in grams:
        counts[g] = counts.get(g, 0) + 1
    share = 1.0 - unique / len(grams)
    return len(grams), unique, max(counts.values()), share


def generate_200(prompt, do_sample, temperature=1.0, top_p=1.0, seed=0):
    inp = tok_gpt2(prompt, return_tensors="pt")["input_ids"].to(device)
    plen = inp.shape[1]
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    kw = dict(
        min_new_tokens=200,
        max_new_tokens=200,
        do_sample=do_sample,
        pad_token_id=tok_gpt2.eos_token_id,
    )
    if do_sample:
        kw.update(temperature=temperature, top_k=0, top_p=top_p)
    with torch.no_grad():
        out = model_gpt2.generate(inp, **kw)
    gen_ids = out[0][plen:].tolist()
    return gen_ids, tok_gpt2.decode(gen_ids)


STRATEGIES = [
    ("greedy", False, 0.0, 1.0, [0]),
    ("T=1.0", True, 1.0, 1.0, [0, 1, 2]),
    ("T=0.7, top-p=0.9", True, 0.7, 0.9, [0, 1, 2]),
]

machine_tag = (
    f"{torch.cuda.get_device_name(0)} (cuda)"
    if device.type == "cuda"
    else f"{platform.system()} {platform.machine()} (cpu)"
)

t_meas = time.perf_counter()
rep_rows = []
saved_texts = {}
for pid, prompt in PROMPTS:
    for strat, do_sample, temp, topp, seeds in STRATEGIES:
        for seed in seeds:
            gen_ids, text = generate_200(prompt, do_sample, temp, topp, seed)
            total_4g, unique_4g, max_4g, share = repeat_4gram_stats(gen_ids)
            if pid == "p1" and seed == 0:
                saved_texts[strat] = (share, text)
            rep_rows.append({
                "prompt_id": pid,
                "prompt": prompt,
                "strategy": strat,
                "temperature": f"{temp:.1f}",
                "top_p": f"{topp:.1f}",
                "seed": seed,
                "n_tokens": len(gen_ids),
                "total_4grams": total_4g,
                "unique_4grams": unique_4g,
                "max_4gram_count": max_4g,
                "repeated_4gram_share": f"{share:.6f}",
                "machine": machine_tag,
            })

print(f"Ran {len(rep_rows)} generations of 200 tokens in {time.perf_counter() - t_meas:.1f}s on {machine_tag}\n")

print(f"{'Strategy':18s} {'Runs':>4s} {'Mean rep-4':>11s} {'Min':>8s} {'Max':>8s} {'Mean max-count':>15s}")
for strat, *_ in STRATEGIES:
    sub = [r for r in rep_rows if r["strategy"] == strat]
    shares = [float(r["repeated_4gram_share"]) for r in sub]
    maxc = [int(r["max_4gram_count"]) for r in sub]
    print(
        f"{strat:18s} {len(sub):4d} {sum(shares)/len(shares)*100:10.1f}% "
        f"{min(shares)*100:7.1f}% {max(shares)*100:7.1f}% {sum(maxc)/len(maxc):15.1f}"
    )

print("\nPer-prompt repeated 4-gram share (mean across seeds):")
header = f"{'Prompt':6s}  {'greedy':>8s}  {'T=1.0':>8s}  {'T=0.7, p=0.9':>13s}"
print(header)
for pid, _ in PROMPTS:
    vals = []
    for strat, *_ in STRATEGIES:
        sub = [float(r["repeated_4gram_share"]) for r in rep_rows if r["prompt_id"] == pid and r["strategy"] == strat]
        vals.append(sum(sub) / len(sub) * 100)
    print(f"{pid:6s}  {vals[0]:7.1f}%  {vals[1]:7.1f}%  {vals[2]:12.1f}%")

save_csv(
    "repetition.csv",
    [
        "prompt_id", "prompt", "strategy", "temperature", "top_p", "seed",
        "n_tokens", "total_4grams", "unique_4grams", "max_4gram_count",
        "repeated_4gram_share", "machine",
    ],
    rep_rows,
)

# %%
try:
    import matplotlib.pyplot as plt

    strats = [s[0] for s in STRATEGIES]
    means = [
        sum(float(r["repeated_4gram_share"]) for r in rep_rows if r["strategy"] == s)
        / sum(1 for r in rep_rows if r["strategy"] == s)
        * 100
        for s in strats
    ]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.bar(strats, means, color=["#171717", "#6b6b6b", "#9a9a9a"], edgecolor="#171717")
    for i, m in enumerate(means):
        ax.text(i, m + 1.5, f"{m:.1f}%", ha="center", va="bottom", fontweight="bold")
    ax.set_ylabel("repeated 4-gram share (%)")
    ax.set_ylim(0, max(means) + 12)
    ax.set_title("GPT-2 small (200 tokens, 5 prompts): greedy vs sampling repetition")
    plt.tight_layout()
    plt.show()
except ImportError:
    print("matplotlib not installed: skipping plot")

# %% [markdown]
# ## 5 · Checkpoint
#
# Compare your run against the reference outputs recorded in Lab 2.3 (measured on Apple M1 CPU;
# the last digit may differ slightly across hardware and library versions):
#
# - Five-token softmax: `p = [0.7067, 0.1577, 0.0956, 0.0352, 0.0048]`, `sum(e^z) = 77.256`,
#   shift-invariance difference `0.00e+00`, gradient for `" day"` matches `p − onehot` to `1.39e-17`.
# - Hand-written vs PyTorch on `[64, 50257]` `float32`: max abs difference `2.74e-06` (softmax),
#   `1.14e-05` (log-softmax), and `6.68e-06` (cross-entropy).
# - Step-zero loss for `V = 50,257`: `10.8249` (perplexity `50,257.0`), matching `log 50,257`.
# - 10,000 draws from the five-token example (`seed = 42`): max `|empirical − exact|` is `0.0039`
#   at `T = 1.0`, `0.0019` at `T = 2.0`, and `0.0074` at `T = 1.0, top-p = 0.9`.
# - GPT-2 small 200-token repetition across 5 prompts: `greedy` mean `76.8%` repeated 4-grams
#   (range `51.3%–89.3%`), `T = 1.0` mean `0.4%` (`0.0%–2.0%`), `T = 0.7, top-p = 0.9` mean `19.9%`
#   (`0.5%–57.4%`).

# %% [markdown]
# ## 6 · Explore
#
# Change one knob at a time and answer the question next to it.
#
# | Knob | Try | Question |
# | --- | --- | --- |
# | temperature `T` | `T = 0.2`, `0.5`, `1.0`, `1.5`, `2.0` in `generate_200` | Where does repetition stop, and where does the text turn into nonsense? |
# | `top_p` | `0.5`, `0.8`, `0.9`, `0.95`, `1.0` at `T = 1.0` | How low can `top_p` go before repetition starts creeping back in? |
# | `top_k` | `k = 5`, `40`, `200` on `z5` and in `generate_200` | Compare `top_k = 40` after *"The capital of France is"* vs *"She opened the door and saw a"*. Why does a fixed `k` hurt one of them? |
# | vocabulary size `V` | `V = 27`, `1_000`, `50_257`, `200_000` in the tail-collapse snippet | How does `V` change the `T = 2.0` survival probability of a 90%-confident top token? |
# | prompt & seed | `seed = 0, 1, 2, 3, 4` on your own prompt | Does changing the seed change greedy (`T = 0`) output at all? How much does `rep-4` vary across seeds at `T = 0.7, top-p = 0.9`? |

# %%
# Your experiments here, for example:
# ids, txt = generate_200(PROMPTS[0][1], do_sample=True, temperature=0.8, top_p=0.9, seed=7)
# print(repeat_4gram_stats(ids), txt[:200])

# %% [markdown]
# ## 7 · Failure playground
#
# Three bugs below break real training runs and served models. For each: run it, read the symptom,
# find the cause, and fix it. Hints are in Review 2.3; answers are not.

# %% [markdown]
# ### 7a · `float16` overflow to `NaN` (and `log(softmax)` underflow)
#
# A colleague implements softmax and log-softmax in two lines without subtracting the maximum, and
# runs mixed precision in `float16`.

# %%
z_f16 = torch.tensor([12.0, 14.0, 11.0], dtype=torch.float16)
p_f16_naive = softmax_naive(z_f16)
print("7a naive float16 softmax([12, 14, 11]):", p_f16_naive.tolist())
print("   intermediate exp(z) in float16     :", torch.exp(z_f16).tolist())

# Second half of 7a: naive log(softmax(z)) in float32 on a wide logit gap
z_gap = torch.tensor([0.0, -120.0], dtype=torch.float32)
log_p_naive = torch.log(softmax_stable(z_gap))
print("7a naive log(softmax([0, -120])) f32  :", log_p_naive.tolist())

# %% [markdown]
# Symptom: `naive float16 softmax([12, 14, 11])` produces `[nan, nan, 0.0]`, and `log(softmax([0, -120]))`
# hits `-inf` even in `float32`. Why did `e^12` and `e^14` overflow in `float16` while `e^11` stayed
# finite? Why did `log(softmax)` hit `-inf` even though `softmax_stable` did not overflow? Replace
# both calls with the stable versions and verify the exact outputs.

# %% [markdown]
# ### 7b · Silent double softmax stalling near 9.825
#
# A colleague wires up a GPT-2-sized output head (`V = 50,257`) and calls `F.softmax` before
# `F.cross_entropy`. No exception is raised, gradients are finite and non-zero, and the loss even
# drops at first — then hits an invisible wall.

# %%
torch.manual_seed(0)
hidden = torch.randn(4, 16)
targets_7b = torch.tensor([42, 1337, 9999, 40000])

head_broken = nn.Linear(16, V, bias=False)
nn.init.normal_(head_broken.weight, std=0.01)
opt = torch.optim.Adam(head_broken.parameters(), lr=0.1)

floor_7b = -math.log(math.e / (math.e + V - 1))
print(f"V = {V:,}   step-zero log V = {math.log(V):.4f}   double-softmax floor = {floor_7b:.4f}")
for step in range(151):
    logits_7b = head_broken(hidden)
    probs_7b = F.softmax(logits_7b, dim=-1)          # <-- bug: softmax before F.cross_entropy
    loss_7b = F.cross_entropy(probs_7b, targets_7b)
    if step in (0, 25, 50, 100, 150):
        top1_p = probs_7b[torch.arange(4), targets_7b].detach().mean().item()
        print(f"step {step:3d}  loss {loss_7b.detach().item():.4f}  mean p(true) after 1st softmax = {top1_p:.4f}")
    opt.zero_grad()
    loss_7b.backward()
    opt.step()

# %% [markdown]
# Symptom: no crash, `p(true)` after the first softmax approaches `1.0`, yet the loss stalls right
# above `9.825` forever. Explain from the formula of `F.cross_entropy` why even a perfect `[1, 0, …, 0]`
# distribution cannot score below `−log(e / (e + 50,256)) ≈ 9.8249`. Remove the bug and check how
# low the loss goes in 150 steps.

# %% [markdown]
# ### 7c · Greedy repetition loops next to high-temperature word salad
#
# Two bad decoding settings on the same prompt (`"Once upon a time, in a quiet little village,"`):
# greedy decoding (`T = 0`) versus unfiltered high temperature (`T = 2.0, top_k = 0, top_p = 1.0`).

# %%
greedy_share, greedy_text = saved_texts["greedy"]
salad_ids, salad_text = generate_200(PROMPTS[0][1], do_sample=True, temperature=2.0, top_p=1.0, seed=0)
_, _, _, salad_share = repeat_4gram_stats(salad_ids)

print(f"--- 7c (left): greedy (T = 0) | repeated 4-gram share = {greedy_share * 100:.1f}% ---")
print(PROMPTS[0][1] + greedy_text)
print(f"\n--- 7c (right): T = 2.0, no filter | repeated 4-gram share = {salad_share * 100:.1f}% ---")
print(PROMPTS[0][1] + salad_text)

# %% [markdown]
# Symptom: greedy gets stuck repeating the same clause over and over (high repeated 4-gram share),
# while `T = 2.0` unfiltered has near-zero repetition yet produces incoherent word salad. Explain
# why *both* happen from the logit distribution over `50,257` tokens. Try fixing the right-hand run
# with `top_p` before lowering `T` — what changes?

# %%
print(
    "Versions tested:",
    f"Python {platform.python_version()},",
    f"PyTorch {torch.__version__},",
    f"transformers {transformers.__version__},",
    f"tiktoken {tiktoken.__version__},",
    end=" ",
)
try:
    import matplotlib
    print(f"matplotlib {matplotlib.__version__},", end=" ")
except ImportError:
    pass
print(machine_tag)
