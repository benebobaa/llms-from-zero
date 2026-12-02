# %% [markdown]
# # Lab 2.2 · Embeddings
#
# **Goal:** see that an embedding table is just a weight matrix whose rows get trained; train a
# tiny next-token model on TinyStories and watch meaning appear in the rows; measure how big the
# vectors must be; project them to 2-D with PCA; and break the pipeline three ways.
#
# **Runs on:** any laptop, CPU only (about 9 minutes on an Apple M1); also Kaggle or Colab.
# Install locally with `uv run --with torch --with tiktoken --with matplotlib jupyter lab`.
# The notebook downloads a 4 MB slice of TinyStories itself (needs internet once).
#
# **Versions tested:** printed by the last cell.
#
# The data: the first 4 MB of the TinyStories *validation* split (Eldan and Li, 2023; licence
# CDLA-Sharing-1.0), cut into tokens with the GPT-2 tokenizer from Ch 2.1. The model reads
# `k` tokens and must predict the next one. Nothing else tells it what a word means.

# %%
import csv
import math
import pathlib
import platform
import time
import urllib.request

import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
print("PyTorch", torch.__version__, "| tiktoken", tiktoken.__version__)


def out_dir():
    for candidate in (pathlib.Path("data"), pathlib.Path("../data")):
        if candidate.is_dir():
            d = candidate / "lab-2-2-embeddings"
            d.mkdir(parents=True, exist_ok=True)
            return d
    return pathlib.Path(".")


def cache_dir():
    d = pathlib.Path(".work") if pathlib.Path(".work").is_dir() or pathlib.Path("data").is_dir() else pathlib.Path(".")
    d.mkdir(exist_ok=True)
    return d


def save_csv(name, fieldnames, rows):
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
# 1. Four words are one-hot vectors of length 4. What is the Euclidean distance between *any* two
#    of them, and what is the cosine similarity between any two? Does one-hot know that "cat" is
#    closer to "dog" than to "car"?
# 2. An embedding table for a vocabulary of `V` tokens with `d` numbers per token has how many
#    weights? How many for GPT-2 small (`V = 50,257`, `d = 768`)?
# 3. A model that has learned nothing and spreads probability evenly over `V` tokens has loss
#    `log V` (Ch 2.3). In training, one batch contains only a few hundred distinct tokens. How
#    many rows of the table do you expect to change after one gradient step?
# 4. If every token's embedding were frozen at random numbers, would the loss stall at `log V`,
#    fall to the same value as with trained embeddings, or land in between?

# %% [markdown]
# ## 2 · Build: a lookup is a matrix product
#
# A one-hot vector has a single `1`. Multiplying it by a matrix selects one row of the matrix.
# Here with 4 words and `d = 3`.

# %%
words = ["cat", "dog", "car", "sun"]
torch.manual_seed(0)
E4 = torch.randn(4, 3)                        # the embedding table, shape [V, d] = [4, 3]
onehot = torch.eye(4)                         # row i is the one-hot vector of word i

print("one-hot distances between all pairs (Euclidean):")
for i in range(4):
    print("  ", [round(float(torch.dist(onehot[i], onehot[j])), 4) for j in range(4)])
print("one-hot cosine similarity of cat and dog:", float(F.cosine_similarity(onehot[0], onehot[1], dim=0)))

idx = 1                                       # "dog"
by_matmul = onehot[idx] @ E4                  # [4] @ [4, 3] -> [3]
by_lookup = E4[idx]                           # take row 1
print("\nrow lookup  :", [round(float(v), 4) for v in by_lookup])
print("one-hot @ E :", [round(float(v), 4) for v in by_matmul])
print("max abs difference:", float((by_matmul - by_lookup).abs().max()))
print("nn.Embedding gives the same:", torch.equal(nn.Embedding.from_pretrained(E4)(torch.tensor(idx)), by_lookup))

# %% [markdown]
# ## 3 · Similarity: dot product and cosine
#
# The **dot product** `a · b` multiplies matching entries and adds. The **cosine similarity**
# divides it by both lengths, so it measures only the angle between the vectors:
# `cos(a, b) = a · b / (|a| |b|)`. It is `+1` for the same direction, `0` for a right angle,
# `-1` for opposite directions.

# %%
a = torch.tensor([3.0, 4.0])
b = torch.tensor([6.0, 8.0])        # same direction as a, twice as long
c = torch.tensor([4.0, -3.0])       # at a right angle to a
for name, v in (("b", b), ("c", c)):
    dot = float(a @ v)
    cos = dot / (float(a.norm()) * float(v.norm()))
    print(f"a={a.tolist()}  {name}={v.tolist()}  dot={dot:6.1f}  |a|={float(a.norm()):.1f}  |{name}|={float(v.norm()):.1f}  cosine={cos:+.3f}")

# %% [markdown]
# ## 4 · The data: TinyStories as GPT-2 tokens
#
# We download the first 4 MB of the validation file, drop the last (cut) story, split stories
# 90 / 10 into train and validation, and cut everything into GPT-2 tokens. A token that has a
# space in front of it (`" girl"`) is a different token from the one without (`"girl"`): Ch 2.1.
# The GPT-2 vocabulary has 50,257 entries, but this slice only uses a few thousand, so we
# renumber the tokens that occur to `0 … V-1` and keep a table back to the GPT-2 text.

# %%
URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt"
RAW = cache_dir() / "tinystories-valid-head-4mb.txt"
if not RAW.exists():
    req = urllib.request.Request(URL, headers={"Range": "bytes=0-3999999"})
    with urllib.request.urlopen(req, timeout=120) as r:
        RAW.write_bytes(r.read())
text = RAW.read_bytes().decode("utf-8", errors="ignore")
stories = [s.strip() for s in text.split("<|endoftext|>")][:-1]      # last one is cut off
print(f"{len(stories)} stories, {len(text.encode()):,} bytes downloaded")
print("first story starts:", repr(stories[0][:120]))

enc = tiktoken.get_encoding("gpt2")
EOT = enc.eot_token                                                   # 50256
cut = int(len(stories) * 0.9)


def to_ids(story_list):
    ids = []
    for s in story_list:
        ids += enc.encode(s) + [EOT]
    return ids


raw_train, raw_val = to_ids(stories[:cut]), to_ids(stories[cut:])
used = sorted(set(raw_train) | set(raw_val))
gpt2_to_new = {t: i for i, t in enumerate(used)}
V = len(used)
train_ids = torch.tensor([gpt2_to_new[t] for t in raw_train])
val_ids = torch.tensor([gpt2_to_new[t] for t in raw_val])


def piece(i):                                                        # text of a renumbered token
    t = used[i]
    return "<eot>" if t == EOT else enc.decode([t])


counts = torch.bincount(train_ids, minlength=V)
print(f"train tokens {len(train_ids):,}   val tokens {len(val_ids):,}   vocabulary used V = {V:,} (of 50,257)")
only_val = set(raw_val) - set(raw_train)                              # V counts these too
print(f"tokens that occur only in validation: {len(only_val)} "
      f"({sum(1 for t in raw_val if t in only_val):,} occurrences); V - those = {V - len(only_val):,} seen in training")
print(f"log V = {math.log(V):.4f}")
print("most frequent tokens:", [(piece(i), int(counts[i])) for i in counts.argsort(descending=True)[:8].tolist()])
print("GPT-2 small embedding table: 50,257 x 768 =", f"{50257 * 768:,}", "weights")

# Reference losses: what a model with NO context can do (predict by frequency)
p_uni = (counts + 1.0) / (counts + 1.0).sum()
uni_val = float(-p_uni[val_ids].log().mean())
print(f"unigram (no context) validation loss: {uni_val:.4f}")


def windows(ids, k):
    x = torch.stack([ids[i : len(ids) - k + i] for i in range(k)], dim=1)   # [N, k] previous tokens
    y = ids[k:]                                                             # [N]    the next token
    return x, y

# %% [markdown]
# ## 5 · The model: an embedding table plus a small MLP
#
# Shapes for one batch with `B = 512`, `k = 3`, `d = 32`, `H = 128`:
#
# `ids [B, k]` → embedding rows `[B, k, d]` → flatten `[B, k·d]` → `Linear` + `tanh` `[B, H]` → `Linear` `[B, V]` logits.
#
# The table `nn.Embedding(V, d)` is initialised with small random numbers (standard deviation 0.1)
# and trained by the same gradient descent as every other weight. Nobody tells it what a word means.

# %%
class TinyLM(nn.Module):
    def __init__(self, V, d, k, H):
        super().__init__()
        self.k, self.d = k, d
        self.emb = nn.Embedding(V, d)
        nn.init.normal_(self.emb.weight, std=0.1)  # small random start (the default is std 1)
        self.fc1 = nn.Linear(k * d, H)
        self.fc2 = nn.Linear(H, V)

    def forward(self, x):                      # x: [B, k] token ids
        e = self.emb(x)                        # [B, k, d]
        h = torch.tanh(self.fc1(e.flatten(1)))  # [B, H]
        return self.fc2(h)                     # [B, V]


@torch.no_grad()
def eval_loss(model, x, y, limit=10000):
    # The reported "validation loss" is measured on the FIRST `limit` validation windows. The
    # validation stories are in file order, not shuffled, so this is a prefix of the file, not a
    # random sample. Section 10b compares it with the loss on all validation windows.
    return float(F.cross_entropy(model(x[:limit]), y[:limit]))


def train(d=32, k=3, H=128, steps=2000, lr=3e-3, batch=512, seed=0, freeze_emb=False,
          tag="run", log_every=100, quiet=False):
    torch.manual_seed(seed)
    model = TinyLM(V, d, k, H)
    xt, yt = windows(train_ids, k)
    xv, yv = windows(val_ids, k)
    params = [p for n, p in model.named_parameters() if not (freeze_emb and n.startswith("emb"))]
    opt = torch.optim.Adam(params, lr=lr)
    g = torch.Generator().manual_seed(seed)
    rows, running, t0 = [], [], time.time()
    for step in range(steps + 1):
        if step % log_every == 0:
            tr = sum(running) / len(running) if running else float("nan")
            rows.append({"run": tag, "step": step, "train_loss": tr, "val_loss": eval_loss(model, xv, yv)})
            running = []
            if not quiet and step % (log_every * 10) == 0:
                print(f"[{tag}] step {step:5d}  train {tr:7.4f}  val {rows[-1]['val_loss']:.4f}  ({time.time() - t0:4.0f}s)")
        if step == steps:
            break
        i = torch.randint(0, len(xt), (batch,), generator=g)
        loss = F.cross_entropy(model(xt[i]), yt[i])
        running.append(loss.item())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model, rows

# %% [markdown]
# ### Which rows does one gradient step touch?
#
# Before training for real, take **one** step of plain SGD on one batch and count how many rows of
# the table changed. (We use SGD here because Adam also moves weights that got a zero gradient,
# through its running averages.)

# %%
torch.manual_seed(0)
probe = TinyLM(V, 32, 3, 128)
before = probe.emb.weight.detach().clone()
xt3, yt3 = windows(train_ids, 3)
gen = torch.Generator().manual_seed(0)
bi = torch.randint(0, len(xt3), (512,), generator=gen)
loss0 = F.cross_entropy(probe(xt3[bi]), yt3[bi])
print(f"step-zero loss {loss0.item():.4f}   (log V = {math.log(V):.4f})")
loss0.backward()
torch.optim.SGD(probe.parameters(), lr=0.1).step()
changed = (probe.emb.weight.detach() != before).any(dim=1)
distinct_in_batch = len(set(xt3[bi].flatten().tolist()))
print(f"distinct input tokens in the batch: {distinct_in_batch}")
print(f"rows of the table that changed:     {int(changed.sum())} of {V}")

# The same with Adam. Step 1 starts from zero running averages, so it moves the same rows as SGD.
# Step 2 uses a different batch: rows that appeared only in batch 1 still move, through the averages.
torch.manual_seed(0)
probe_a = TinyLM(V, 32, 3, 128)
opt_a = torch.optim.Adam(probe_a.parameters(), lr=3e-3)
bi2 = torch.randint(0, len(xt3), (512,), generator=gen)
rows_b1, rows_b2 = set(xt3[bi].flatten().tolist()), set(xt3[bi2].flatten().tolist())
w0 = probe_a.emb.weight.detach().clone()
F.cross_entropy(probe_a(xt3[bi]), yt3[bi]).backward()
opt_a.step()
w1 = probe_a.emb.weight.detach().clone()
opt_a.zero_grad()
F.cross_entropy(probe_a(xt3[bi2]), yt3[bi2]).backward()
opt_a.step()
w2 = probe_a.emb.weight.detach()
moved1 = set((w1 != w0).any(dim=1).nonzero().flatten().tolist())
moved2 = set((w2 != w1).any(dim=1).nonzero().flatten().tolist())
print(f"Adam step 1 changed {len(moved1)} rows (batch 1 holds {len(rows_b1)} distinct tokens)")
print(f"Adam step 2 changed {len(moved2)} rows; batch 2 holds {len(rows_b2)} distinct tokens, "
      f"so {len(moved2 - rows_b2)} rows moved although they are not in batch 2")

# %% [markdown]
# ## 6 · Train, then look at the neighbours
#
# `nearest(model, word)` ranks every token (that occurs at least 20 times in the training text)
# by **cosine similarity** to the word's row and returns the top 5. First on the random table,
# then after training.

# %%
def tok_id(word):
    t = enc.encode(word)
    return gpt2_to_new[t[0]] if len(t) == 1 and t[0] in gpt2_to_new else None


@torch.no_grad()
def nearest_ids(model, word, n=5, by="cosine", min_count=20):
    i = tok_id(word)
    E = model.emb.weight
    q = E[i]
    if by == "cosine":
        score = F.normalize(E, dim=1) @ F.normalize(q, dim=0)
    elif by == "distance":
        score = -(E - q).norm(dim=1)                     # minus the straight-line distance
    else:
        score = E @ q                                    # raw dot product
    score = score.clone()
    score[i] = -1e9                                      # not itself
    score[counts < min_count] = -1e9                     # too rare to judge
    return score.topk(n).indices.tolist()


def nearest(model, word, n=5, by="cosine", min_count=20):
    return [piece(j).strip() for j in nearest_ids(model, word, n, by, min_count)]


QUERY = [" girl", " boy", " dog", " cat", " mom", " happy", " sad", " play", " big", " day", " Lily", " Tim"]
QUERY = [w for w in QUERY if tok_id(w) is not None and counts[tok_id(w)] >= 20]
print("query words kept:", [w.strip() for w in QUERY])

torch.manual_seed(0)
untrained = TinyLM(V, 32, 3, 128)
print("\nBEFORE training (random table):")
before_rows = []
for w in QUERY:
    nb = nearest(untrained, w)
    before_rows.append({"word": w.strip(), "stage": "before", "neighbours": " ".join(nb)})
    print(f"  {w.strip():>6} -> {nb}")

# %%
t_start = time.time()
model, curve_main = train(d=32, k=3, H=128, steps=2000, tag="learned_d32")
print(f"trained in {time.time() - t_start:.0f} s")

print("\nAFTER training:")
after_rows = []
for w in QUERY:
    nb = nearest(model, w)
    after_rows.append({"word": w.strip(), "stage": "after", "neighbours": " ".join(nb)})
    print(f"  {w.strip():>6} -> {nb}")
save_csv("neighbours.csv", ["word", "stage", "neighbours"], before_rows + after_rows)

# %% [markdown]
# ## 7 · Measure: the loss curve and the reference lines
#
# Three horizontal reference lines for the curve: `log V` (know nothing), the **unigram** loss
# (know only how common each token is) and the model itself.

# %%
final_train = curve_main[-1]["train_loss"]
final_val = curve_main[-1]["val_loss"]
print(f"log V                 : {math.log(V):.4f}")
print(f"unigram validation    : {uni_val:.4f}")
print(f"model step 0 (val)    : {curve_main[0]['val_loss']:.4f}")
print(f"model step 2000 train : {final_train:.4f}")
print(f"model step 2000 val   : {final_val:.4f}   (perplexity {math.exp(final_val):.1f})")

# %% [markdown]
# ## 8 · Visualise: PCA in 2-D
#
# 32 numbers per token cannot be drawn. **PCA** (principal component analysis) finds the
# directions along which the vectors vary most. Centre the vectors (subtract the mean), run the
# singular value decomposition `Xc = U S Vᵀ`; the rows of `Vᵀ` are the directions, sorted by
# importance, and `S²` says how much of the total variation each one carries. Projecting onto
# the first two rows gives a 2-D picture that keeps as much of the spread as two numbers can.
# `torch.linalg.svd` is all we need.

# %%
def pca2(X):
    Xc = X - X.mean(dim=0)
    U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
    share = (S ** 2) / (S ** 2).sum()
    return Xc @ Vh[:2].T, share


top = counts.argsort(descending=True)[:200].tolist()
with torch.no_grad():
    coords, share = pca2(model.emb.weight[top])
    coords0, share0 = pca2(untrained.emb.weight[top])
print(f"learned table: PC1 carries {100 * float(share[0]):.1f} % of the variation, PC2 {100 * float(share[1]):.1f} %, together {100 * float(share[:2].sum()):.1f} %")
print(f"random table : PC1 {100 * float(share0[0]):.1f} %, PC2 {100 * float(share0[1]):.1f} %, together {100 * float(share0[:2].sum()):.1f} %")

pca_rows = [
    {"token": piece(t).replace("\n", "\\n"), "count": int(counts[t]),
     "pc1": float(coords[r, 0]), "pc2": float(coords[r, 1]),
     "norm": float(model.emb.weight[t].detach().norm())}
    for r, t in enumerate(top)
]
save_csv("pca-learned.csv", ["token", "count", "pc1", "pc2", "norm"], pca_rows)

pc1s, pc2s = coords[:, 0], coords[:, 1]
print(f"all 200 tokens: PC1 spans {float(pc1s.min()):+.2f} … {float(pc1s.max()):+.2f}, PC2 spans {float(pc2s.min()):+.2f} … {float(pc2s.max()):+.2f}")
name_rows = [r for r in pca_rows if r["token"].strip() in ("Lily", "Tim", "Tom", "Ben", "Max", "Jack", "Sam") and r["token"].startswith(" ")]
print("boy/girl names among them:", [(r["token"].strip(), round(r["pc1"], 2), round(r["pc2"], 2)) for r in name_rows])
print(f"names span PC1 {min(r['pc1'] for r in name_rows):+.2f} … {max(r['pc1'] for r in name_rows):+.2f}, PC2 {min(r['pc2'] for r in name_rows):+.2f} … {max(r['pc2'] for r in name_rows):+.2f}")

try:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(coords[:, 0], coords[:, 1], s=8, color="gray")
    for r, t in enumerate(top[:80]):
        ax.annotate(piece(t).strip() or "·", (float(coords[r, 0]), float(coords[r, 1])), fontsize=7)
    ax.set_title("200 most frequent tokens, learned embeddings, PCA")
    plt.tight_layout(); plt.show()
except ImportError:
    print("matplotlib not installed: skip the plot (pip install matplotlib)")

# %% [markdown]
# ## 9 · Analogies: the famous trick, tested honestly
#
# Word2vec made `king − man + woman ≈ queen` famous. The test: scale every row to length 1, take
# `vec(b) − vec(a) + vec(c)` and look for the nearest token by cosine (excluding `a`, `b`, `c`).
# Below, a few pairs that *should* work in children's stories. Count how many do. The last line
# repeats the count without the scaling step, to show that it matters.

# %%
@torch.no_grad()
def analogy(model, a, b, c, n=3, min_count=20, unit_rows=True):
    W = model.emb.weight
    E = F.normalize(W, dim=1)                      # unit-length rows: used for the final cosine
    V3 = E if unit_rows else W                     # rows used to build the query vec(b) - vec(a) + vec(c)
    ia, ib, ic = tok_id(a), tok_id(b), tok_id(c)
    q = F.normalize(V3[ib] - V3[ia] + V3[ic], dim=0)
    score = E @ q
    for i in (ia, ib, ic):
        score[i] = -1e9
    score[counts < min_count] = -1e9
    return [piece(j).strip() for j in score.topk(n).indices.tolist()]


TESTS = [  # a is to b as c is to ?
    (" he", " she", " boy", "girl"), (" he", " she", " dad", "mom"), (" his", " her", " he", "she"),
    (" big", " small", " tall", "short"), (" sad", " happy", " cried", "laughed"),
    (" dog", " dogs", " cat", "cats"), (" boy", " boys", " girl", "girls"), (" is", " was", " are", "were"),
]
hits = 0
analogy_rows = []
for a, b, c, want in TESTS:
    if None in (tok_id(a), tok_id(b), tok_id(c)):
        continue
    got = analogy(model, a, b, c)
    ok = want in got[:1]
    hits += ok
    analogy_rows.append({"a": a.strip(), "b": b.strip(), "c": c.strip(), "expected": want, "top3": " ".join(got), "top1_correct": int(ok)})
    print(f"{a.strip():>6} : {b.strip():<6} = {c.strip():>6} : ?   expected {want:<8} got {got}   {'OK' if ok else 'miss'}")
print(f"top-1 correct: {hits} of {len(analogy_rows)}")
hits_raw = 0
for a, b, c, want in TESTS:
    if None in (tok_id(a), tok_id(b), tok_id(c)):
        continue
    got_raw = analogy(model, a, b, c, unit_rows=False)
    hits_raw += want in got_raw[:1]
    if got_raw[:1] != analogy(model, a, b, c)[:1]:
        print(f"  without scaling rows to length 1: {a.strip()} : {b.strip()} = {c.strip()} : ?  gives {got_raw}")
print(f"top-1 correct when the rows are NOT scaled to length 1 first: {hits_raw} of {len(analogy_rows)}")
save_csv("analogies.csv", ["a", "b", "c", "expected", "top3", "top1_correct"], analogy_rows)

# %% [markdown]
# ## 10 · Measure: how large must `d` be?
#
# The same model and the same 2000 steps with `d = 1, 2, 4, 8, 16, 32, 64`. Each run takes
# a bit under a minute, so this cell is the slow one.

# %%
d_rows, curves, d_models = [], list(curve_main), {}
for d in (1, 2, 4, 8, 16, 32, 64):
    if d == 32:
        m, cv = model, curve_main                     # the run we already have
    else:
        m, cv = train(d=d, k=3, H=128, steps=2000, tag=f"d{d}", quiet=True)
        curves += cv
    d_models[d] = m
    d_rows.append({"d": d, "table_params": V * d, "train_loss": cv[-1]["train_loss"], "val_loss": cv[-1]["val_loss"]})
    print(f"d={d:3d}  table weights={V * d:8,d}  train {cv[-1]['train_loss']:.4f}  val {cv[-1]['val_loss']:.4f}")
save_csv("d-sweep.csv", ["d", "table_params", "train_loss", "val_loss"], d_rows)

# %% [markdown]
# ### 10b · Is the train-validation gap overfitting?
#
# Two things make the gap in the table above larger than overfitting alone would make it:
#
# 1. The reported validation loss uses only the **first 10,000 validation windows**, and the
#    validation stories are not shuffled. Later stories in the file are easier.
# 2. The reported train loss is the **mean over the last 100 training batches**, while the weights
#    were still improving, so it is a little higher than the loss of the final model.
#
# Below, every `d` is scored with its final weights on the same footing: the first 10,000
# validation windows (as reported), all validation windows, and all training windows.

# %%
@torch.no_grad()
def loss_on(model, x, y, chunk=5000):
    total = 0.0
    for s in range(0, len(x), chunk):
        total += float(F.cross_entropy(model(x[s : s + chunk]), y[s : s + chunk], reduction="sum"))
    return total / len(x)


xt_k3, yt_k3 = windows(train_ids, 3)
xv_k3, yv_k3 = windows(val_ids, 3)
print(f"validation windows: {len(xv_k3):,} in all, 10,000 in the reported loss; training windows: {len(xt_k3):,}")
uni_first = float(-p_uni[yv_k3[:10000]].log().mean())
uni_all = float(-p_uni[yv_k3].log().mean())
print(f"unigram loss on the first 10,000 validation windows: {uni_first:.4f}; on all validation windows: {uni_all:.4f}; "
      f"on all validation tokens (section 4): {uni_val:.4f}")
print(f"{'run':>14} {'train(rolling)':>15} {'train(final,all)':>17} {'val(first 10k)':>15} {'val(all)':>9} {'gap reported':>13} {'gap final/all':>14}")
diag_rows = []
runs_for_diag = [(f"d={d}", d_models[d], d_rows[i]) for i, d in enumerate((1, 2, 4, 8, 16, 32, 64))]
for name, m, row in runs_for_diag:
    tr_final = loss_on(m, xt_k3, yt_k3)
    v10 = eval_loss(m, xv_k3, yv_k3)
    vall = loss_on(m, xv_k3, yv_k3)
    diag_rows.append({"run": name, "train_rolling": row["train_loss"], "train_final_all": tr_final,
                      "val_first_10k": v10, "val_all": vall})
    print(f"{name:>14} {row['train_loss']:15.4f} {tr_final:17.4f} {v10:15.4f} {vall:9.4f} {v10 - row['train_loss']:+13.4f} {vall - tr_final:+14.4f}")
save_csv("gap-check.csv", ["run", "train_rolling", "train_final_all", "val_first_10k", "val_all"], diag_rows)

# %% [markdown]
# ## 11 · Measure: how many previous tokens?
#
# Same model, `d = 32`, `k = 1, 2, 3, 4` previous tokens.

# %%
k_rows = []
for k in (1, 2, 3, 4):
    if k == 3:
        cv = curve_main
    else:
        _, cv = train(d=32, k=k, H=128, steps=2000, tag=f"k{k}", quiet=True)
    k_rows.append({"k": k, "train_loss": cv[-1]["train_loss"], "val_loss": cv[-1]["val_loss"]})
    print(f"k={k}  train {cv[-1]['train_loss']:.4f}  val {cv[-1]['val_loss']:.4f}")
save_csv("context-sweep.csv", ["k", "train_loss", "val_loss"], k_rows)

# %% [markdown]
# ## 12 · Checkpoint
#
# Compare your outputs with the book's reference run (the last digits can differ across
# PyTorch versions and hardware; everything is seeded):
#
# - section 2: every off-diagonal one-hot distance is `1.4142`, cosine `0.0`, and `one-hot @ E`
#   equals the row lookup with maximum difference `0.0`;
# - section 3: `b` has cosine `+1.000`, `c` has cosine `+0.000`;
# - section 4: `V = 8,343` (148 of the tokens occur only in validation), `865,078` train tokens, `log V = 9.0292`,
#   unigram validation loss `5.9310`;
# - section 5: step-zero loss `9.0241`, and one SGD step changes `539` of `8343` rows (the `539`
#   distinct tokens in the batch); Adam changes the same `539` rows on step 1, and `837` rows on step 2 (`300`
#   of them not in that batch);
# - section 6: before training, the neighbours of `dog` are unrelated (`dough, dish, …`); after,
#   `['cat', 'puppy', 'Max', 'turtle', 'by']`; for `mom`: `['mum', 'mother', 'dad', 'Jane', 'judge']`;
# - section 7: validation loss `3.7812` after 2,000 steps (train `3.4193`), far below the unigram line;
# - section 8: the first two PCA directions carry `16.8 %` of the variation (random table: `11.1 %`);
# - section 9: `4 of 8` analogies right at rank 1 (`3 of 8` without scaling the rows to length 1 first);
# - section 10, validation loss by `d = 1, 2, 4, 8, 16, 32, 64`:
#   `4.9386, 4.5653, 4.2795, 4.0220, 3.8684, 3.7812, 3.7311`; section 10b, gap on the same footing:
#   `-0.0434` at `d = 1`, `+0.1231` at `d = 32`, `+0.1684` at `d = 64` (reported: `0.1222`, `0.3618`, `0.4105`);
# - section 11, by `k = 1, 2, 3, 4`: `4.0897, 3.8398, 3.7812, 3.7786`;
# - 14a: frozen random table, validation `4.6270`; 14b: `d = 1`, validation `4.9386`, `1473` of `2529`
#   tokens tie with `girl` at cosine `+1.0`, distance neighbours `goes, friendship, fields, bottom, musician`;
#   14c: closing-quote tokens in the top five for `5 of 12` words by dot product, `0 of 12` by cosine,
#   length-versus-log-count correlation `+0.365` (tokens seen at least 20 times; `+0.516` over all seen tokens).

# %% [markdown]
# ## 13 · Explore
#
# Change one knob at a time and answer the question next to it.
#
# | Knob | Try | Question |
# | --- | --- | --- |
# | embedding size `d` | `d = 8`, `128` in `train(d=…)` | Where does the validation loss stop improving, and does the *train* loss keep falling? What does a growing gap between them mean? |
# | context length `k` | `k = 1` vs `k = 4` | What does an extra token of context buy, and what does it cost in table or layer size? |
# | learning rate | `lr = 3e-4`, `3e-2` | Which one still beats the unigram line after 2000 steps? Plot `train_loss` for each. |
# | hidden width `H` | `H = 16`, `512` | Does a wider hidden layer change *which words are neighbours*, or only the loss? |
# | training length | `steps = 200`, `8000` | At which step do the neighbours of `" girl"` first look sensible? |

# %%
# your experiments here, for example:
# m, cv = train(d=64, k=3, H=128, steps=2000, tag="mine")
# print(nearest(m, " girl"))

# %% [markdown]
# ## 14 · Failure playground
#
# Three things below are broken in ways real embedding pipelines break. For each: run it, read the
# symptom, find the cause, fix it. Hints are in Review 2.2; answers are not.

# %% [markdown]
# ### 14a · The embedding that never learns
#
# A colleague builds the optimiser from "the layers that matter" and leaves the embedding table
# out of it, so it stays at its random start.

# %%
frozen, curve_frozen = train(d=32, k=3, H=128, steps=2000, freeze_emb=True, tag="frozen_random", quiet=True)
curves += curve_frozen
print(f"frozen random table: train {curve_frozen[-1]['train_loss']:.4f}  val {curve_frozen[-1]['val_loss']:.4f}")
print(f"learned table      : train {curve_main[-1]['train_loss']:.4f}  val {curve_main[-1]['val_loss']:.4f}")
print(f"(unigram {uni_val:.4f}, log V {math.log(V):.4f})")
print("neighbours of ' girl' with the frozen table:", nearest(frozen, " girl"))
print(f"frozen random table on the same footing as section 10b: train (final, all) "
      f"{loss_on(frozen, xt_k3, yt_k3):.4f}  val (all windows) {loss_on(frozen, xv_k3, yv_k3):.4f}")

# %% [markdown]
# Symptom: no error, the loss does fall, but it ends well above the learned table's loss and the
# neighbours are unrelated. Compare the three curves in `loss-curves.csv`. Why can the layers
# above the table still learn *something*, and what exactly can they not do? Which one line of
# `train()` makes the bug, and what is the fix?

# %% [markdown]
# ### 14b · Too few numbers per token
#
# A colleague shrinks the table to save memory: `d = 1`.

# %%
print(f"d = 1 : val {d_rows[0]['val_loss']:.4f}   d = 2 : val {d_rows[1]['val_loss']:.4f}   d = 32 : val {final_val:.4f}")
m1 = [r for r in curves if r["run"] == "d1"]
print(f"d = 1 : loss at step 500 / 1000 / 2000: {[round(r['val_loss'], 3) for r in m1 if r['step'] in (500, 1000, 2000)]}")
print("neighbours of ' girl' with d = 1, ranked by cosine:", nearest(d_models[1], " girl"))
E1 = d_models[1].emb.weight.detach()[:, 0]
ig = tok_id(" girl")
kept = counts >= 20
tied = int(((E1 * E1[ig] > 0) & kept).sum()) - 1                  # same sign as ' girl' (not itself)
print(f"  with one number per token the cosine of two tokens is +1 (same sign) or -1 (opposite sign): "
      f"{tied} of {int(kept.sum()) - 1} tokens tie with ' girl' at +1.0, so topk picks five of them by row position, not by closeness")
print(f"  ' girl' sits at {float(E1[ig]):+.4f}; the five cosine 'neighbours' sit at "
      f"{[round(float(E1[j]), 4) for j in nearest_ids(d_models[1], ' girl')]}")
print("neighbours of ' girl' with d = 1, ranked by distance on the number line:",
      nearest(d_models[1], " girl", by="distance"))
print("  same for ' dog' (cosine / distance):", nearest(d_models[1], " dog"), "/", nearest(d_models[1], " dog", by="distance"))

# %% [markdown]
# Symptom: it trains, nothing crashes, but the validation loss plateaus above the `d = 32` run. With
# one number per token, what is the only thing that can separate two tokens? How many *kinds* of
# similarity can a single line express, and why does the MLP above it not fix that? Is the gap
# closed by `d = 2`? By `d = 8`? Use `d-sweep.csv`.
#
# A trap in the neighbour list: ranked by cosine, the `d = 1` neighbours of every negative number
# are the same five tokens. With a single number, cosine only keeps the sign, so many tokens tie
# at `+1.0`. Ranked by straight-line distance on the number line, the neighbours are the tokens
# whose single number is closest. They are not related in meaning either, which is the point.

# %% [markdown]
# ### 14c · Dot product instead of cosine
#
# A colleague ranks neighbours by the raw dot product, because "it is faster".

# %%
print("cosine vs raw dot product, top 5 neighbours of each word:")
for w in QUERY[:6]:
    print(f"  {w.strip():>6}  cosine {nearest(model, w)}   dot {nearest(model, w, by='dot')}")

norms = model.emb.weight.detach().norm(dim=1)
seen = counts >= 20
order = counts.argsort(descending=True)
rank = torch.empty(V)
rank[order] = torch.arange(V, dtype=torch.float)


def mean_count_rank(by):
    r = [float(rank[j]) for w in QUERY for j in nearest_ids(model, w, by=by, n=5)]
    return sum(r) / len(r)


corr = float(torch.corrcoef(torch.stack([norms[seen], counts[seen].float().log()]))[0, 1])
QUOTE = {',"', '?"', '!"', '."'}
for by in ("cosine", "dot"):
    n_q = sum(any(x in QUOTE for x in nearest(model, w, by=by)) for w in QUERY)
    print(f"query words whose top-5 contains a closing-quote token (,\" ?\" !\" .\"): {by:6s} {n_q} of {len(QUERY)}")
corr_all = float(torch.corrcoef(torch.stack([norms[counts > 0], counts[counts > 0].float().log()]))[0, 1])
print(f"correlation between vector length and log(count), tokens seen >= 20 times: {corr:+.3f}")
print(f"(the same over all {int((counts > 0).sum()):,} tokens seen at least once in training: {corr_all:+.3f})")
print(f"mean frequency rank of the 5 neighbours (0 = most frequent): cosine {mean_count_rank('cosine'):.0f}   dot {mean_count_rank('dot'):.0f}")

# %% [markdown]
# Symptom: the dot-product neighbours of different words look alike, and the same punctuation
# tokens keep turning up. Why does the raw dot product reward long vectors (and vectors that point
# along a direction many contexts share), and what does the cosine remove? What does the
# correlation above say about what training did to the vector *lengths*?

# %%
save_csv("loss-curves.csv", ["run", "step", "train_loss", "val_loss"], curves)

# %%
# Scalar measurements that the chapter quotes and that no CSV holds, written down once.
import json

n_q_by = {by: sum(any(x in QUOTE for x in nearest(model, w, by=by)) for w in QUERY) for by in ("cosine", "dot")}
summary = {
    "train_tokens": len(train_ids), "val_tokens": len(val_ids), "V": V,
    "tokens_only_in_validation": len(only_val),
    "log_V": math.log(V), "unigram_val_all_tokens": uni_val,
    "unigram_first_10k_windows": uni_first, "unigram_all_val_windows": uni_all,
    "step_zero_loss": loss0.item(), "distinct_tokens_in_batch": distinct_in_batch, "rows_changed_sgd": int(changed.sum()),
    "adam_step1_rows_changed": len(moved1), "adam_step2_rows_changed": len(moved2),
    "adam_step2_rows_moved_outside_batch": len(moved2 - rows_b2),
    "pca_learned_pc1": float(share[0]), "pca_learned_pc2": float(share[1]), "pca_learned_top2": float(share[:2].sum()),
    "pca_random_pc1": float(share0[0]), "pca_random_pc2": float(share0[1]), "pca_random_top2": float(share0[:2].sum()),
    "analogies_top1_unit_rows": hits, "analogies_top1_raw_rows": hits_raw, "analogies_total": len(analogy_rows),
    "closing_quote_queries_cosine": n_q_by["cosine"], "closing_quote_queries_dot": n_q_by["dot"], "queries": len(QUERY),
    "length_logcount_corr_count_ge_20": corr, "length_logcount_corr_all_seen": corr_all,
}
(out_dir() / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print("saved summary.json")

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
print(f"{platform.system()} {platform.machine()} (cpu)")
