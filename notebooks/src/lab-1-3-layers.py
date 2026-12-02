# %% [markdown]
# # Lab 1.3 · Layers and PyTorch
#
# **Goal:** solve Lab 1.1's `XOR_LIKE` playground with a two-layer network (first by hand, then
# trained in PyTorch), measure how hidden width controls what a network can learn on a curved 2-D
# dataset, time a training step on CPU versus GPU, and break the training loop four ways.
#
# **Runs on:** any laptop (CPU, plus the Apple GPU `mps` on Apple Silicon or an NVIDIA GPU `cuda`
# when present); also Kaggle or Colab. Install locally with `uv run --with torch --with matplotlib`.
#
# **Versions tested:** printed by the last cell.

# %%
import csv
import math
import pathlib
import platform
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICES = ["cpu"]
if torch.cuda.is_available():
    DEVICES.append("cuda")
elif torch.backends.mps.is_available():
    DEVICES.append("mps")

print("PyTorch", torch.__version__, "| devices available:", DEVICES)


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def out_dir():
    for candidate in (pathlib.Path("data"), pathlib.Path("../data")):
        if candidate.is_dir():
            d = candidate / "lab-1-3-layers"
            d.mkdir(parents=True, exist_ok=True)
            return d
    return pathlib.Path(".")


# Lab 1.1's failure playground 7c: a pattern no single straight line can split.
XOR_LIKE = [
    (2, 2, 1), (2, 8, 0), (8, 2, 0), (8, 8, 1),
    (1, 1, 1), (1, 9, 0), (9, 1, 0), (9, 9, 1),
]
X_xor = torch.tensor([[x1, x2] for x1, x2, _ in XOR_LIKE], dtype=torch.float32)
y_xor = torch.tensor([[y] for _, _, y in XOR_LIKE], dtype=torch.float32)
print("XOR_LIKE shapes: X =", tuple(X_xor.shape), "y =", tuple(y_xor.shape))

# %% [markdown]
# ## 1 · Predict first
#
# Before running the cells below, write down your answers:
#
# 1. A `2 → 2 → 1` network has 2 inputs, 2 hidden neurons, and 1 output neuron. How many learnable
#    numbers (weights and biases combined) does it have in total?
# 2. If you stack two linear layers with **no** activation function between them and train on
#    `XOR_LIKE`, what is the lowest loss you expect the network to reach?
# 3. On 400 points arranged in two interleaved spirals, how accurate do you expect a single hidden
#    layer of `1`, `2`, `4`, `8`, and `32` ReLU units to be?
# 4. Compare a tiny `2 → 2 → 1` network (batch 8) against a larger `512 → 2048 → 512` MLP
#    (batch 256). On a GPU (`mps` or `cuda`), which one will beat the CPU, and which one will be
#    *slower* than the CPU?

# %% [markdown]
# ## 2 · By hand: two lines solve `XOR_LIKE`
#
# One straight line could not separate the 8 points in Lab 1.1 (loss stayed at `0.6931`). Two lines
# can:
#
# - **Hidden neuron 1** (`z1 = -x1 + x2 - 3`, then `h1 = ReLU(z1)`): fires only in the top-left
#   corner `(1, 9)` and `(2, 8)`, where `x2 - x1 > 3`.
# - **Hidden neuron 2** (`z2 = +x1 - x2 - 3`, then `h2 = ReLU(z2)`): fires only in the bottom-right
#   corner `(8, 2)` and `(9, 1)`, where `x1 - x2 > 3`.
# - **Output neuron** (`z_out = -2·h1 - 2·h2 + 3`): starts at `+3` (predict pass) and turns negative
#   whenever either corner neuron fires.
#
# Written as matrix multiplies, all 8 points run in a single pass: `[8, 2] @ [2, 2] + [2] → [8, 2]`,
# ReLU, then `[8, 2] @ [2, 1] + [1] → [8, 1]`.

# %%
W1 = torch.tensor([[-1.0,  1.0],
                   [ 1.0, -1.0]])      # shape [2, 2] (columns are the 2 hidden neurons)
b1 = torch.tensor([-3.0, -3.0])       # shape [2]
W2 = torch.tensor([[-2.0],
                   [-2.0]])           # shape [2, 1]
b2 = torch.tensor([3.0])              # shape [1]

z1 = X_xor @ W1 + b1                  # [8, 2] @ [2, 2] + [2] -> [8, 2]
h = torch.relu(z1)                    # [8, 2]
z_out = h @ W2 + b2                   # [8, 2] @ [2, 1] + [1] -> [8, 1]
probs = torch.sigmoid(z_out)
preds = (z_out > 0).int()

loss_hand = F.binary_cross_entropy_with_logits(z_out, y_xor).item()
correct_hand = int((preds == y_xor.int()).sum().item())

print(f"Shapes: X{tuple(X_xor.shape)} -> z1{tuple(z1.shape)} -> h{tuple(h.shape)} -> z_out{tuple(z_out.shape)}")
print(f"Hand-set weights: {correct_hand}/{len(XOR_LIKE)} correct, loss {loss_hand:.4f}\n")
print("  point   y |    z1     z2 |   h1    h2 |  z_out      p  pred")
print("  ----------+--------------+------------+--------------------")
for i, (x1, x2, y) in enumerate(XOR_LIKE):
    print(f"  ({x1},{x2})   {y} | {z1[i,0]:+5.1f}  {z1[i,1]:+5.1f} | "
          f"{h[i,0]:4.1f}  {h[i,1]:4.1f} |  {z_out[i,0]:+5.1f}  {probs[i,0]:.4f}    {preds[i,0].item()}")

# Verify the collapse when ReLU is omitted:
z_no_relu = (X_xor @ W1 + b1) @ W2 + b2
W_eff = W1 @ W2
b_eff = b1 @ W2 + b2
z_collapsed = X_xor @ W_eff + b_eff
print("\nWithout ReLU: W_eff =", W_eff.squeeze().tolist(), "b_eff =", b_eff.tolist())
print("Max diff between two linear layers and collapsed one:", (z_no_relu - z_collapsed).abs().max().item())

# %% [markdown]
# ## 3 · PyTorch basics: autograd, `nn.Module` and the 5-line training loop
#
# In Ch 1.2 you built a scalar `Value` class that recorded operations and ran `.backward()` to fill
# `.grad`. PyTorch does the exact same thing on whole tensors at once. Watch one small example
# before wrapping layers in `nn.Module`:

# %%
w_demo = torch.tensor(2.0, requires_grad=True)
x_demo = torch.tensor(3.0)
b_demo = torch.tensor(-1.0, requires_grad=True)
z_demo = w_demo * x_demo + b_demo          # 2*3 - 1 = 5
loss_demo = (z_demo - 8.0) ** 2            # (5 - 8)^2 = 9
loss_demo.backward()
print(f"z={z_demo.item():.1f}, loss={loss_demo.item():.1f}, d(loss)/dw={w_demo.grad.item():.1f}, d(loss)/db={b_demo.grad.item():.1f}")

# Evaluation and parameter updates happen inside torch.no_grad() so PyTorch does not build a graph:
with torch.no_grad():
    w_demo -= 0.1 * w_demo.grad
print(f"after one manual step: w={w_demo.item():.2f}")

# %% [markdown]
# Now let PyTorch build and train the `2 → 2 → 1` network from random initial weights (fixed seed).
# Notice three things:
#
# 1. `nn.Linear(in_features, out_features)` creates `weight` (stored with shape `[out, in]`, so
#    PyTorch computes `x @ weight.T + bias`) and `bias` (`[out]`), both with `requires_grad=True`.
# 2. The network returns raw **logits** (`z_out`), not probabilities. Passing logits to
#    `F.binary_cross_entropy_with_logits` computes the sigmoid and the log together in the
#    numerically stable form from Lab 1.1's failure playground 7b.
# 3. Every training step is the same 5 lines: forward → loss → `zero_grad()` → `backward()` → `step()`.

# %%
class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim=1):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, x):
        h = F.relu(self.fc1(x))
        return self.fc2(h)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


torch.manual_seed(1)
xor_model = MLP(in_dim=2, hidden_dim=2, out_dim=1)
print("fc1.weight shape:", tuple(xor_model.fc1.weight.shape),
      "fc2.weight shape:", tuple(xor_model.fc2.weight.shape))
print("total parameters:", count_params(xor_model))

optimizer = torch.optim.SGD(xor_model.parameters(), lr=0.1)
xor_history = []

for step in range(2001):
    logits = xor_model(X_xor)                                    # 1. forward
    loss = F.binary_cross_entropy_with_logits(logits, y_xor)     # 2. loss
    xor_history.append(loss.item())
    if step in (0, 200, 500, 1000, 2000):
        with torch.no_grad():
            acc = int(((logits > 0).float() == y_xor).sum().item())
        print(f"step {step:4d}  loss {loss.item():.4f}  correct {acc}/{len(XOR_LIKE)}")
    if step < 2000:
        optimizer.zero_grad()                                    # 3. clear old gradients
        loss.backward()                                          # 4. backprop
        optimizer.step()                                         # 5. update weights

with torch.no_grad():
    probs_learned = torch.sigmoid(xor_model(X_xor)).squeeze()
print("\nLearned predictions:")
for (x1, x2, y), p in zip(XOR_LIKE, probs_learned):
    print(f"  ({x1},{x2}) actual={y}  p={p.item():.4f}  pred={int(p.item() > 0.5)}")

# %% [markdown]
# Plot the loss curve and the learned decision regions as a 2-D grid over `[0, 10] × [0, 10]`.

# %%
try:
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(xor_history)
    ax1.set_xlabel("step"); ax1.set_ylabel("loss"); ax1.set_title("XOR_LIKE loss (SGD, lr=0.1)")

    grid_1d = torch.linspace(0, 10, 101)
    gx1, gx2 = torch.meshgrid(grid_1d, grid_1d, indexing="xy")
    grid_pts = torch.stack([gx1.reshape(-1), gx2.reshape(-1)], dim=1)
    with torch.no_grad():
        grid_p = torch.sigmoid(xor_model(grid_pts)).reshape(gx1.shape)

    ax2.contourf(gx1.numpy(), gx2.numpy(), grid_p.numpy(), levels=[0, 0.5, 1], alpha=0.25)
    ax2.contour(gx1.numpy(), gx2.numpy(), grid_p.numpy(), levels=[0.5], linewidths=1.5)
    for x1, x2, y in XOR_LIKE:
        ax2.scatter(x1, x2, marker="o" if y else "x", s=70, color="black")
    ax2.set_xlim(0, 10); ax2.set_ylim(0, 10)
    ax2.set_xlabel("x1"); ax2.set_ylabel("x2")
    ax2.set_title("Learned decision regions (o = 1, x = 0)")
    plt.tight_layout(); plt.show()
except ImportError:
    print("matplotlib not installed: skip the plot")

# %% [markdown]
# ## 4 · Harder 2-D data: how hidden width controls capacity
#
# Eight points need only two lines. What about **400 points arranged in two interleaved spirals**?
# Below we generate the spirals deterministically and train `2 → H → 1` networks for
# `H = 1, 2, 4, 8, 32`. Here we also swap SGD for **Adam** (`torch.optim.Adam`), which adapts each
# weight's step size automatically and is the default optimizer for neural networks and LLMs.

# %%
def make_spirals(n_per_class=200, turns=1.0, noise=0.08, seed=42):
    g = torch.Generator().manual_seed(seed)
    xs, ys = [], []
    for label in (0, 1):
        t = torch.linspace(0.15, 1.0, n_per_class)
        angle = t * turns * 2 * math.pi + label * math.pi
        r = t
        x1 = r * torch.cos(angle) + noise * torch.randn(n_per_class, generator=g)
        x2 = r * torch.sin(angle) + noise * torch.randn(n_per_class, generator=g)
        xs.append(torch.stack([x1, x2], dim=1))
        ys.append(torch.full((n_per_class, 1), float(label)))
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0)


X_sp, y_sp = make_spirals()
HIDDEN_SIZES = [1, 2, 4, 8, 32]
spiral_rows = []
spiral_models = {}

for h_dim in HIDDEN_SIZES:
    torch.manual_seed(5)
    model = MLP(in_dim=2, hidden_dim=h_dim, out_dim=1)
    opt = torch.optim.Adam(model.parameters(), lr=0.03)
    for _ in range(2000):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model(X_sp), y_sp)
        loss.backward()
        opt.step()
    with torch.no_grad():
        logits = model(X_sp)
        final_loss = F.binary_cross_entropy_with_logits(logits, y_sp).item()
        final_acc = ((logits > 0).float() == y_sp).float().mean().item()
    row = {
        "hidden": h_dim,
        "params": count_params(model),
        "accuracy": round(final_acc, 4),
        "loss": round(final_loss, 4),
    }
    spiral_rows.append(row)
    spiral_models[h_dim] = model
    print(f"hidden={h_dim:2d}  params={row['params']:3d}  acc={final_acc*100:5.1f}%  loss={final_loss:.4f}")

hidden_csv = out_dir() / "hidden-size.csv"
with hidden_csv.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["hidden", "params", "accuracy", "loss"], lineterminator="\n")
    w.writeheader()
    w.writerows(spiral_rows)
print("saved", hidden_csv)

# %%
try:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    hs = [r["hidden"] for r in spiral_rows]
    accs = [r["accuracy"] * 100 for r in spiral_rows]
    axes[0].plot(hs, accs, marker="o")
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks(hs); axes[0].set_xticklabels([str(h) for h in hs])
    axes[0].set_ylim(45, 105)
    axes[0].set_xlabel("hidden units"); axes[0].set_ylabel("train accuracy (%)")
    axes[0].set_title("Capacity vs hidden size")

    g1 = torch.linspace(-1.3, 1.3, 120)
    gx1, gx2 = torch.meshgrid(g1, g1, indexing="xy")
    gpts = torch.stack([gx1.reshape(-1), gx2.reshape(-1)], dim=1)
    for ax, h_dim in zip(axes[1:], [1, 4, 32]):
        with torch.no_grad():
            gp = torch.sigmoid(spiral_models[h_dim](gpts)).reshape(gx1.shape)
        ax.contourf(gx1.numpy(), gx2.numpy(), gp.numpy(), levels=[0, 0.5, 1], alpha=0.25)
        ax.contour(gx1.numpy(), gx2.numpy(), gp.numpy(), levels=[0.5], linewidths=1.2)
        c0 = (y_sp.squeeze() == 0)
        c1 = (y_sp.squeeze() == 1)
        ax.scatter(X_sp[c0, 0], X_sp[c0, 1], s=8, marker="x", color="black", alpha=0.7)
        ax.scatter(X_sp[c1, 0], X_sp[c1, 1], s=8, marker="o", color="black", alpha=0.7)
        acc_pct = next(r["accuracy"] * 100 for r in spiral_rows if r["hidden"] == h_dim)
        ax.set_title(f"hidden={h_dim} ({acc_pct:.1f}%)")
        ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.3)
    plt.tight_layout(); plt.show()
except ImportError:
    print("matplotlib not installed: skip the plot")

# %% [markdown]
# ## 5 · Moving to a GPU: time per training step
#
# Moving a model and its batch to a GPU is `.to(device)` on both. Just as in Lab 0.1, we warm up
# first and call `sync(device)` so the stopwatch waits for the GPU to finish. Compare a tiny
# `2 → 2 → 1` network (batch 8) against a larger `512 → 2048 → 512` MLP (batch 256) — the same
# 4× expansion shape used inside every transformer's feed-forward block.

# %%
def time_train_step(d_in, d_hidden, d_out, batch_size, device, warmup=5, repeats=30):
    torch.manual_seed(0)
    model = MLP(d_in, d_hidden, d_out).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    xb = torch.randn(batch_size, d_in, device=device)
    yb = torch.randn(batch_size, d_out, device=device)

    for _ in range(warmup):
        opt.zero_grad()
        F.mse_loss(model(xb), yb).backward()
        opt.step()
    sync(device)

    times_ms = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        opt.zero_grad()
        F.mse_loss(model(xb), yb).backward()
        opt.step()
        sync(device)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    times_ms.sort()
    return times_ms[len(times_ms) // 2], count_params(model)


machine_name = (
    torch.cuda.get_device_name(0)
    if torch.cuda.is_available()
    else f"{platform.system()} {platform.machine()}"
)
BENCHMARKS = [
    ("tiny_2_2_1",      2,    2,   1,   8),
    ("big_512_2048_512", 512, 2048, 512, 256),
]
speed_rows = []

for label, d_in, d_h, d_out, bs in BENCHMARKS:
    for dev in DEVICES:
        med_ms, n_params = time_train_step(d_in, d_h, d_out, bs, dev)
        row = {
            "machine": machine_name,
            "model": label,
            "d_in": d_in,
            "d_hidden": d_h,
            "d_out": d_out,
            "batch_size": bs,
            "params": n_params,
            "device": dev,
            "ms_per_step": round(med_ms, 3),
        }
        speed_rows.append(row)
        print(f"{label:18s}  params={n_params:9,d}  batch={bs:3d}  {dev:4s}  {med_ms:7.3f} ms/step")

speed_csv = out_dir() / "device-speed.csv"
with speed_csv.open("w", newline="") as f:
    w = csv.DictWriter(
        f,
        fieldnames=["machine", "model", "d_in", "d_hidden", "d_out", "batch_size", "params", "device", "ms_per_step"],
        lineterminator="\n",
    )
    w.writeheader()
    w.writerows(speed_rows)
print("saved", speed_csv)

# %% [markdown]
# ## 6 · Checkpoint
#
# Compare your outputs against the book's reference run (the last digit can differ across PyTorch
# versions and hardware; GPU step times depend on your machine):
#
# - **Hand-set `2 → 2 → 1` on `XOR_LIKE`:** `8/8` correct, loss `0.0367`, `9` parameters.
# - **PyTorch `MLP(2, 2, 1)` on `XOR_LIKE` (`seed=1`, SGD `lr=0.1`):**
#
# ```text
# step    0  loss 0.7375  correct 6/8
# step  200  loss 0.1573  correct 8/8
# step  500  loss 0.0493  correct 8/8
# step 1000  loss 0.0195  correct 8/8
# step 2000  loss 0.0082  correct 8/8
# ```
#
# - **Two interleaved spirals (`400` points, `seed=5`, Adam `lr=0.03`; one seed, so the values for
#   2, 4 and 8 units change with other seeds):**
#
# ```text
# hidden= 1  params=  5  acc= 59.0%  loss=0.5829
# hidden= 2  params=  9  acc= 76.0%  loss=0.4106
# hidden= 4  params= 17  acc= 96.2%  loss=0.0855
# hidden= 8  params= 33  acc= 98.8%  loss=0.0246
# hidden=32  params=129  acc=100.0%  loss=0.0005
# ```
#
# - **Device speed:** on a GPU, the tiny `2 → 2 → 1` step is *slower* than on CPU (launch
#   overhead), while the `512 → 2048 → 512` step (batch 256) is *faster* than on CPU.

# %% [markdown]
# ## 7 · Explore
#
# Change one knob at a time and write one sentence on what changed and why.
#
# | Knob | Try | Question |
# | --- | --- | --- |
# | hidden size | `hidden=16` and `hidden=64` on the spirals | How does accuracy change beyond `32`? Does training take noticeably longer? |
# | depth | add a second hidden layer (`2 → 8 → 8 → 1`) on the spirals | Compare its accuracy and parameter count against the wider single-layer `2 → 32 → 1`. |
# | activation | replace `F.relu` with `torch.sigmoid` and `torch.tanh` on `XOR_LIKE` and spirals | Which trains fastest? Which struggles when you also change the random seed? |
# | optimizer | train the `hidden=32` spiral network with `SGD(lr=0.03)` and `SGD(lr=0.3)` vs `Adam(lr=0.03)` | Why does Adam reach low loss in fewer steps without careful learning-rate tuning? |
# | learning rate | try `lr=0.001`, `lr=0.1`, `lr=1.0` on `XOR_LIKE` with SGD | Where is the useful range, and what happens above it? |

# %%
# your experiments here

# %% [markdown]
# ## 8 · Failure playground
#
# Four networks below are broken in the ways PyTorch code most often breaks. For each: run it,
# read the symptom, find the cause, and fix it. Hints are in Review 1.3; answers are not.

# %% [markdown]
# ### 8a · The activation removed
#
# A colleague simplifies the network by dropping `ReLU` between the two `nn.Linear` layers.

# %%
torch.manual_seed(1)
linear_only = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 1))
opt_a = torch.optim.SGD(linear_only.parameters(), lr=0.1)
for step in range(2000):
    opt_a.zero_grad()
    loss_a = F.binary_cross_entropy_with_logits(linear_only(X_xor), y_xor)
    loss_a.backward()
    opt_a.step()

with torch.no_grad():
    logits_a = linear_only(X_xor)
    acc_a = int(((logits_a > 0).float() == y_xor).sum().item())
    final_loss_a = F.binary_cross_entropy_with_logits(logits_a, y_xor).item()
print(f"8a (no activation): correct {acc_a}/{len(XOR_LIKE)}, loss {final_loss_a:.4f}")

# %% [markdown]
# Symptom: two layers, 9 parameters, zero errors — yet the loss is stuck at **0.6931**, identical
# to Lab 1.1's single neuron. Why did adding a hidden layer buy nothing here? Prove it by multiplying
# the two weight matrices together.

# %% [markdown]
# ### 8b · `optimizer.zero_grad()` forgotten
#
# A colleague deletes the "boring boilerplate line" `optimizer.zero_grad()` from the loop.

# %%
torch.manual_seed(1)
model_b = MLP(2, 2, 1)
opt_b = torch.optim.SGD(model_b.parameters(), lr=0.1)
for step in range(201):
    loss_b = F.binary_cross_entropy_with_logits(model_b(X_xor), y_xor)
    loss_b.backward()
    grad_sum = sum(p.grad.norm().item() for p in model_b.parameters())
    opt_b.step()
    if step in (0, 1, 2, 5, 20, 50, 100, 200):
        print(f"8b step {step:3d}  loss {loss_b.item():.4f}  sum(||grad||) {grad_sum:7.2f}")

# %% [markdown]
# Symptom: the summed gradient norm jumps up in the first 20 steps and then stays high (near 5),
# while the loss stalls around 0.5 instead of settling toward zero. Why does PyTorch *add* new gradients into `.grad` by
# default instead of overwriting them? (Hint: Ch 1.2's "gradients add", and Vol 5's gradient
# accumulation.)

# %% [markdown]
# ### 8c · Dead ReLUs from a learning rate too high
#
# A colleague uses a wide hidden layer (16 ReLU units) on `XOR_LIKE` and sets `lr = 2.0`.

# %%
torch.manual_seed(0)
model_c = MLP(2, 16, 1)
opt_c = torch.optim.SGD(model_c.parameters(), lr=2.0)
for step in range(200):
    opt_c.zero_grad()
    loss_c = F.binary_cross_entropy_with_logits(model_c(X_xor), y_xor)
    loss_c.backward()
    opt_c.step()

with torch.no_grad():
    h_c = F.relu(model_c.fc1(X_xor))                 # shape [8, 16]
    dead_mask = h_c.max(dim=0).values == 0           # True if unit outputs 0 on all 8 inputs
    n_dead = int(dead_mask.sum().item())
    final_loss_c = F.binary_cross_entropy_with_logits(model_c(X_xor), y_xor).item()
print(f"8c (lr=2.0): dead hidden units = {n_dead}/16 ({100 * n_dead / 16:.0f}%), loss = {final_loss_c:.4f}")

# %% [markdown]
# Symptom: the loss freezes at `0.6931` and all (or nearly all) hidden units output `0` on every
# input point. Inspect `model_c.fc1.bias` and `model_c.fc1.weight`: why do those units not
# recover on later steps once they die? Which changes prevent this? Test each one before you claim it.

# %% [markdown]
# ### 8d · The shape mismatch
#
# A very common bug in PyTorch code: two layers whose dimensions do not agree.

# %%
bad_layer = nn.Linear(3, 4)
try:
    out = bad_layer(X_xor)
except RuntimeError as e:
    print("8d RuntimeError:", e)

# %% [markdown]
# Symptom: a `RuntimeError` mentioning two matrix shapes. Read the numbers in the error message:
# where did `(8x2)` come from, where did `(3x4)` come from (even though `bad_layer.weight.shape` is
# `(4, 3)`!), and which single number fixes the layer so it accepts `X_xor`?

# %%
print(
    "Versions tested:",
    f"Python {platform.python_version()},",
    f"PyTorch {torch.__version__},",
    end=" ",
)
try:
    import matplotlib
    print(f"matplotlib {matplotlib.__version__},", end=" ")
except ImportError:
    pass
print(f"{platform.system()} {platform.machine()} ({', '.join(DEVICES)})")
