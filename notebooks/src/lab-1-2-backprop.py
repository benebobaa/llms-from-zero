# %% [markdown]
# # Lab 1.2 · Build a tiny autograd engine
#
# **Goal:** build a scalar automatic differentiation engine (`Value` with `backward()`) from
# scratch in plain Python, check its gradients against numerical slopes, retrain the Lab 1.1
# neuron with backpropagation, measure how step time scales with the number of inputs for both
# methods, and diagnose three classic backpropagation bugs.
#
# **Runs on:** any laptop, CPU only, in under a minute. Python 3.10+; `matplotlib` for the plots.
#
# **Versions tested:** see the last cell's output (it prints them).

# %% [markdown]
# ## 1 · Predict first
#
# Before running any code, write down your answers to three questions:
#
# 1. For the student in Ch 1.1 (`x1 = 6`, `x2 = 7.5`, `y = 1`, `w1 = 1.1`, `w2 = 0.8`,
#    `b = −10.5`), the neuron outputs `p ≈ 0.891`. Should `dL/dw1`, `dL/dw2` and `dL/db` be
#    **positive** or **negative**? Which of `dL/dw1` and `dL/dw2` should be larger in size?
# 2. If you train the Lab 1.1 neuron from `(0, 0, 0)` for 3000 steps at `lr = 0.1` using
#    backpropagation instead of numerical nudging, should you reach the **same** final weights
#    (`w1 ≈ +1.116`, `w2 ≈ +0.826`, `b ≈ −10.459`), or slightly different ones?
# 3. For a neuron with `n` inputs on 64 examples, how will the time for **one training step**
#    grow with `n` for numerical gradients versus backpropagation? At `n = 512`, roughly how
#    many times faster do you expect backpropagation to be?

# %% [markdown]
# ## 2 · Build a tiny autograd engine
#
# Each `Value` wraps one scalar number (`data`), stores the gradient of the final loss with
# respect to itself (`grad`), remembers which `Value`s produced it (`_prev`), and holds a small
# function `_backward(grad)` that pushes its incoming gradient `grad` back to its inputs by
# multiplying by the local derivative.
#
# Two details do most of the real work:
#
# - Every `_backward` uses **`+=`**, not `=`, so gradients add whenever a value is used more than
#   once in a graph.
# - `backward()` sorts the graph in **topological order** first, then walks it in reverse so a
#   node's `_backward` never runs until every node that depends on it has finished adding to its
#   `grad`.

# %%
import math


class Value:
    def __init__(self, data, _children=(), _op="", label=""):
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda grad: None
        self._prev = tuple(_children)
        self._op = _op
        self.label = label

    def __repr__(self):
        name = f"{self.label}=" if self.label else ""
        return f"Value({name}data={self.data:.6f}, grad={self.grad:.6f})"

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward(grad):
            self.grad += 1.0 * grad
            other.grad += 1.0 * grad

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward(grad):
            self.grad += other.data * grad
            other.grad += self.data * grad

        out._backward = _backward
        return out

    def __pow__(self, other):
        assert isinstance(other, (int, float)), "power supports int/float exponents only"
        out = Value(self.data ** other, (self,), f"**{other}")

        def _backward(grad):
            self.grad += other * (self.data ** (other - 1)) * grad

        out._backward = _backward
        return out

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-other)

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __rsub__(self, other):
        return Value(other) + (-self)

    def __truediv__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return self * (other ** -1)

    def __rtruediv__(self, other):
        return Value(other) * (self ** -1)

    def exp(self):
        e = math.exp(self.data)
        out = Value(e, (self,), "exp")

        def _backward(grad):
            self.grad += e * grad

        out._backward = _backward
        return out

    def log(self):
        out = Value(math.log(self.data), (self,), "log")

        def _backward(grad):
            self.grad += (1.0 / self.data) * grad

        out._backward = _backward
        return out

    def sigmoid(self):
        s = 1.0 / (1.0 + math.exp(-self.data))
        out = Value(s, (self,), "sigmoid")

        def _backward(grad):
            self.grad += s * (1.0 - s) * grad

        out._backward = _backward
        return out

    def backward(self):
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)
        self.grad = 1.0
        for v in reversed(topo):
            v._backward(v.grad)


print("Value class ready.")

# %% [markdown]
# ## 3 · Work the Ch 1.1 student by hand and check every gradient
#
# Take the single student from Ch 1.1's anatomy diagram: `x1 = 6.0` hours studied, `x2 = 7.5`
# hours slept, label `y = 1` (passed), with `w1 = 1.1`, `w2 = 0.8`, `b = −10.5`.
#
# Run one forward pass, then one call to `loss.backward()`, and inspect both the forward values
# and the gradients at every intermediate node.

# %%
x1 = Value(6.0, label="x1")
x2 = Value(7.5, label="x2")
w1 = Value(1.1, label="w1")
w2 = Value(0.8, label="w2")
b = Value(-10.5, label="b")

p1 = w1 * x1; p1.label = "p1=w1*x1"
p2 = w2 * x2; p2.label = "p2=w2*x2"
s = p1 + p2; s.label = "s=p1+p2"
z = s + b; z.label = "z=s+b"
p = z.sigmoid(); p.label = "p=sig(z)"
lp = p.log(); lp.label = "lp=log(p)"
loss_one = -lp; loss_one.label = "L=-log(p)"

loss_one.backward()

nodes = [x1, x2, w1, w2, b, p1, p2, s, z, p, lp, loss_one]
print(f"{'node':12s} {'data':>11s} {'grad (dL/dnode)':>16s}")
print("-" * 41)
for n in nodes:
    print(f"{n.label:12s} {n.data:11.6f} {n.grad:16.6f}")

print(f"\nCheck shortcut dL/dz = p - y:  p - 1 = {p.data - 1.0:.6f},  z.grad = {z.grad:.6f}")

# %% [markdown]
# Now verify our autograd engine with a **numerical gradient check**. For every input `x_i`,
# compare the backprop gradient `g_bp` with the centred finite difference
# `g_num = (f(x_i + h) − f(x_i − h)) / (2h)`, and compute the relative error:
#
# `rel_err = |g_bp − g_num| / max(|g_bp|, |g_num|, 1e-8)`
#
# A healthy autograd engine matches numerical slopes to `1e-9` or better on smooth functions.

# %%
import random


def grad_check(fn, raw_inputs, names=None, h=1e-5):
    vals = [Value(v) for v in raw_inputs]
    out = fn(vals)
    out.backward()
    bp_grads = [v.grad for v in vals]

    num_grads = []
    for i in range(len(raw_inputs)):
        up = list(raw_inputs); up[i] += h
        down = list(raw_inputs); down[i] -= h
        f_up = fn([Value(v) for v in up]).data
        f_down = fn([Value(v) for v in down]).data
        num_grads.append((f_up - f_down) / (2.0 * h))

    max_rel = 0.0
    for i, (g_bp, g_num) in enumerate(zip(bp_grads, num_grads)):
        rel = abs(g_bp - g_num) / max(abs(g_bp), abs(g_num), 1e-8)
        max_rel = max(max_rel, rel)
        if names is not None:
            print(f"  {names[i]:4s}  backprop {g_bp:+.8f}   numerical {g_num:+.8f}   rel_err {rel:.2e}")
    return max_rel


def hand_loss_fn(params):
    w1_, w2_, b_ = params
    z_ = w1_ * 6.0 + w2_ * 7.5 + b_
    return -(z_.sigmoid().log())


print("Gradient check on the Ch 1.1 worked student:")
hand_rel = grad_check(hand_loss_fn, [1.1, 0.8, -10.5], names=["w1", "w2", "b"])
print(f"max relative error: {hand_rel:.2e}\n")


def messy_expression(vals):
    # Uses +, -, *, /, **, exp, log, sigmoid, and reuses inputs multiple times
    a, b_, c = vals
    u = a * a + a * b_ - c
    v = (u * 0.3).sigmoid() + (b_ * 0.2).exp()
    return (v * v).log() / (a * a + 1.0)


rng = random.Random(42)
worst = 0.0
for trial in range(5):
    xs = [rng.uniform(-2.0, 2.0) for _ in range(3)]
    rel = grad_check(messy_expression, xs)
    worst = max(worst, rel)
    print(f"random trial {trial + 1}  inputs {[round(x, 3) for x in xs]}  max_rel_err {rel:.2e}")
print(f"worst relative error across 5 random trials: {worst:.2e}")

# %% [markdown]
# ## 4 · Retrain the Lab 1.1 neuron with backpropagation
#
# Same 20 students, same starting weights `(0, 0, 0)`, same `lr = 0.1`, same 3000 steps. The
# only change is how we get the gradients: one call to `loss.backward()` instead of 6 separate
# loss evaluations.

# %%
STUDENTS = [
    (1.0, 8.0, 0), (2.0, 5.0, 0), (2.5, 9.0, 0), (3.0, 3.0, 0), (3.5, 7.0, 0),
    (4.0, 4.5, 0), (4.5, 8.5, 1), (5.0, 2.0, 0), (5.0, 7.0, 1), (5.5, 4.0, 0),
    (6.0, 7.5, 1), (6.0, 3.0, 0), (6.5, 5.5, 1), (7.0, 2.5, 0), (7.0, 8.0, 1),
    (7.5, 4.5, 1), (8.0, 6.0, 1), (8.5, 3.0, 1), (9.0, 7.0, 1), (3.0, 9.5, 1),
]


def loss_bp(w1, w2, b, data=STUDENTS):
    total = Value(0.0)
    for x1, x2, y in data:
        p = (w1 * x1 + w2 * x2 + b).sigmoid()
        term = -(p.log()) if y == 1 else -((1.0 - p).log())
        total = total + term
    return total / len(data)


def accuracy_bp(w1, w2, b, data=STUDENTS):
    right = 0
    for x1, x2, y in data:
        z = w1.data * x1 + w2.data * x2 + b.data
        p = 1.0 / (1.0 + math.exp(-z))
        right += int((p > 0.5) == bool(y))
    return right, len(data)


def train_bp(start=(0.0, 0.0, 0.0), lr=0.1, steps=3000, every=500, data=STUDENTS, zero_grad=True):
    w1, w2, b = [Value(v) for v in start]
    params = [w1, w2, b]
    history = []
    for step in range(steps + 1):
        if zero_grad:
            for p in params:
                p.grad = 0.0
        L = loss_bp(w1, w2, b, data=data)
        history.append(L.data)
        if step % every == 0:
            r, n = accuracy_bp(w1, w2, b, data=data)
            print(f"step {step:5d}  loss {L.data:.4f}  correct {r}/{n}  "
                  f"w1 {w1.data:+.3f}  w2 {w2.data:+.3f}  b {b.data:+.3f}")
        if step < steps:
            L.backward()
            for p in params:
                p.data -= lr * p.grad
    return [p.data for p in params], history


learned_bp, history_bp = train_bp(start=(0.0, 0.0, 0.0), lr=0.1, steps=3000)

# %% [markdown]
# ## 5 · Checkpoint
#
# Compare the lines above with Lab 1.1's checkpoint:
#
# - `step 0`: loss `0.6931`, `10/20`, `(0, 0, 0)`
# - `step 500`: loss `0.4112`, `19/20`, `w1 +0.427  w2 +0.265  b -3.490`
# - `step 1000`: loss `0.3158`, `20/20`, `w1 +0.634  w2 +0.442  b -5.644`
# - `step 3000`: loss `0.1928`, `20/20`, `w1 +1.116  w2 +0.826  b -10.459`
#
# Every number matches Lab 1.1 to three decimal places: backpropagation computes the **same**
# gradients as nudging, without nudging each weight one at a time.

# %% [markdown]
# ## 6 · Measure: numerical gradient vs backpropagation as the number of inputs grows
#
# With 3 parameters, nudging feels instant. Now scale a single neuron to `n = 2, 8, 32, 128, 512`
# inputs (`n + 1` parameters including the bias) on 64 random examples, and time one training
# step for both methods.
#
# To keep the comparison fair, the numerical gradient uses plain Python floats (no `Value`
# object overhead at all), while backpropagation uses our pure-Python `Value` class, running
# `backward()` per example and letting `+=` accumulate the average gradient into each weight.

# %%
import csv
import time


def make_dataset(n_inputs, n_examples=64, seed=42):
    r = random.Random(seed + n_inputs)
    scale = 1.0 / math.sqrt(n_inputs)
    data = []
    for _ in range(n_examples):
        xs = [r.gauss(0.0, scale) for _ in range(n_inputs)]
        y = 1 if sum(xs) > 0 else 0
        data.append((xs, y))
    return data


def float_loss(weights, bias, data):
    total = 0.0
    for xs, y in data:
        z = bias
        for w, x in zip(weights, xs):
            z += w * x
        p = 1.0 / (1.0 + math.exp(-z))
        total += -math.log(p) if y == 1 else -math.log(1.0 - p)
    return total / len(data)


def step_numerical(weights, bias, data, lr=0.1, h=1e-5):
    n = len(weights)
    w_grads = []
    for i in range(n):
        orig = weights[i]
        weights[i] = orig + h
        up = float_loss(weights, bias, data)
        weights[i] = orig - h
        down = float_loss(weights, bias, data)
        weights[i] = orig
        w_grads.append((up - down) / (2.0 * h))
    b_grad = (float_loss(weights, bias + h, data) - float_loss(weights, bias - h, data)) / (2.0 * h)
    for i in range(n):
        weights[i] -= lr * w_grads[i]
    return weights, bias - lr * b_grad


def step_backprop(weights, bias, data, lr=0.1):
    for w in weights:
        w.grad = 0.0
    bias.grad = 0.0
    inv_n = 1.0 / len(data)
    total_loss = 0.0
    for xs, y in data:
        z = bias
        for w, x in zip(weights, xs):
            z = z + w * x
        p = z.sigmoid()
        term = (-(p.log()) if y == 1 else -((1.0 - p).log())) * inv_n
        total_loss += term.data
        term.backward()
    for w in weights:
        w.data -= lr * w.grad
    bias.data -= lr * bias.grad
    return total_loss


def time_method(fn, repeats=3):
    fn()  # warm-up
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return times[len(times) // 2]


def run_benchmark(input_sizes=(2, 8, 32, 128, 512), n_examples=64):
    rows = []
    print(f"{'n':>5s}  {'params':>6s}  {'numerical (ms)':>15s}  {'backprop (ms)':>14s}  {'speedup':>9s}")
    print("-" * 58)
    for n in input_sizes:
        data = make_dataset(n, n_examples)
        repeats = 5 if n <= 32 else 3

        w_num = [0.0] * n
        b_num = 0.0

        def run_num():
            nonlocal w_num, b_num
            w_num, b_num = step_numerical(w_num, b_num, data)

        num_ms = time_method(run_num, repeats=repeats)

        w_bp = [Value(0.0) for _ in range(n)]
        b_bp = Value(0.0)

        def run_bp():
            step_backprop(w_bp, b_bp, data)

        bp_ms = time_method(run_bp, repeats=repeats)

        ratio = num_ms / bp_ms
        rows.append({
            "n_inputs": n,
            "n_params": n + 1,
            "n_examples": n_examples,
            "numerical_ms": round(num_ms, 3),
            "backprop_ms": round(bp_ms, 3),
            "speedup": round(ratio, 2),
        })
        print(f"{n:5d}  {n + 1:6d}  {num_ms:15.3f}  {bp_ms:14.3f}  {ratio:8.2f}x")
    return rows


bench_rows = run_benchmark()

with open("step-time.csv", "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["n_inputs", "n_params", "n_examples", "numerical_ms", "backprop_ms", "speedup"],
    )
    writer.writeheader()
    writer.writerows(bench_rows)
print("\nsaved step-time.csv,", len(bench_rows), "rows")

# %%
try:
    import matplotlib.pyplot as plt

    ns = [r["n_inputs"] for r in bench_rows]
    num_t = [r["numerical_ms"] for r in bench_rows]
    bp_t = [r["backprop_ms"] for r in bench_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(ns, num_t, marker="o", label="numerical gradient (floats)")
    ax1.plot(ns, bp_t, marker="s", label="backprop (Value)")
    ax1.set_xlabel("number of inputs n")
    ax1.set_ylabel("ms per training step (64 examples)")
    ax1.set_title("Linear scale")
    ax1.legend()

    ax2.plot(ns, num_t, marker="o", label="numerical gradient (floats)")
    ax2.plot(ns, bp_t, marker="s", label="backprop (Value)")
    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xlabel("number of inputs n (log2)")
    ax2.set_ylabel("ms per training step (log)")
    ax2.set_title("Log-log scale (slopes show scaling)")
    ax2.legend()

    plt.tight_layout()
    plt.show()
except ImportError:
    print("matplotlib not installed: skip the plot (pip install matplotlib)")

# %% [markdown]
# ## 7 · Explore
#
# Change one knob at a time and answer the question next to it.
#
# | Knob | Try | Question |
# | --- | --- | --- |
# | `h` in `grad_check` | `1e-1`, `1e-3`, `1e-5`, `1e-12`, `1e-15` | Why does the relative error get *worse* at both ends (too big **and** too small)? |
# | sigmoid chain depth | `depth = 1, 4, 8, 16, 32` using the helper below | By what factor does `dy/dx` shrink per extra sigmoid layer? Why can it never exceed `0.25` per layer? |
# | learning rate | `train_bp(lr=0.05)`, `0.5`, `1.0` | Does `train_bp` hit the same instability at `lr = 1.0` as Lab 1.1? Why does backprop not fix a bad learning rate? |

# %%
# Helper for the sigmoid-chain experiment: pass x through `depth` sigmoids in a row
def sigmoid_chain_grad(depth, x0=0.0):
    x = Value(x0)
    y = x
    for _ in range(depth):
        y = y.sigmoid()
    y.backward()
    return y.data, x.grad


for d in (1, 4, 8, 16, 32):
    out_val, g = sigmoid_chain_grad(d, x0=0.0)
    print(f"depth {d:2d}  output {out_val:.6f}  dy/dx {g:.3e}")

# The h sweep (quoted in Ch 1.2): relative error of the numerical check vs backprop
for h in (1e-1, 1e-3, 1e-5, 1e-12, 1e-15):
    print(f"h={h:.0e}  rel_err={grad_check(hand_loss_fn, [1.1, 0.8, -10.5], h=h):.2e}")

# Try the learning-rate experiments here.

# %% [markdown]
# ## 8 · Failure playground
#
# Three broken runs below mirror bugs that hit real autograd code. For each one: run the cell,
# read the symptom, diagnose the cause, and verify your fix. Hints are in Review 1.2; answers
# are not.

# %% [markdown]
# ### 8a · The forgotten zero-grad
#
# We add the extra student `(2.0, 2.0, 1)` from Lab 1.1 Explore so the loss has a real finite
# minimum, and train at `lr = 0.1` — except we forget to reset `p.grad = 0.0` before each step.

# %%
STUDENTS_WITH_OUTLIER = STUDENTS + [(2.0, 2.0, 1)]

print("With zero_grad=False (the bug):")
try:
    train_bp(start=(0.0, 0.0, 0.0), lr=0.1, steps=400, every=50,
             data=STUDENTS_WITH_OUTLIER, zero_grad=False)
except Exception as e:
    print("CRASH:", type(e).__name__, e)

# %% [markdown]
# Symptom: the loss drops quickly to `0.4863` at step 50, then climbs all the way back to
# `0.6844` at step 150, falls again, and swings back to `12/21` correct at step 300 — never
# settling. Run the same call with `zero_grad=True` to compare. Why do the weights overshoot
# the bottom of the valley and swing back and forth like a pendulum? Print `w1.grad`, `w2.grad`,
# `b.grad` on steps 0, 1, 2 to verify your diagnosis.

# %% [markdown]
# ### 8b · Overwriting instead of adding in `__mul__`
#
# Someone writes `=` instead of `+=` inside `__mul__`'s `_backward`.

# %%
class BrokenMulValue(Value):
    def __mul__(self, other):
        other = other if isinstance(other, Value) else BrokenMulValue(other)
        out = BrokenMulValue(self.data * other.data, (self, other), "*")

        def _backward(grad):
            self.grad = other.data * grad   # <-- bug: '=' instead of '+='
            other.grad = self.data * grad   # <-- bug: '=' instead of '+='

        out._backward = _backward
        return out


x_ok = Value(3.0)
(x_ok * x_ok).backward()

x_bad = BrokenMulValue(3.0)
(x_bad * x_bad).backward()

h = 1e-5
num_slope = ((3.0 + h) ** 2 - (3.0 - h) ** 2) / (2.0 * h)
rel_err = abs(x_bad.grad - num_slope) / max(abs(x_bad.grad), abs(num_slope), 1e-8)

print("x * x at x = 3.0:")
print(f"  numerical slope:      {num_slope:.6f}")
print(f"  working Value grad:   {x_ok.grad:.6f}")
print(f"  BrokenMulValue grad:  {x_bad.grad:.6f}   (relative error {rel_err:.2e})")

# %% [markdown]
# Symptom: `BrokenMulValue` passes a test on `a * b` when `a` and `b` are distinct nodes, yet
# fails `grad_check` on `x * x` with a 50% error. Trace both lines of `_backward(grad)` when
# `self` and `other` point to the same object. Can this same bug also fail even when `a` and
# `b` are different objects? Construct a two-line example using `a`, `b`, and `c`.

# %% [markdown]
# ### 8c · Backward in the wrong order (no topological sort)
#
# Instead of sorting the graph topologically, someone walks backward breadth-first with a queue,
# visiting each node the first time they reach it.

# %%
from collections import deque


def backward_no_topo(root):
    root.grad = 1.0
    queue = deque([root])
    seen = {root}
    while queue:
        v = queue.popleft()
        v._backward(v.grad)
        for child in v._prev:
            if child not in seen:
                seen.add(child)
                queue.append(child)


def diamond_graph():
    x = Value(2.0, label="x")
    a = x + 1.0; a.label = "a=x+1"
    b = a * 3.0; b.label = "b=3*a"
    out = a * b; out.label = "out=a*b"
    return x, a, b, out


x1, a1, b1, out1 = diamond_graph()
out1.backward()

x2, a2, b2, out2 = diamond_graph()
backward_no_topo(out2)

h = 1e-5
f_num = lambda t: (t + 1.0) * (3.0 * (t + 1.0))
num_d = (f_num(2.0 + h) - f_num(2.0 - h)) / (2.0 * h)
rel_err = abs(x2.grad - num_d) / max(abs(x2.grad), abs(num_d), 1e-8)

print(f"out = (x + 1) * (3 * (x + 1)) at x = 2.0  (out = {out1.data:.1f}):")
print(f"  numerical slope:        {num_d:.6f}")
print(f"  topological backward(): x.grad = {x1.grad:.6f},  a.grad = {a1.grad:.6f}")
print(f"  wrong-order backward:   x.grad = {x2.grad:.6f},  a.grad = {a2.grad:.6f}  (rel_err {rel_err:.2e})")

# %% [markdown]
# Symptom: `a.grad` ends up with the right number (`18.0`), yet `x.grad` is only half of what it
# should be (`9.0` instead of `18.0`). Draw the four nodes (`x`, `a`, `b`, `out`) and list the
# exact order in which `backward_no_topo` calls `_backward`. Why did `a.grad` end up right
# while `x.grad` ended up wrong?

# %%
import platform

print("Versions tested:", f"Python {platform.python_version()} on {platform.system()} {platform.machine()}")
try:
    import matplotlib
    print("matplotlib", matplotlib.__version__)
except ImportError:
    pass
