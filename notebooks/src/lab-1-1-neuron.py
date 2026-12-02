# %% [markdown]
# # Lab 1.1 · A single neuron
#
# **Goal:** build one artificial neuron from plain Python, set its weights by hand, then let it
# learn the weights itself by nudging them downhill on a loss. No libraries for the neuron itself:
# every multiplication is visible.
#
# **Runs on:** any laptop, CPU only, in under a minute. Python 3.10+; `matplotlib` for the plots.
#
# **Versions tested:** see the last cell's output (it prints them).
#
# The data: 20 students. For each one we know how many hours they studied and slept before an
# exam, and whether they passed. Can one neuron learn to predict "passed" from those two numbers?

# %%
import math

# (hours studied, hours slept, passed: 1 = yes, 0 = no)
STUDENTS = [
    (1.0, 8.0, 0), (2.0, 5.0, 0), (2.5, 9.0, 0), (3.0, 3.0, 0), (3.5, 7.0, 0),
    (4.0, 4.5, 0), (4.5, 8.5, 1), (5.0, 2.0, 0), (5.0, 7.0, 1), (5.5, 4.0, 0),
    (6.0, 7.5, 1), (6.0, 3.0, 0), (6.5, 5.5, 1), (7.0, 2.5, 0), (7.0, 8.0, 1),
    (7.5, 4.5, 1), (8.0, 6.0, 1), (8.5, 3.0, 1), (9.0, 7.0, 1), (3.0, 9.5, 1),
]
print(len(STUDENTS), "students,", sum(s[2] for s in STUDENTS), "passed")

# %% [markdown]
# ## 1 · Predict first
#
# Before running anything, write down your answers:
#
# 1. A neuron with every weight and the bias at **0** outputs the same number for every student.
#    Which number? (Hint: what is `sigmoid(0)`?)
# 2. If we call an output above 0.5 "passed", how many of the 20 will that neuron get right?
# 3. Look at the data. Roughly which straight line in the (studied, slept) plane separates the
#    passes from the fails? Do you think one straight line can get all 20 right?

# %% [markdown]
# ## 2 · Build the neuron
#
# A neuron does two things:
#
# 1. **Weighted sum:** `z = w1·x1 + w2·x2 + b`. Each input is multiplied by its weight (how much
#    that input matters, and in which direction), and the bias `b` shifts the result.
# 2. **Activation:** squash `z` into a number between 0 and 1 with the sigmoid,
#    `σ(z) = 1 / (1 + e^(−z))`, read as "how sure the neuron is that this student passed".

# %%
def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))


def neuron(w1, w2, b, studied, slept):
    z = w1 * studied + w2 * slept + b     # weighted sum
    return sigmoid(z)                     # activation


def accuracy(w1, w2, b, data=STUDENTS):
    right = sum((neuron(w1, w2, b, x1, x2) > 0.5) == bool(y) for x1, x2, y in data)
    return right, len(data)


for z in (-6, -2, 0, 2, 6):
    print(f"sigmoid({z:+d}) = {sigmoid(z):.4f}")
print("all-zero neuron:", accuracy(0, 0, 0))

# %% [markdown]
# Check your prediction 1 and 2 against the output above.
#
# Now set the weights **by hand**. Studying should help (positive `w1`), sleep should help a
# bit (smaller positive `w2`), and the bias sets how much effort it takes in total. Try a few
# values until you get at least 18 right. The interactive explorer in Ch 1.1 does the same with
# sliders.

# %%
w1, w2, b = 1.0, 0.6, -9.0      # ← change these
print("hand-tuned:", accuracy(w1, w2, b))

# %% [markdown]
# ## 3 · A loss: one number that says how wrong we are
#
# Accuracy only changes when a prediction crosses 0.5, so small weight changes usually leave it
# exactly the same: it gives no hint about which direction is better. Learning needs a smooth
# score instead. The standard one for yes/no predictions is the **binary cross-entropy**:
#
# `loss = − average over students of [ y·log(p) + (1 − y)·log(1 − p) ]`
#
# where `p` is the neuron's output and `y` the true label. If a student passed (`y = 1`) the
# loss is `−log(p)`: near 0 when `p ≈ 1`, huge when `p ≈ 0`. Being confidently wrong costs most.

# %%
def loss(w1, w2, b, data=STUDENTS):
    total = 0.0
    for x1, x2, y in data:
        p = neuron(w1, w2, b, x1, x2)
        total += -(y * math.log(p) + (1 - y) * math.log(1 - p))
    return total / len(data)


print(f"all-zero loss:   {loss(0, 0, 0):.4f}   (= log 2 = {math.log(2):.4f}: a coin flip)")
print(f"hand-tuned loss: {loss(w1, w2, b):.4f}")

# %% [markdown]
# ## 4 · Learning: nudge every weight downhill
#
# For each weight, ask: *if I increase it a tiny bit, does the loss go up or down, and how fast?*
# That rate is the **gradient**. Measure it directly: compute the loss a little to the left and a
# little to the right, `(loss(w + h) − loss(w − h)) / 2h`. Then move every weight a small step
# against its gradient. The step size is the **learning rate**.
#
# This "measure by nudging" method is slow (two loss computations per weight per step) but
# honest. Ch 1.2 derives the same gradients exactly, with calculus, in one pass: backpropagation.

# %%
def numerical_gradient(params, data=STUDENTS, h=1e-5):
    grads = []
    for i in range(len(params)):
        up = list(params); up[i] += h
        down = list(params); down[i] -= h
        grads.append((loss(*up, data=data) - loss(*down, data=data)) / (2 * h))
    return grads


def train(params, lr=0.1, steps=3000, every=500, quiet=False, data=STUDENTS):
    params = list(params)
    history = []
    for step in range(steps + 1):
        current = loss(*params, data=data)
        history.append(current)
        if not quiet and step % every == 0:
            r, n = accuracy(*params, data=data)
            print(f"step {step:5d}  loss {current:.4f}  correct {r}/{n}  "
                  f"w1 {params[0]:+.3f}  w2 {params[1]:+.3f}  b {params[2]:+.3f}")
        if step < steps:
            g = numerical_gradient(params, data=data)
            params = [p - lr * gi for p, gi in zip(params, g)]
    return params, history


learned, history = train([0.0, 0.0, 0.0], lr=0.1, steps=3000)

# %% [markdown]
# ## 5 · Checkpoint
#
# With the starting weights `(0, 0, 0)`, `lr = 0.1` and 3000 steps, your output should match
# these lines (measured for this book; the last digit may differ between machines):
#
# ```
# step     0  loss 0.6931  correct 10/20  w1 +0.000  w2 +0.000  b +0.000
# step   500  loss 0.4112  correct 19/20  w1 +0.427  w2 +0.265  b -3.490
# step  1000  loss 0.3158  correct 20/20  w1 +0.634  w2 +0.442  b -5.644
# step  3000  loss 0.1928  correct 20/20  w1 +1.116  w2 +0.826  b -10.459
# ```
#
# - The loss starts at **0.6931** (a coin flip) and keeps falling, more and more slowly.
# - All 20 are right from about step 780 on: one straight line *can* separate this class.
# - `w1` and `w2` are positive (studying and sleep both help, studying a bit more) and `b` is
#   negative (it takes effort to pass). The learned ratio `w2/w1 ≈ 0.74` is close to the 0.6
#   you may have picked by hand.

# %%
try:
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(history)
    ax1.set_xlabel("step"); ax1.set_ylabel("loss"); ax1.set_title("Loss while learning")
    for x1, x2, y in STUDENTS:
        ax2.scatter(x1, x2, marker="o" if y else "x", color="black")
    a, bb, c = learned
    xs = [0, 10]
    ax2.plot(xs, [-(a * x + c) / bb for x in xs], color="gray")   # boundary: a·x1 + bb·x2 + c = 0
    ax2.set_xlim(0, 10); ax2.set_ylim(0, 10)
    ax2.set_xlabel("hours studied"); ax2.set_ylabel("hours slept")
    ax2.set_title("o passed, x failed, line = boundary")
    plt.tight_layout(); plt.show()
except ImportError:
    print("matplotlib not installed: skip the plot (pip install matplotlib)")

# %% [markdown]
# ## 6 · Explore
#
# Change one knob at a time and answer the question next to it.
#
# | Knob | Try | Question |
# | --- | --- | --- |
# | learning rate | `0.05`, `0.2`, `0.7` | Which one reaches 20/20 first? Plot `history`: which ones have a loss that sometimes goes *up*? Count the steps where it does. |
# | steps | `300`, `10000` | Does the loss ever reach 0? Why do the weights keep growing? |
# | starting weights | `[5, -5, 0]` | Does it still end up in the same place? |
# | one more student | append `(2.0, 2.0, 1)` to the data | What is the best accuracy now? What happens to the loss after many steps? |

# %%
# your experiments here, for example:
# learned, history = train([0.0, 0.0, 0.0], lr=0.5, steps=3000)

# %% [markdown]
# ## 7 · Failure playground
#
# Three neurons below are broken in ways real models break. For each: run it, read the
# symptom, find the cause, fix it. Hints are in Review 1.1; answers are not.

# %% [markdown]
# ### 7a · The over-confident neuron
#
# A colleague "speeds up" learning by starting from big weights.

# %%
try:
    print(loss(40.0, 40.0, -300.0))
except Exception as e:
    print("CRASH:", type(e).__name__, e)

# %% [markdown]
# Symptom: a crash in `loss`. Which student, which line, and which value of `p`? Why does a real
# number like 0.999999999 become exactly 1.0 here? Write a `loss` that cannot crash (two common
# fixes exist; find one).

# %% [markdown]
# ### 7b · The impatient learner
#
# Another colleague raises the learning rate to 1.0, "ten times faster".

# %%
try:
    _, h_fast = train([0.0, 0.0, 0.0], lr=1.0, steps=40, every=5)
except Exception as e:
    print("CRASH:", type(e).__name__, e)

# %% [markdown]
# Symptom: the same crash as 7a, but nobody started from big weights. What pushed `p` to exactly
# 1.0 this time? Add a `print` of `z`, `p` and `y` inside `loss` for any student whose `p` is
# exactly 1.0: is that student wrong, or right? Then look at which part of the `loss` line is
# computed for that student. (If you write `loss` with an `if y == 1:` branch that computes only
# the active term, does this exact cell still crash? Try `lr=2.0` as well.)
#
# Then put a crash-proof `loss` in place (redefine `loss`) and run the cell again with `lr=1.0`
# and with `lr=2.0`. Try **both** fixes from 7a, one at a time:
#
# - **clipping** `p` into `[1e-12, 1 − 1e-12]`: at `lr=1.0` the loss jumps around wildly; at
#   `lr=2.0` it freezes at the same value forever;
# - **the stable form** (compute `log σ(z)` and `log(1 − σ(z))` directly from `z`, as PyTorch's
#   `BCEWithLogitsLoss` does): the loss still jumps, but it never freezes.
#
# Explain all three behaviours. Draw the loss as a valley and each step as a jump. For the frozen
# one: what is the slope of a clipped value? Why does the stable form keep a slope even when the
# neuron is confidently wrong? (This is why libraries use it.)

# ### 7c · The pattern a line cannot draw
#
# A different class: students pass when they studied **and** slept enough, or when they did
# neither and the exam was cancelled for them (a made-up rule with the shape of XOR, labels flipped: strictly it is XNOR, and the geometry is the same).

# %%
XOR_LIKE = [(2, 2, 1), (2, 8, 0), (8, 2, 0), (8, 8, 1),
            (1, 1, 1), (1, 9, 0), (9, 1, 0), (9, 9, 1)]
params, _ = train([0.1, -0.1, 0.0], lr=0.1, steps=2000, quiet=True, data=XOR_LIKE)
print("after 2000 steps:", accuracy(*params, data=XOR_LIKE), f"loss {loss(*params, data=XOR_LIKE):.4f}")

# %% [markdown]
# Symptom: training runs without errors, yet the loss sits at **0.6931**, exactly a coin flip,
# and only 3 of the 8 points are right (the run prints `(3, 8)`), no better than guessing, however long you train. Sketch the 8 points: why can **no** single straight line separate them? Ch 1.3 fixes
# this with a hidden layer. Hold on to this picture: it is why networks have layers.

# %%
import platform

print("Versions tested:", f"Python {platform.python_version()} on {platform.system()} {platform.machine()}")
try:
    import matplotlib
    print("matplotlib", matplotlib.__version__)
except ImportError:
    pass
