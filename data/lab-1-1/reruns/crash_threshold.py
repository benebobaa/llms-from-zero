"""Where does Lab 1.1 crash? (technical review g-1, findings 1 and 3)

Part A: train from (0, 0, 0), 3000 steps, learning rates 0.70 ... 0.90 in steps of 0.01, with the
lab's own eager loss() and with a branched loss() (only the active term is evaluated, as the
chapter's prose reads). Report the step of the first crash, or the final loss.
Part B: playground 7b (lr 1.0 and 2.0, 40 steps, every 5) with both losses, and which students
the eager loss crashes on at step 5.
Run: python3 crash_threshold.py > crash_threshold-output.txt
"""
import math
import contextlib
import io

import common

ns = common.load()
eager = ns["loss"]
branched = common.branched_loss(ns)
STUDENTS = ns["STUDENTS"]
train = ns["train"]


def run(lossfn, lr, steps):
    ns["loss"] = lossfn          # train() looks loss() up in the notebook namespace
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            params, hist = train([0.0, 0.0, 0.0], lr=lr, steps=steps, quiet=True)
        return ("ok", len(hist) - 1, hist[-1], params)
    except (ValueError, OverflowError) as e:
        # the crash happened while computing the loss at the step after the last full row
        return ("crash", None, f"{type(e).__name__}: {e}", None)


def crash_step(lossfn, lr, steps):
    """First step at which the loss computation raises (the step count where train() died)."""
    ns["loss"] = lossfn
    params = [0.0, 0.0, 0.0]
    for step in range(steps + 1):
        try:
            lossfn(*params)
            if step < steps:
                g = ns["numerical_gradient"](params)
                params = [p - lr * gi for p, gi in zip(params, g)]
        except (ValueError, OverflowError):
            return step, params
    return None, params


print("PART A: start (0,0,0), 3000 steps")
print("lr    eager loss()                  branched loss()")
first_eager = first_branched = None
for k in range(70, 91):
    lr = k / 100
    out = []
    for name, f in (("eager", eager), ("branched", branched)):
        s, params = crash_step(f, lr, 3000)
        if s is None:
            out.append(f"finishes, final loss {f(*params):.5f}")
        else:
            out.append(f"crash at step {s}")
            if name == "eager" and first_eager is None:
                first_eager = lr
            if name == "branched" and first_branched is None:
                first_branched = lr
    print(f"{lr:.2f}  {out[0]:30s}{out[1]}")
print(f"first crashing lr on this grid: eager {first_eager}, branched {first_branched}")

print()
print("PART B: playground 7b, 40 steps")
for lr in (1.0, 2.0):
    for name, f in (("eager", eager), ("branched", branched)):
        s, params = crash_step(f, lr, 40)
        print(f"lr {lr}  {name:8s}", f"crash at step {s}" if s is not None else "no crash in 40 steps")
for lr in (1.0, 2.0):
    s, params = crash_step(branched, lr, 400)
    print(f"lr {lr}  branched, up to 400 steps:", f"crash at step {s}" if s is not None else "no crash in 400 steps")

print()
print("Students at the eager crash of lr 1.0 (step 5): weights, then z, p, y, which term is active")
_, params = crash_step(eager, 1.0, 40)
w1, w2, b = params
print(f"weights w1 {w1:.3f}  w2 {w2:.3f}  b {b:.3f}")
for i, (x1, x2, y) in enumerate(STUDENTS, 1):
    z = w1 * x1 + w2 * x2 + b
    p = ns["sigmoid"](z)
    if p == 1.0 or p == 0.0:
        wrong = (p > 0.5) != bool(y)
        print(f"  student {i:2d} ({x1}, {x2}) y={y}  z={z:7.2f}  p={p}  "
              f"{'WRONG (active term is log of 0)' if wrong else 'RIGHT (the unused term (1-y)*log(1-p) is the one that crashes)' if y == 1 else 'RIGHT'}")
print("crash from eager loss at these weights:", end=" ")
try:
    eager(*params)
except ValueError as e:
    print("ValueError:", e)
print("branched loss at the same weights:", f"{branched(*params):.5f}")
