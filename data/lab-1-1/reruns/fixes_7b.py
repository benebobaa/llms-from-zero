"""Playground 7b: the two fixes the lab names, at lr 1.0 and 2.0, 40 steps (the text claims:
clipped p jumps at lr 1.0 and freezes at lr 2.0; the stable form jumps but never freezes).
Run: python3 fixes_7b.py > fixes_7b-output.txt
"""
import math

import common

ns = common.load()
STUDENTS = ns["STUDENTS"]


def clipped_loss(w1, w2, b, data=STUDENTS):
    t = 0.0
    for x1, x2, y in data:
        p = min(max(ns["neuron"](w1, w2, b, x1, x2), 1e-12), 1 - 1e-12)
        t += -(y * math.log(p) + (1 - y) * math.log(1 - p))
    return t / len(data)


def log_sigmoid(z):          # log sigma(z), stable for any z
    return -math.log1p(math.exp(-z)) if z >= 0 else z - math.log1p(math.exp(z))


def stable_loss(w1, w2, b, data=STUDENTS):
    t = 0.0
    for x1, x2, y in data:
        z = w1 * x1 + w2 * x2 + b
        t += -(y * log_sigmoid(z) + (1 - y) * log_sigmoid(-z))
    return t / len(data)


for name, f in (("clipped", clipped_loss), ("stable", stable_loss)):
    for lr in (1.0, 2.0):
        ns["loss"] = f
        _, h = ns["train"]([0.0, 0.0, 0.0], lr=lr, steps=40, quiet=True)
        ups = sum(1 for i in range(1, len(h)) if h[i] > h[i - 1])
        same_tail = h[-1] == h[-11]
        print(f"{name:8s} lr {lr}: loss at steps 0/5/10/20/30/40 = "
              f"{h[0]:.4f} {h[5]:.4f} {h[10]:.4f} {h[20]:.4f} {h[30]:.4f} {h[40]:.4f}; "
              f"up-steps {ups}; last 10 steps identical: {same_tail}")
