"""Load the pure-Python neuron from notebooks/src/lab-1-1-neuron.py without running its
training cells, so the reruns use the lab's own functions, unchanged."""
import contextlib
import io
import math
import pathlib
import re

SRC = pathlib.Path(__file__).resolve().parents[3] / "notebooks/src/lab-1-1-neuron.py"


def load():
    text = SRC.read_text(encoding="utf-8")
    cells = re.split(r"^# %%.*$", text, flags=re.M)
    ns = {"w1": 1.0, "w2": 0.6, "b": -9.0}   # the hand-tuned cell sets these before the loss cell prints
    wanted = ("STUDENTS = [", "def sigmoid", "def loss(", "def numerical_gradient")
    for cell in cells:
        if any(w in cell for w in wanted):
            # drop the demo prints and the training call at the end of the training cell
            cell = re.sub(r"^learned, history = train.*$", "", cell, flags=re.M)
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(cell, str(SRC), "exec"), ns)
    return ns


def branched_loss(ns):
    """loss() written the way the chapter's prose reads: only the active term is evaluated."""
    neuron = ns["neuron"]
    def loss(w1, w2, b, data=ns["STUDENTS"]):
        total = 0.0
        for x1, x2, y in data:
            p = neuron(w1, w2, b, x1, x2)
            total += -math.log(p) if y == 1 else -math.log(1 - p)
        return total / len(data)
    return loss
