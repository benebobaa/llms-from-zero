"""CPU rerun of Lab 7.1 section 2 (the toy queue), after the 2026-12-02 technical review.

Review finding: queue-sim.csv recorded throughput_per_s = 11 for the open loop at 11 requests/s, but a server that can finish 10
requests/s cannot finish 11. The notebook now returns the time the last request finished and computes the throughput from it.
This script runs the notebook's own code for section 2 (extracted from notebooks/src/lab-7-1-serve.py, so it cannot drift from it),
writes data/lab-7-1-serve/queue-sim.csv and prints what changed against the previously committed file.
Run from the repository root:  python3 data/lab-7-1-serve/reruns/queue_sim.py
"""
import collections, csv, math, os, pathlib, platform, random, re, statistics, sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC = (ROOT / "notebooks/src/lab-7-1-serve.py").read_text()
OUT = ROOT / "data/lab-7-1-serve/queue-sim.csv"
old = list(csv.DictReader(OUT.open()))

def grab(start, end):
    i = SRC.index(start)
    j = SRC.index(end, i) + len(end)
    return SRC[i:j]

os.environ["LAB_OUT_DIR"] = str(OUT.parent)
ns = {"collections": collections, "csv": csv, "math": math, "os": os, "pathlib": pathlib, "random": random, "statistics": statistics}
exec(grab("def out_dir():", 'print("saved", path, f"({len(rows)} rows)")'), ns)   # out_dir, save_csv
exec(grab("def pct(xs, q):", "return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]"), ns)
exec(grab("MU = 10.0", 'save_csv("queue-sim.csv", queue_rows)'), ns)
new = list(csv.DictReader(OUT.open()))
print("\npython", platform.python_version())
print("changes against the previously committed queue-sim.csv:")
for o, n in zip(old, new):
    for k in n:
        if o.get(k) != n[k]:
            print(f"  {o['mode']} {o['load']}: {k}: {o.get(k)!r} -> {n[k]!r}")
