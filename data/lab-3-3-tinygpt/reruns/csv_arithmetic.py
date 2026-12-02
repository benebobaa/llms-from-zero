"""Arithmetic from the committed Lab 3.3 CSVs behind the wording of Ch 3.3 (playgrounds 10a-10c, the gap, the speed rows).
No model, no GPU. Run from the repo root: python3 data/lab-3-3-tinygpt/reruns/csv_arithmetic.py"""
import csv, math, pathlib
D = pathlib.Path(__file__).resolve().parents[1]
def rows(f): return list(csv.DictReader(open(D / f)))

print("== 10a: validation loss of the learning-rate runs (unigram loss 6.0062)")
for tag, f in (("RTX 3060", "failure-lr.csv"), ("M1 CPU", "failure-lr-m1cpu.csv")):
    r = rows(f); by = {}
    for x in r: by.setdefault(x["run"], {})[int(x["step"])] = float(x["val_loss"])
    print(f"  {tag}")
    for run, d in by.items():
        print(f"    {run:24s} step 150 {d[150]:.3f}  step 200 {d[200]:.3f}  fall 150->200 {d[150] - d[200]:.3f}  vs unigram {d[200] - 6.0062:+.3f}")
    print(f"    clipping vs no clipping at 100x, step 200: {by['100x lr'][200]:.3f} vs {by['100x lr, no clipping'][200]:.3f}  -> clipping {'helps' if by['100x lr'][200] < by['100x lr, no clipping'][200] else 'hurts'} by {abs(by['100x lr'][200] - by['100x lr, no clipping'][200]):.3f}")

print("== 10b: loss on the 50,000-token training slice vs on unseen stories")
for tag, f in (("RTX 3060", "failure-same-data.csv"), ("M1 CPU", "failure-same-data-m1cpu.csv")):
    r = [(int(x["step"]), float(x["loss_on_training_slice"]), float(x["loss_on_unseen_stories"])) for x in rows(f)]
    mn = min(r, key=lambda t: t[2])
    print(f"  {tag}: slice {[round(t[1], 2) for t in r]}  unseen {[round(t[2], 3) for t in r]}  minimum of unseen at step {mn[0]} ({mn[2]:.3f}), last {r[-1][2]:.3f}; slice loss at step 600 {r[-1][1]:.2f} (a memorised slice would be near 0)")

print("== 10c: forward pass timing and saved bytes (1 x 256 tokens)")
for tag, f in (("RTX 3060", "failure-no-grad.csv"), ("M1 CPU", "failure-no-grad-m1cpu.csv")):
    r = rows(f); on, off = float(r[0]["ms_per_forward"]), float(r[1]["ms_per_forward"])
    print(f"  {tag}: autograd on {on} ms, no_grad {off} ms, ratio {on / off:.2f} (timings to 0.1 ms: ratio between {(on - .05) / (off + .05):.2f} and {(on + .05) / (off - .05):.2f})")

print("== the gap between training and validation loss (reference run, final-eval-reference.csv)")
r = rows("final-eval-reference.csv"); g = {x["set"]: (float(x["mean_loss"]), float(x["standard_error"])) for x in r}
k = list(g)
for a, b in ((k[0], k[1]), (k[2], k[3])):
    gap = g[b][0] - g[a][0]; se = math.hypot(g[a][1], g[b][1])
    print(f"  {a}  vs  {b}: gap {gap:.4f}, combined standard error {se:.4f}, gap / se = {gap / se:.1f}")
