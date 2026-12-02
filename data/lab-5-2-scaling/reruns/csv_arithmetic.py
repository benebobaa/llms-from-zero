"""Exact arithmetic on the committed Lab 5.2 CSVs behind four wordings of Ch 5.2 (no training, no GPU).

 1. matched-compute pairs (Ch 5.2 part 4): the compute ratio small/big of every pair, and the smaller model's
    loss interpolated (log-log, between its two neighbouring token budgets) to the bigger model's compute
 2. the same six pairs when attention is counted as a kernel that skips the masked half (14 -> 7 L d T)
 3. playground 9c (Ch 5.2 part 3, Lab 5.2): the three-smallest-sizes extrapolation on the tuned-rate losses
    (2 seeds, as the chapter quotes; seed 1337 only) and on the one-rate losses of fixed-lr.csv
 4. residual percent: share of the fitted line (residuals.csv) against share of the measured loss
    (prediction.csv), for the six sizes

Run: python3 data/lab-5-2-scaling/reruns/csv_arithmetic.py   (standard library only)
"""
import csv
import math
import pathlib

D = pathlib.Path(__file__).resolve().parents[1]
T = 256
rd = lambda name: list(csv.DictReader((D / name).open()))

# ---- 1. matched compute -------------------------------------------------------------------------------------
grid = {}
for r in rd("grid.csv"):
    grid.setdefault((int(r["d_model"]), int(r["n_layer"])), []).append(
        (float(r["flops_counted"]), float(r["val_loss"]), float(r["fraction"])))
for v in grid.values():
    v.sort()


def interp(size, c):
    pts = grid[size]
    for (c0, l0, _), (c1, l1, _) in zip(pts, pts[1:]):
        if c0 <= c <= c1:
            s = math.log(l1 / l0) / math.log(c1 / c0)
            return l0 * (c / c0) ** s
    return None                                       # outside the measured range (would be extrapolation)


def parse(s):
    name, f = s.split(" f=")
    d, L = name.strip("()").split(",")
    return (int(d), int(L)), float(f)


print("1. matched-compute pairs: compute small / big, loss measured, small's loss interpolated to the big model's compute")
pairs = rd("matched-compute.csv")
wins_measured = wins_equal = 0
for r in pairs:
    (sz_s, f_s), (sz_b, f_b) = parse(r["small"]), parse(r["big"])
    cs, cb, ls, lb = float(r["compute_small"]), float(r["compute_big"]), float(r["loss_small"]), float(r["loss_big"])
    li = interp(sz_s, grid[sz_b][[x[2] for x in grid[sz_b]].index(f_b)][0]) if cs > cb else None
    if cs > cb:
        verdict = f"interpolated to equal compute: small {li:.4f} vs big {lb:.4f} -> {'small wins' if li < lb else 'BIG wins'}"
        eq_win = li < lb
    else:
        verdict = "small has LESS compute and " + ("wins" if ls < lb else "loses") + " (more compute would only lower its loss)"
        eq_win = ls < lb
    wins_measured += ls < lb
    wins_equal += eq_win
    print(f"   {r['small']:>15} vs {r['big']:<15} ratio {cs / cb:.3f} ({100 * (cs / cb - 1):+.1f} %)  measured {ls:.4f} vs {lb:.4f}  {verdict}")
# featured pair A, (128,4) f=1.0 against (192,5) f=0.5: how much of the loss gap is the extra compute
pa = next(r for r in pairs if r["small"] == "(128,4) f=1.0")
(sz_a, _), (sz_b, f_b) = parse(pa["small"]), parse(pa["big"])
li_a = interp(sz_a, float(pa["compute_big"]))
gap = float(pa["loss_big"]) - float(pa["loss_small"])
print(f"   pair A: measured gap {gap:.4f} nats ({float(pa['loss_big']):.4f} - {float(pa['loss_small']):.4f}); "
      f"at equal compute the small model's loss is {li_a:.4f}, so {li_a - float(pa['loss_small']):.4f} nats of the gap "
      f"({100 * (li_a - float(pa['loss_small'])) / gap:.0f} %) is the extra {100 * (float(pa['compute_small']) / float(pa['compute_big']) - 1):.1f} % of compute")
print(f"   smaller model has the lower measured loss in {wins_measured} of {len(pairs)}; at equal compute (interpolated) in {wins_equal} of {len(pairs)}")
print(f"   pairs where the smaller model has MORE compute: {sum(float(r['compute_small']) > float(r['compute_big']) for r in pairs)} of {len(pairs)}")

# ---- 2. causal-half attention ---------------------------------------------------------------------------------
fl = {(int(r["d_model"]), int(r["n_layer"])): float(r["counted_per_token"]) for r in rd("flop-check.csv")}
half = {(d, L): c - 7 * L * d * T for (d, L), c in fl.items()}          # counted minus half of 14 L d T
print("\n2. the same pairs with attention counted as 7 L d T (a kernel that skips the masked half; an estimate)")
for r in pairs:
    (sz_s, f_s), (sz_b, f_b) = parse(r["small"]), parse(r["big"])
    ts, tb = float(r["tokens_small"]), float(r["tokens_big"])
    print(f"   {r['small']:>15} vs {r['big']:<15} ratio counted {float(r['compute_small']) / float(r['compute_big']):.3f}  causal-half {half[sz_s] * ts / (half[sz_b] * tb):.3f}")

# ---- 3. playground 9c -------------------------------------------------------------------------------------------
def fit(xs, ys):
    lx, ly = [math.log(x) for x in xs], [math.log(y) for y in ys]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    m = sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)
    b = my - m * mx
    ss_res = sum((y - (b + m * x)) ** 2 for x, y in zip(lx, ly))
    ss_tot = sum((y - my) ** 2 for y in ly)
    return m, b, 1 - ss_res / ss_tot


fx = rd("fixed-lr.csv")
sweep = rd("sweep.csv")
N = [float(r["n_blocks"]) for r in fx]
series = {"tuned rates, 2 seeds (the chapter's 9c)": [float(r["val_loss"]) for r in sweep],
          "tuned rates, seed 1337 only": [float(r["tuned_loss"]) for r in fx],
          "one rate 2e-3, seed 1337 only": [float(r["fixed_loss"]) for r in fx]}
print("\n3. playground 9c: fit the three smallest sizes, extrapolate (error = (prediction - measured) / measured)")
res9 = {}
for label, ys in series.items():
    m, b, r2 = fit(N[:3], ys[:3])
    errs = [100 * (math.exp(b + m * math.log(N[j])) - ys[j]) / ys[j] for j in (3, 4, 5)]
    res9[label] = errs
    print(f"   {label:<42} slope {m:+.4f}  R2 {r2:.3f}  errors at {N[3] / N[2]:.2f}x / {N[4] / N[2]:.2f}x / {N[5] / N[2]:.2f}x: "
          + " / ".join(f"{e:+.2f} %" for e in errs))
tuned1, one = res9["tuned rates, seed 1337 only"], res9["one rate 2e-3, seed 1337 only"]
print("   share of the seed-1337 tuned error that disappears with one rate: "
      + " / ".join(f"{100 * (t - o) / t:.0f} %" for t, o in zip(tuned1, one)))
m5, b5, _ = fit(N[:5], series["one rate 2e-3, seed 1337 only"][:5])
print(f"   one rate, FIVE sizes: slope {m5:+.4f}  error at the held-back size "
      f"{100 * (math.exp(b5 + m5 * math.log(N[5])) - series['one rate 2e-3, seed 1337 only'][5]) / series['one rate 2e-3, seed 1337 only'][5]:+.2f} %")

# ---- 4. residual denominators ---------------------------------------------------------------------------------------
print("\n4. residual percent: of the line (residuals.csv, what the chapter's table shows) vs of the measured loss")
for r in rd("residuals.csv"):
    meas, line = float(r["val_loss"]), float(r["line"])
    print(f"   ({r['d_model']},{r['n_layer']}) measured {meas:.5f} line {line:.5f}  "
          f"(measured - line) / line {100 * (meas - line) / line:+.3f} %   (measured - line) / measured {100 * (meas - line) / meas:+.3f} %")
