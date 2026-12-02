"""Arithmetic from the committed Lab 3.4 CSVs behind the wording of Ch 3.4: rank correlations with and without the
outlier head L0H2, the ranking of the heads by damage, the L3H0+L3H1 ablation, the name-score distribution of L1H0,
the chance level of an induction score. No model.
Run from the repo root: uv run --with numpy --with scipy python data/lab-3-4-inside/reruns/csv_arithmetic.py"""
import csv, pathlib, numpy as np
from scipy.stats import spearmanr
D = pathlib.Path(__file__).resolve().parents[1]
H = list(csv.DictReader(open(D / "heads.csv")))
name = [f"L{r['layer']}H{r['head']}" for r in H]
col = lambda k: np.array([float(r[k]) for r in H])
dz, dm = col("val_delta_zero"), col("val_delta_mean")
feat = {"previous-token score": col("prev_score"), "name score": col("name_x_uniform"), "induction score": col("induction_score"),
        "sharpness (-entropy ratio)": -col("entropy_ratio"), "story-start score": col("story_start_score")}
def nb_spearman(a, b):                                   # the notebook's: tie-free ranks from argsort
    def ranks(v):
        o = np.argsort(-np.asarray(v)); r = np.empty(len(v), dtype=int); r[o] = np.arange(len(v)); return r
    return float(np.corrcoef(ranks(a).astype(float), ranks(b).astype(float))[0, 1])
print("== Spearman rank correlation of a pattern score with the damage when the head is zeroed")
print("   (first number: the notebook's method, tie-free argsort ranks, as printed in the book; in brackets scipy's version, average ranks for ties, with the two-sided p)")
keep = np.array([n != "L0H2" for n in name])
rank_rows = []
for k, v in feat.items():
    r16, p16 = spearmanr(v, dz); r15, p15 = spearmanr(v[keep], dz[keep])
    rank_rows.append([k, round(nb_spearman(v, dz), 2), round(nb_spearman(v[keep], dz[keep]), 2), round(p15, 3)])
    print(f"  {k:28s} all 16 heads {nb_spearman(v, dz):+.2f} [{r16:+.2f}, p = {p16:.2f}]   without L0H2 (n = 15) {nb_spearman(v[keep], dz[keep]):+.2f} [{r15:+.2f}, p = {p15:.3f}]")
print("\n== heads by damage when zeroed")
order = np.argsort(-dz)
for i, j in enumerate(order): print(f"  {i + 1:2d}. {name[j]}  zero {dz[j]:+.4f}  mean {dm[j]:+.4f}  prev {col('prev_score')[j]:.3f}  entropy {col('entropy_ratio')[j]:.3f}")
print(f"  median head (all 16): {np.median(dz):+.4f}; median of the other 15: {np.median(dz[keep]):+.4f}")
i12, i10 = name.index("L1H2"), name.index("L1H0")
print(f"  L1H2 {dz[i12]:+.4f}: rank {int((dz > dz[i12]).sum()) + 1} of 16, {dz[i12] / np.median(dz):.2f} x the median head;  L1H0 {dz[i10]:+.4f}: rank {int((dz > dz[i10]).sum()) + 1} of 16")
print(f"  L0H2 / next largest: {dz[name.index('L0H2')] / np.sort(dz)[-2]:.2f}")
print(f"  L1H3 zero-ablation rise (4 decimals): {dz[name.index('L1H3')]:.4f}")
print(f"  |zero - mean| for the 15 heads other than L0H2: max {np.abs(dz - dm)[keep].max():.4f}; L0H2: {abs(dz[name.index('L0H2')] - dm[name.index('L0H2')]):.4f}")

print("\n== ablating L3H0 + L3H1 (induction-ablation.csv)")
A = {r["ablation"] + "|" + r["mode"]: r for r in csv.DictReader(open(D / "induction-ablation.csv"))}
n, t = A["none|-"], A["top-2 induction score: L3H0+L3H1|zero"]
for k in ("first_copy_loss", "second_copy_loss", "natural_first_copy_loss", "natural_second_copy_loss", "val_loss"):
    print(f"  {k:26s} {float(n[k]):.4f} -> {float(t[k]):.4f}  ({float(t[k]) - float(n[k]):+.4f})")
f = lambda r, a, b: float(r[a]) - float(r[b])
print(f"  natural text, first minus second copy (the copy gain): {f(n, 'natural_first_copy_loss', 'natural_second_copy_loss'):.3f} -> {f(t, 'natural_first_copy_loss', 'natural_second_copy_loss'):.3f}")
print(f"  random tokens, first minus second copy: {f(n, 'first_copy_loss', 'second_copy_loss'):.3f} -> {f(t, 'first_copy_loss', 'second_copy_loss'):.3f}")
print(f"  natural second-copy damage / first-copy damage: {(float(t['natural_second_copy_loss']) - float(n['natural_second_copy_loss'])) / (float(t['natural_first_copy_loss']) - float(n['natural_first_copy_loss'])):.2f}")

print("\n== L1H0 name score over the 256 windows (failure-one-head-per-window.csv)")
ns = np.array([float(r["name_score"]) for r in csv.DictReader(open(D / "failure-one-head-per-window.csv"))])
print(f"  n {len(ns)}, median {np.median(ns):.3f}, mean {ns.mean():.3f}, min {ns.min():.2f}, max {ns.max():.2f}, 10th percentile {np.percentile(ns, 10):.3f}")
print(f"  above 1: {(ns > 1).sum()} ({100 * (ns > 1).mean():.1f} %), below 1: {(ns < 1).sum()} ({100 * (ns < 1).mean():.1f} %), exactly 1: {(ns == 1).sum()}, at least 1.5: {(ns >= 1.5).sum()} ({100 * (ns >= 1.5).mean():.1f} %)")

print("\n== chance level of the induction score (an evenly spread head, positions 64..126 of the second copy)")
print(f"  mean over t = 64..126 of 1/(t+1): {np.mean([1 / (t + 1) for t in range(64, 127)]):.4f}  (previous-token score, positions 1..255: {np.mean([1 / (t + 1) for t in range(1, 256)]):.4f})")
print("  best induction scores: random tokens L3H0 {:.4f}; natural text L3H1 {:.4f}, L3H0 {:.4f}".format(
    float(H[12]["induction_score"]), float(H[13]["induction_score_natural"]), float(H[12]["induction_score_natural"])))

print("\n== uniform-token test: how much of the first-to-second drop is not copying")
v = {r["tokens"] + "|" + r["copies"] if "copies" in r else r["tokens"]: r for r in csv.DictReader(open(D / "induction-variants.csv"))}
for k, r in v.items(): print(f"  {k:60s} first {float(r['first_copy_loss']):.3f} second {float(r['second_copy_loss']):.3f} drop {float(r['drop']):.3f}")

import csv
with open(pathlib.Path(__file__).parent / "csv_arithmetic.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["pattern score", "rank correlation with damage, 16 heads", "same without L0H2 (15 heads)", "two-sided p without L0H2 (scipy, average ranks)"])
    w.writerows(rank_rows)
