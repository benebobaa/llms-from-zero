"""CPU rerun of Lab 7.3's regression check after the 2026-12-02 technical review (finding 4).

What was wrong in the first accuracy_verdict (kept here as OLD, read from git commit 7d2c386):
  * PASS bounded only the items the candidate LOST, ignoring the items it gained;
  * REGRESSION was skipped when fewer than 10 items differed, so 8 lost and 0 gained out of 70 came out "inconclusive";
  * the message called the exact interval end a "95 % upper bound" although alpha = 2.5 % is a 97.5 % one-sided bound;
  * regression_verdict said a loss was "certain".
The notebook's new code (NEW) is run here unchanged, by slicing notebooks/src/lab-7-3-evals.py.
Part 1 runs both on constructed cases. Part 2 recomputes the 16-bit against NF4 accuracy row of compare-fp16-nf4.csv from
mc-per-item.csv (the GPU run's per-item picks) and rewrites the two verdict strings of that CSV with the new wording; every
number in the CSV stays as the GPU run saved it (the bits-per-byte row needs the per-story GPU scores, so only its verdict text,
which depends on the saved interval alone, is re-derived).
Run from the repository root:  python3 data/lab-7-3-evals/reruns/accuracy_verdict.py
"""
import csv, math, pathlib, platform, subprocess
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC = (ROOT / "notebooks/src/lab-7-3-evals.py").read_text()
OLD_SRC = subprocess.run(["git", "-C", str(ROOT), "show", "7d2c386:notebooks/src/lab-7-3-evals.py"], capture_output=True, text=True, check=True).stdout

def between(src, a, b):
    i = src.index(a)
    return src[i:src.index(b, i)]

def load(src):
    ns = {"np": np, "math": math, "BOOT_B": 10000}
    exec(between(src, "def bootstrap_stats", "def bpb_row"), ns)
    exec(between(src, "def regression_verdict", "cmp_rows = []"), ns)
    return ns

NEW, OLD = load(SRC), load(OLD_SRC)

def arrays(n, lost, gained):
    base = np.zeros(n, dtype=int); cand = np.zeros(n, dtype=int)
    base[:lost] = 1                                  # lost: baseline right, candidate wrong
    cand[lost:lost + gained] = 1                     # gained: baseline wrong, candidate right
    rest = (n - lost - gained) // 2
    base[lost + gained:lost + gained + rest] = 1; cand[lost + gained:lost + gained + rest] = 1   # both right
    return base, cand

print("python", platform.python_version(), "| numpy", np.__version__, "| bootstrap 10,000 resamples, seed 0, margin 0.02")
print(f"{'n':>5} {'lost':>4} {'gained':>6} {'net':>7} | OLD verdict -> NEW verdict")
for n, lost, gained in ((70, 0, 0), (70, 8, 0), (70, 5, 0), (70, 0, 1), (200, 5, 50), (1000, 25, 25), (1000, 0, 0), (2188, 30, 5)):
    b, c = arrays(n, lost, gained)
    vo, *_ = OLD["accuracy_verdict"](b, c, 0.02)
    vn, lo, hi, _, _, bound = NEW["accuracy_verdict"](b, c, 0.02)
    print(f"{n:5d} {lost:4d} {gained:6d} {100 * (gained - lost) / n:+6.1f}% | {vo.split(':')[0]:12s} -> {vn.split(':')[0]:12s}  paired 95 % [{100 * lo:+.1f}, {100 * hi:+.1f}] %, "
          f"net-loss upper end {100 * bound:.1f} %, sign-test p {NEW['sign_test_p'](lost, gained):.4f}")
print("\ncp_upper(0, 70) =", round(NEW["cp_upper"](0, 70), 4), "| 1 - 0.025^(1/70) =", round(1 - 0.025 ** (1 / 70), 4),
      "| items needed for 2 points with no flips (alpha 2.5 %):", math.ceil(math.log(0.025) / math.log(0.98)),
      "| with a one-sided 5 % bound instead:", round(1 - 0.05 ** (1 / 70), 4), "and", math.ceil(math.log(0.05) / math.log(0.98)), "items")

# part 2: the lab's own row
D = ROOT / "data/lab-7-3-evals"
items = {r["id"]: int(r["answer"]) for r in csv.DictReader((D / "items.csv").open())}
pick = {}
for r in csv.DictReader((D / "mc-per-item.csv").open()):
    if r["format"] == "plain" and r["model"] in ("Qwen2.5-1.5B-Instruct fp16", "Qwen2.5-1.5B-Instruct NF4"):
        pick[(r["model"], r["id"])] = int(r["pick_byte"])
ids = sorted(items, key=lambda i: (i[0], int(i[1:])))
base = np.array([int(pick[("Qwen2.5-1.5B-Instruct fp16", i)] == items[i]) for i in ids])
cand = np.array([int(pick[("Qwen2.5-1.5B-Instruct NF4", i)] == items[i]) for i in ids])
v, lo, hi, lost, gained, bound = NEW["accuracy_verdict"](base, cand, 0.02)
print(f"\nlab row from mc-per-item.csv: {len(ids)} items, 16-bit {base.sum()} right, NF4 {cand.sum()} right, lost {lost}, gained {gained}, paired interval [{lo:+.4f}, {hi:+.4f}]")
print("verdict:", v)
rows = list(csv.DictReader((D / "compare-fp16-nf4.csv").open()))
acc, bpb = rows
assert (int(acc["only_baseline_right"]), int(acc["only_candidate_right"]), int(acc["both_right"]), int(acc["both_wrong"])) == (lost, gained, int((base & cand).sum()), int(((1 - base) & (1 - cand)).sum()))
assert (float(acc["delta_ci_lo"]), float(acc["delta_ci_hi"])) == (round(lo, 4), round(hi, 4))
acc["verdict"] = v
stats = np.linspace(float(bpb["delta_ci_lo"]), float(bpb["delta_ci_hi"]), 5)     # the saved interval; only its position against the margin matters
bpb["verdict"] = NEW["regression_verdict"](stats, float(bpb["margin"]), higher_is_better=False)[0]
print("bits-per-byte verdict from the saved interval:", bpb["verdict"])
with (D / "compare-fp16-nf4.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(acc.keys()), lineterminator="\n")
    w.writeheader(); w.writerows([acc, bpb])
print("rewrote", D / "compare-fp16-nf4.csv", "(verdict column only)")
