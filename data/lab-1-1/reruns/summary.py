"""Per-learning-rate numbers behind the Ch 1.1 table, and the full-resolution lr 0.7 curve.
(technical review g-1, findings 5, 6 and 7)

Same loop as train() in notebooks/src/lab-1-1-neuron.py (start (0,0,0), 3000 steps, numerical
gradient h = 1e-5), but it also records accuracy and the weights at every step.
Writes ../summary.csv (one row per lr), ../lr0.7-every-step.csv (every step 0-950 for lr 0.7)
and prints the facts the chapter quotes.
Run: python3 summary.py > summary-output.txt
"""
import csv
import pathlib

import common

ns = common.load()
loss, accuracy, grad = ns["loss"], ns["accuracy"], ns["numerical_gradient"]
HERE = pathlib.Path(__file__).resolve().parent.parent


def run(lr, steps=3000):
    params = [0.0, 0.0, 0.0]
    rows = []
    for step in range(steps + 1):
        l = loss(*params)
        right, n = accuracy(*params)
        rows.append((step, l, right, tuple(params)))
        if step < steps:
            g = grad(params)
            params = [p - lr * gi for p, gi in zip(params, g)]
    return rows


out = []
for lr in (0.05, 0.1, 0.2, 0.7):
    rows = run(lr)
    losses = [r[1] for r in rows]
    first20 = next(r[0] for r in rows if r[2] == 20)
    stays = next(s for s in range(len(rows)) if all(r[2] == 20 for r in rows[s:]))
    peak = max(losses)
    peak_step = losses.index(peak)
    ups = [s for s in range(1, len(rows)) if losses[s] > losses[s - 1]]
    final = rows[-1]
    w1, w2, b = final[3]
    out.append({
        "lr": lr, "first_20_of_20": first20, "stays_20_of_20_from": stays,
        "peak_loss": f"{peak:.5f}", "peak_step": peak_step,
        "steps_loss_went_up": len(ups), "last_up_step": ups[-1] if ups else "",
        "final_loss": f"{final[1]:.5f}", "w1": f"{w1:.5f}", "w2": f"{w2:.5f}", "b": f"{b:.5f}",
    })
    print(f"lr {lr}: first 20/20 {first20}, stays from {stays}, peak {peak:.5f} at step {peak_step} "
          f"({peak / losses[0]:.2f} x the start), up-steps {len(ups)} (last {ups[-1] if ups else '-'}), "
          f"final loss {final[1]:.5f}, weights {w1:.5f} {w2:.5f} {b:.5f}")
    if lr == 0.2:
        print(f"   lr 0.2 first steps: {[round(x, 4) for x in losses[:7]]}")
    if lr == 0.7:
        above = [s for s in range(len(rows)) if losses[s] > 0.75]
        print(f"   lr 0.7 loss above 0.75: first step {above[0]}, last step {above[-1]}, "
              f"{len(above)} steps in all")
        for s in (774, 775, 798, 799, 800, 934, 935, 936):
            print(f"   lr 0.7 step {s}: loss {losses[s]:.4f}  correct {rows[s][2]}/20")
        # period-2 bounce: steps where the loss moves up, every step from 500
        pattern = "".join("U" if losses[s] > losses[s - 1] else "d" for s in range(551, 940))
        alternating = sum(1 for a, b2 in zip(pattern, pattern[1:]) if a != b2)
        print(f"   lr 0.7 steps 551-939: {alternating} of {len(pattern) - 1} neighbours alternate up/down")
        print(f"   lr 0.7 up-steps after step 800: {sum(1 for s in ups if s > 800)}, "
              f"last up-step {ups[-1]}")
        with (HERE / "lr0.7-every-step.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["lr", "step", "loss"])
            for s in range(951):
                w.writerow([lr, s, f"{losses[s]:.5f}"])

with (HERE / "summary.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
print("wrote summary.csv and lr0.7-every-step.csv")
