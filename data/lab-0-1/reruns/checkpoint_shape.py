"""Check the Lab 0.1 Checkpoint sentences against the saved CSVs (technical review g-1, finding 2).
Pure arithmetic on data/lab-0-1/apple-m1.csv and rtx3060-vm.csv (nothing is measured here).
Run: python3 checkpoint_shape.py > checkpoint_shape-output.txt
"""
import csv
import pathlib

D = pathlib.Path(__file__).resolve().parent.parent
series = {}
for fn in ("apple-m1.csv", "rtx3060-vm.csv"):
    for r in csv.DictReader((D / fn).open()):
        key = (r["machine"], r["device"], r["dtype"])
        series.setdefault(key, {})[int(r["n"])] = float(r["gflops"])

print("1. Does GFLOP/s rise with n and level off?  peak size, GFLOP/s at the peak and at n = 4096")
for key, pts in series.items():
    peak_n = max(pts, key=pts.get)
    last = pts[4096]
    print(f"  {key[0][:28]:28s} {key[1]:4s} {key[2]:8s} peak n={peak_n:5d} {pts[peak_n]:9.1f}   "
          f"n=4096 {last:9.1f}   change from peak {100 * (last / pts[peak_n] - 1):+6.1f} %")

print()
print("   falls between neighbouring sizes (CPU rows):")
for key, pts in series.items():
    if key[1] != "cpu":
        continue
    ns = sorted(pts)
    for a, b in zip(ns, ns[1:]):
        if pts[b] < pts[a]:
            print(f"  {key[0][:28]:28s} n {a} -> {b}: {pts[a]:.1f} -> {pts[b]:.1f} ({100 * (pts[b] / pts[a] - 1):+.1f} %)")

print()
print("2. GPU / CPU speed-up at n = 4096")
m1 = "Apple M1 laptop (macOS arm64)"
cpu_m1 = series[(m1, "cpu", "float32")][4096]
pc = [k for k in series if k[1] == "cpu" and k[0] != m1][0]
cpu_pc = series[pc][4096]
for key, pts in series.items():
    if key[1] == "cpu":
        continue
    base, bname = (cpu_m1, "M1 CPU") if key[0] == m1 else (cpu_pc, "PC CPU")
    print(f"  {key[0][:28]:28s} {key[1]:4s} {key[2]:8s} {pts[4096]:9.1f}  = {pts[4096] / base:5.2f} x the {bname} ({base:.1f})")
print()
print("3. float16 / float32 on the same GPU")
for dev in ("mps", "cuda"):
    for key in series:
        if key[1] == dev and key[2] == "float16":
            f32 = series[(key[0], dev, "float32")]
            f16 = series[key]
            print(f"  {key[0][:28]:28s} {dev:4s} " + "  ".join(f"n={n}: {f16[n] / f32[n]:.2f}x" for n in sorted(f16)))
print()
print("4. RTX 3060 at n = 4096: 16-bit / PC CPU, 16-bit / M1 CPU, 16-bit / 32-bit, 32-bit / 16-bit peak")
r16 = series[[k for k in series if k[1] == "cuda" and k[2] == "float16"][0]][4096]
r32 = series[[k for k in series if k[1] == "cuda" and k[2] == "float32"][0]][4096]
print(f"  {r16:.1f} / {cpu_pc:.1f} = {r16 / cpu_pc:.2f};  {r16:.1f} / {cpu_m1:.1f} = {r16 / cpu_m1:.2f};  "
      f"{r16:.1f} / {r32:.1f} = {r16 / r32:.2f};  {r32:.1f} / 12.7375e3 = {r32 / 12737.5:.3f} of peak")
print(f"  3584 x 2 x 1.78 = {3584 * 2 * 1.78:.2f} GFLOP/s ; x 1.777 = {3584 * 2 * 1.777:.2f}")
