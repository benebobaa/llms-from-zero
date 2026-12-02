"""Exact arithmetic on the committed Lab 4.1 / Lab 0.1 CSVs (Ch 4.1 parts 3, 4, 5, 6, 7; no GPU, no timing).
Run from the repo root: python3 data/lab-4-1-roofline/reruns/arithmetic.py"""
import csv

bw = list(csv.DictReader(open("data/lab-4-1-roofline/bandwidth.csv")))
print("part 3: copy rows below the launch floor, time is constant; 'GB/s' = bytes / floor")
copies = [r for r in bw if r["op"] == "copy" and int(r["n_elements"]) <= 262144]
for r in copies:
    print(f"  copy {int(r['n_elements']):>7,d} floats  {int(r['bytes_moved']) / 2**10:8.0f} KiB  {r['ms']} ms  {r['gbs']:>6s} GB/s")
floor = sum(float(r["ms"]) for r in copies) / len(copies)
print(f"  mean time of these seven copies = {floor * 1e3:.2f} us; 2 MiB / mean = {2 * 2**20 / floor / 1e6:.1f} GB/s")
adds = {int(r["n_elements"]): r for r in bw if r["op"] == "add"}
for n in (131072, 262144):
    r = adds[n]
    print(f"  add {n:>7,d} floats {int(r['bytes_moved']) / 2**20:.1f} MiB {r['ms']} ms {r['gbs']} GB/s")
print("  copy 524,288 floats: 4 MiB, 0.01445 ms, 290.3 GB/s (first copy clearly above the floor)")

print("\npart 4: roofline point of vector add and of the best float16 matmul")
add_gflops = float(adds[268435456]["gbs"])  # GB/s of the 2^28 add
bwm = 336.2
print(f"  vector add: intensity 1/12 = {1 / 12:.5f}; point = n/ms = 28.0 GFLOP/s; roof with the rounded intensity 0.083 = {0.083 * bwm:.2f}, "
      f"with 1/12 = {bwm / 12:.2f}; ratio point/roof(0.083) = {28.0 / (0.083 * bwm):.4f}, point/roof(1/12) = {28.0 / (bwm / 12):.4f}")
print(f"  (bandwidth used for the roof, {bwm} GB/s, IS the 2^28 add's measured bandwidth {adds[268435456]['gbs']} GB/s)")
mm = {(r["dtype"], int(r["n"])): float(r["gflops"]) for r in csv.DictReader(open("data/lab-4-1-roofline/matmul.csv"))}
best16 = max(v for (d, n), v in mm.items() if d == "float16")
print(f"  best float16 matmul = {best16} (n = 8192); the float16 roof is defined as this number -> 100.0 % by construction; n = 4096 is {100 * mm[('float16', 4096)] / best16:.1f} %")
print(f"  fp16 8192 / fp32 8192 = {mm[('float16', 8192)] / mm[('float32', 8192)]:.2f}; best fp16 / best fp32 = {best16 / max(v for (d, n), v in mm.items() if d == 'float32'):.2f}")
print(f"  fp32 n = 8192 / n = 4096 = {mm[('float32', 8192)] / mm[('float32', 4096)]:.3f} (one run, one jump)")

print("\npart 5: n = 128 matmul, GPU back to back (Lab 4.1) vs GPU with a synchronize per call (Lab 0.1) vs the CPU (Lab 0.1, same VM)")
flop = 2 * 128**3
l0 = list(csv.DictReader(open("data/lab-0-1/rtx3060-vm.csv")))
cpu = next(r for r in l0 if r["device"] == "cpu" and r["n"] == "128")
gpu = next(r for r in l0 if r["device"] == "cuda" and r["dtype"] == "float32" and r["n"] == "128")
print(f"  FLOP = {flop / 1e6:.2f} MFLOP")
print(f"  Lab 4.1 back to back: 0.0094 ms -> {flop / 0.0094 / 1e6:.0f} GFLOP/s")
print(f"  Lab 0.1 with synchronize: GPU {gpu['ms']} ms ({gpu['gflops']} GFLOP/s) vs CPU {cpu['ms']} ms ({cpu['gflops']} GFLOP/s)")
print(f"  GPU back to back / CPU time = {0.0094 / float(cpu['ms']):.2f}; GPU with sync / CPU = {float(gpu['ms']) / float(cpu['ms']):.2f}")
print(f"  peak fractions: 446 / 12,737.5 = {446 / 12737.5 * 100:.1f} %, 175 / 12,737.5 = {175 / 12737.5 * 100:.1f} %  (1 / {12737.5 / 446:.0f}, 1 / {12737.5 / 175:.0f} of peak)")
big = next(r for r in l0 if r["device"] == "cuda" and r["dtype"] == "float16" and r["n"] == "4096")
cpu4 = next(r for r in l0 if r["device"] == "cpu" and r["n"] == "4096")
print(f"  n = 4096: GPU float16 {big['gflops']} / CPU float32 {cpu4['gflops']} = {float(big['gflops']) / float(cpu4['gflops']):.1f}x")

print("\npart 6: break-even arithmetic (compile time itself was not saved)")
fu = {(r["variant"], int(r["n_elements"])): float(r["ms"]) for r in csv.DictReader(open("data/lab-4-1-roofline/fusion.csv")) if r["op"] == "chain_mul_add_gelu"}
e, c = fu[("unfused", 4194304)], fu[("fused (torch.compile)", 4194304)]
save = e - c
print(f"  2^22 elements: eager {e} ms, compiled {c} ms, saving {save * 1e3:.1f} us per call")
for comp_s in (0.5, 1.0, 2.0):
    print(f"  a compile time of {comp_s} s needs {comp_s * 1e3 / save:,.0f} calls to break even")

print("\npart 7: weights times batch")
sk = {(r["dtype"], int(r["batch"])): float(r["ms"]) for r in csv.DictReader(open("data/lab-4-1-roofline/skinny.csv"))}
print(f"  float16: b = 1 {sk[('float16', 1)]} ms, b = 64 {sk[('float16', 64)]} ms -> +{100 * (sk[('float16', 64)] / sk[('float16', 1)] - 1):.0f} %; 64 x work / x time = {64 / (sk[('float16', 64)] / sk[('float16', 1)]):.0f}x tokens/s")
print(f"  float32: b = 1 {sk[('float32', 1)]} ms, b = 2 {sk[('float32', 2)]} ms (+{100 * (sk[('float32', 2)] / sk[('float32', 1)] - 1):.0f} %), b = 32 {sk[('float32', 32)]} ms (+{100 * (sk[('float32', 32)] / sk[('float32', 2)] - 1):.0f} % over b = 2)")
print(f"  float16 b = 1 -> 2: +{100 * (sk[('float16', 2)] / sk[('float16', 1)] - 1):.1f} %; b = 2 -> 64: +{100 * (sk[('float16', 64)] / sk[('float16', 2)] - 1):.0f} %")
