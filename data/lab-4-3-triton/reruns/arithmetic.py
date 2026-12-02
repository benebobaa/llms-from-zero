"""Exact arithmetic on the committed Lab 4.3 CSVs and the chapter's formulas (Ch 4.3 parts 4 and 5; no GPU, no timing).
Run from the repo root: python3 data/lab-4-3-triton/reruns/arithmetic.py"""
import csv

B, H, D, T = 4, 12, 64, 4096
BH = B * H
MiB = 2**20
CEIL = 26992.7  # best measured float16 matmul, Lab 4.1 (GFLOP/s)

# FLOP at T = 4096: two matmuls per head (Q K^T and P V), 2 T^2 d each
dense = 4 * BH * T * T * D           # both matmuls over the full T x T square
useful = dense / 2                    # lower triangle only (causal)
print(f"dense (full-square) FLOP  = {dense / 1e9:.1f} GFLOP")
print(f"causal-useful FLOP        = {useful / 1e9:.1f} GFLOP   (what the notebook's TFLOP/s column uses: 2*B*H*T^2*d)")

rows = {(r["variant"], int(r["T"])): r for r in csv.DictReader(open("data/lab-4-3-triton/attention-bench.csv"))}
naive = rows[("naive", 4096)]
ms = float(naive["ms"])
print(f"naive T=4096: {ms} ms -> useful {useful / ms / 1e9:.2f} TFLOP/s ({100 * useful / ms / 1e6 / CEIL:.1f} % of {CEIL / 1e3:.2f}), "
      f"executed (dense) {dense / ms / 1e9:.2f} TFLOP/s ({100 * dense / ms / 1e6 / CEIL:.1f} %)")
sd = rows[("sdpa_flash", 4096)]
print(f"sdpa_flash T=4096: {sd['ms']} ms -> useful {useful / float(sd['ms']) / 1e9:.2f} TFLOP/s ({100 * useful / float(sd['ms']) / 1e6 / CEIL:.1f} % of ceiling)")

# IO model bytes (MiB, from io-model.csv) -> intensity
io = {int(r["T"]): r for r in csv.DictReader(open("data/lab-4-3-triton/io-model.csv"))}[4096]
std = float(io["std_3kernel_io_mib"]) * MiB
fl_nc = float(io["flash_br128_noncausal_io_mib"]) * MiB
fl_c = float(io["flash_br128_causal_io_mib"]) * MiB
print(f"\nstandard 3-kernel IO {std / 1e9:.2f} GB; flash non-causal {fl_nc / 1e9:.2f} GB; flash causal {fl_c / 1e9:.2f} GB")
print(f"standard (dense FLOP, no causal skipping) : {dense / std:.1f} FLOP/byte")
print(f"standard (useful half only, chapter's old 15.8): {useful / std:.1f} FLOP/byte")
print(f"flash non-causal (dense FLOP)             : {dense / fl_nc:.1f} FLOP/byte")
print(f"flash causal (useful FLOP, 840 MiB)       : {useful / fl_c:.1f} FLOP/byte")
print(f"IO ratios: standard / flash non-causal {std / fl_nc:.2f}x, standard / flash causal {std / fl_c:.2f}x")

# Speed ratio vs time reduction
print("\nspeed ratio vs time reduction (Triton vs torch.softmax at n_cols = 3000; Triton vs SDPA at T = 512, 1024, 2048):")
sm = {(r["variant"], int(r["n_cols"])): float(r["ms"]) for r in csv.DictReader(open("data/lab-4-3-triton/softmax.csv"))}
t_t, t_s = sm[("triton_fused", 3000)], sm[("torch_softmax", 3000)]
print(f"  softmax 3000: torch {t_s} ms / triton {t_t} ms = {t_s / t_t:.3f}x faster; time reduction {100 * (1 - t_t / t_s):.1f} %")
for T_ in (512, 1024, 2048):
    a, b = float(rows[("triton_flash", T_)]["ms"]), float(rows[("sdpa_flash", T_)]["ms"])
    print(f"  T={T_}: sdpa {b} ms / triton {a} ms = {b / a:.3f}x; time reduction {100 * (1 - a / b):.1f} %")
for T_ in (4096, 6144, 8192, 16384):
    a, b = float(rows[("triton_flash", T_)]["ms"]), float(rows[("sdpa_flash", T_)]["ms"])
    print(f"  T={T_}: triton {a} ms vs sdpa {b} ms: triton is {100 * (a / b - 1):.1f} % slower")
print(f"  SDPA time T=16384 / T=8192 = {float(rows[('sdpa_flash', 16384)]['ms']) / float(rows[('sdpa_flash', 8192)]['ms']):.2f}x")

# Naive peak memory: algebra vs measured ("extra" = peak - memory held before the call, i.e. without Q, K, V)
print("\nnaive 'extra' MiB: algebra (S + P + O + bool mask) vs measured")
for T_ in (512, 1024, 2048, 4096, 6144):
    tt = BH * T_ * T_ * 2 / MiB
    o = BH * T_ * D * 2 / MiB
    mask = T_ * T_ / MiB
    pred = 2 * tt + o + mask
    meas = float(rows[("naive", T_)]["extra_mib"])
    print(f"  T={T_}: predicted {pred:9.2f}  measured {meas:8.1f}  difference {meas - pred:+.2f}")
for var in ("sdpa_flash", "triton_flash"):
    T_ = 4096
    o = BH * T_ * D * 2 / MiB
    lse = BH * T_ * 4 / MiB
    print(f"  {var} T=4096: O = {o:.1f} MiB, O + log-sum-exp = {o + lse:.2f} MiB, measured extra {rows[(var, T_)]['extra_mib']}")
