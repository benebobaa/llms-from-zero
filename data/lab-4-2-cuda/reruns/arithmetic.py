"""Exact arithmetic on the committed Lab 4.2 CSVs and the chapter's formulas (Ch 4.2 parts 1, 3, 4; no GPU).
Run from the repo root: python3 data/lab-4-2-cuda/reruns/arithmetic.py"""
import csv

# --- Part 1: transfers (the device-to-device clone counts read + write bytes, host-to-device counts one) ---
tr = {r["transfer"]: r for r in csv.DictReader(open("data/lab-4-2-cuda/transfers.csv"))}
pg, pn, dd = (float(tr[k]["ms"]) for k in ("host_to_device_pageable", "host_to_device_pinned", "device_to_device_copy"))
gb = {k: float(v["gbs"]) for k, v in tr.items()}
print("64 MiB transfers: time ratios (same 64 MiB each) vs bandwidth ratios (clone counts 2 x 64 MiB)")
print(f"  time:      pageable {pg} ms / clone {dd} ms = {pg / dd:.1f}x ; pinned {pn} ms / clone = {pn / dd:.1f}x")
print(f"  GB/s:      clone {gb['device_to_device_copy']} / pageable {gb['host_to_device_pageable']} = "
      f"{gb['device_to_device_copy'] / gb['host_to_device_pageable']:.1f}x ; / pinned {gb['host_to_device_pinned']} = "
      f"{gb['device_to_device_copy'] / gb['host_to_device_pinned']:.1f}x   (unequal byte counts)")
print(f"  one-way clone bandwidth (64 MiB / {dd} ms) = {64 * 2**20 / dd / 1e6:.1f} GB/s")

# --- Part 3: naive matmul requested bytes vs DRAM bytes, and sector counts from warp geometry ---
nc = {r["case"]: r for r in csv.DictReader(open("data/lab-4-2-cuda/ncu.csv"))}
N = 2048
flop = 2 * N**3
req = 8 * N**3
print(f"\nN = {N}: FLOP = {flop / 1e9:.2f} G, requested load bytes 8N^3 = {req / 1e9:.1f} GB, 0.25 FLOP/byte")
for k in ("naive_strided", "naive_coalesced"):
    dram = float(nc[k]["dram_read_gb"]) + float(nc[k]["dram_write_gb"])
    print(f"  {k}: DRAM read+write {dram:.3f} GB -> {flop / (dram * 1e9):.1f} FLOP/DRAM-byte; requested/DRAM = {req / 1e9 / float(nc[k]['dram_read_gb']):.1f}x")
print(f"  DRAM roof at 0.25 FLOP/byte x 336.2 GB/s = {0.25 * 336.2:.1f} GFLOP/s; measured naive_strided 202.4 ({202.4 / 84.05:.1f}x above), naive_coalesced 823.3 ({823.3 / 84.05:.1f}x above)")

print("\nload sectors per warp per k step, 16 x 16 block (a warp = 16 values of threadIdx.x x 2 values of threadIdx.y):")
warps = (N // 16) * (N // 16) * 8   # 128 x 128 blocks, 8 warps each
print(f"  warps = {warps:,}")
for label, per in (("Version A (row on x): A hits 16 rows + B 1 sector", 16 + 1), ("Version B (col on x): A 2 sectors + B 2 sectors", 2 + 2)):
    print(f"  {label}: {per} sectors -> {warps * N * per / 1e6:,.1f} M   (ncu: {'4,563.4' if per == 17 else '1,073.7'} M)")
ratio = 17 / 4
print(f"  ratio A/B = {ratio:.2f}x")
# tiled 16: each block, per tile phase, loads 2 tiles of 16 x 16 floats = 2 x 16 x 16 x 4 B = 2048 B = 64 sectors
blocks = (N // 16) ** 2
phases = N // 16
print(f"  tiled_16: {blocks:,} blocks x {phases} phases x 64 sectors = {blocks * phases * 64 / 1e6:.1f} M   (ncu: 132.6 M)")
print(f"  measured naive_coalesced / tiled_16 sectors = {1073.7 / 132.6:.2f}x ; naive requested bytes / tiled bytes would be {16}x for per-thread requests")

# --- Part 4: DRAM traffic from the block tile (no L2 reuse between blocks) ---
print("\nDRAM bytes if every block re-read its A rows and B columns once (no L2 reuse): 4 N^3 (1/Tm + 1/Tn)")
for name, tm, tn, meas in (("tiled_16", 16, 16, 2.226), ("tiled_32", 32, 32, 1.127), ("cuBLAS 128x64 tile", 128, 64, 0.194)):
    est = 4 * N**3 * (1 / tm + 1 / tn) / 1e9
    print(f"  {name:20s} {est:5.2f} GB estimated, {meas} GB measured (ratio {est / meas:.2f}x)")
print(f"  matrices themselves: 3 x N^2 x 4 B = {3 * N * N * 4 / 1e6:.1f} MB (A and B only: {2 * N * N * 4 / 1e6:.1f} MB)")
print(f"  tiled_16 / cuBLAS DRAM read = {2.226 / 0.194:.1f}x")

# --- FMA-pipe activity x time, and FLOP-based utilisation ---
print("\nncu fma_pct_active x ncu time (ms-equivalents of FMA-pipe activity) vs FLOP-based utilisation at boost clock")
peak = 12737.5
for k, r in nc.items():
    t = float(r["ms"])
    pipe = float(r["fma_pct_active"]) * t / 100
    print(f"  {k:16s} {r['fma_pct_active']:>5s} % x {t:7.3f} ms = {pipe:5.2f} ms; N=2048 FLOP / ncu time = {flop / t / 1e6:7.1f} GFLOP/s")
mk = {(r["kernel"], int(r["n"])): float(r["gflops"]) for r in csv.DictReader(open("data/lab-4-2-cuda/matmul-kernels.csv"))}
print(f"  FLOP utilisation of the 12,737.5 GFLOP/s peak at N = 4096: tiled_16 {100 * mk[('tiled_16', 4096)] / peak:.1f} %, cuBLAS {100 * mk[('cublas', 4096)] / peak:.1f} %")
print("  shared-memory cap for tiled_16 (2 shared loads per FMA, one warp-wide shared load per clock per SM, 4 FMA warp-instructions per clock):"
      f" {100 * 0.5 / 4:.1f} % of FMA peak")

# --- occupancy ---
print("\noccupancy: 1536 / 256 =", 1536 // 256, "blocks; 1024 threads ->", 1536 // 1024, "block,", f"{100 * 1024 / 1536:.1f} %")
va = {r["impl"]: float(r["gbs"]) for r in csv.DictReader(open("data/lab-4-2-cuda/vector-add.csv"))}
print(f"vector add dip at 1,024 threads: {va['cuda_vector_add_t1024']} vs {va['cuda_vector_add_t256']} GB/s = {100 * (1 - va['cuda_vector_add_t1024'] / va['cuda_vector_add_t256']):.1f} % lower")
print(f"tiled_32 vs tiled_16 at N = 4096: {mk[('tiled_32', 4096)]} / {mk[('tiled_16', 4096)]} = {mk[('tiled_32', 4096)] / mk[('tiled_16', 4096)]:.3f} ({100 * (1 - mk[('tiled_32', 4096)] / mk[('tiled_16', 4096)]):.1f} % lower)")
