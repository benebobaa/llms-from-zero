"""Exact arithmetic on the committed Lab 6.1 CSVs behind the 2026-12-02 technical review (findings d-6 #9, 18, 19, 23).
No new measurement. Python standard library only. Usage: python3 csv_arithmetic.py
"""
import csv, statistics as st
rd = lambda f: list(csv.DictReader(open(f"../{f}")))

print("== 9. ttft.csv: measured time against the compute floor (compute_ms_at_measured_peak)")
for r in rd("ttft.csv"):
    L = int(r["prompt_tokens"])
    if L >= 1024:
        t, f = float(r["ttft_ms"]), float(r["compute_ms_at_measured_peak"])
        print(f"L={L:6d} measured {t:8.2f} ms | floor {f:8.2f} ms | floor / measured = {f/t:.3f} | measured / floor = {t/f:.3f}")

print("\n== 19. time-per-token.csv: the two loops up to 128 tokens, and the staircase")
tp = rd("time-per-token.csv")
nc = {int(r["context_tokens"]): float(r["ms"]) for r in tp if r["mode"] == "no_cache"}
ca = {int(r["context_tokens"]): float(r["ms"]) for r in tp if r["mode"] == "cache"}
gaps = [nc[c] - ca[c] for c in range(33, 129)]
print(f"contexts 33-128: mean gap (no cache - cache) {st.mean(gaps):+.2f} ms, max {max(gaps):+.2f}, min {min(gaps):+.2f}; mean uncached {st.mean(nc[c] for c in range(33,129)):.2f}, mean cached {st.mean(ca[c] for c in range(33,129)):.2f}; cached range {min(ca[c] for c in range(33,129)):.2f} to {max(ca[c] for c in range(33,129)):.2f}")
print("mean gap at contexts 33-64:", f"{st.mean(nc[c]-ca[c] for c in range(33,65)):+.2f}", "| 97-128:", f"{st.mean(nc[c]-ca[c] for c in range(97,129)):+.2f}")
for c in (128, 256, 384, 512):
    print(f"no cache: context {c} -> {c+1}: {nc[c]:.2f} -> {nc[c+1]:.2f} ms ({nc[c+1]-nc[c]:+.2f})")
xs = [c for c in range(160, 544)]
mx, my = st.mean(xs), st.mean(nc[c] for c in xs)
slope = sum((c - mx) * (nc[c] - my) for c in xs) / sum((c - mx) ** 2 for c in xs)
print(f"least-squares slope of the uncached step over contexts 160-543: {slope:.4f} ms per token; FLOP slope 2 x 1,310,340,608 / 26.57e12 = {2*1310340608/26.57e12*1e3:.4f} ms; ratio {2*1310340608/26.57e12*1e3/slope:.2f}")

print("\n== 19. decode-vs-context.csv: milliseconds of Python issue per kernel (profiled step)")
for r in rd("decode-vs-context.csv"):
    print(f"context {r['context_tokens']:>6s}: {float(r['cpu_issue_ms'])/int(r['kernels_per_step'])*1e3:5.1f} us per kernel ({r['kernels_per_step']} kernels, issue {r['cpu_issue_ms']} ms, eager loop {r['eager_ms']} ms)")

print("\n== 18. oom.csv and the 64-user row")
print("64 users x 4,096 tokens x 28,672 B =", 64 * 4096 * 28672, "B =", round(64 * 4096 * 28672 / 2**30, 2), "GiB; free after loading 9,003,991,040 B =", round(9003991040 / 2**30, 2), "GiB")
print("predicted maximum batch at 4,096 tokens: 9,003,991,040 / (4,096 x 28,672) =", round(9003991040 / (4096 * 28672), 2))
for r in rd("oom.csv"):
    if r["kind"] == "kv_cache_batch":
        print(f"  batch {r['batch']}: {int(r['kv_bytes'])/2**30:.2f} GiB, fits {r['fits']}")
