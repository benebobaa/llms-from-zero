"""Exact arithmetic on the committed Lab 6.2 CSVs behind the 2026-12-02 technical review (findings d-6 #10, 11, 23).
No new measurement. Python standard library only. Usage: python3 csv_arithmetic.py
"""
import csv, statistics as st
rd = lambda f: list(csv.DictReader(open(f"../{f}")))

print("== 11. requests-raw.csv at 64 users: the slowest first token of the run")
rows = [r for r in rd("requests-raw.csv") if r["concurrency"] == "64"]
t = sorted(float(r["ttft_ms"]) for r in rows)
print(f"{len(t)} requests (repeats {sorted(set(r['repeat'] for r in rows))}): median {st.median(t):.1f} ms, p95 (index 0.95 n) {t[int(0.95*len(t))-1]:.1f} ms, maximum {t[-1]:.1f} ms")
for rp in sorted(set(r["repeat"] for r in rows)):
    tt = [float(r["ttft_ms"]) for r in rows if r["repeat"] == rp]
    print(f"  repeat {rp}: {len(tt)} requests, maximum {max(tt):.1f} ms")
pc = {r["case"] if "case" in r else list(r.values())[0]: r for r in rd("prefix-cache.csv")}
print("prefix-cache.csv columns:", list(rd("prefix-cache.csv")[0].keys()))
print(f"vLLM prefill rate from part 5: 2,080 tokens in 269.5 ms = {2080/0.2695:,.0f} tokens/s -> 16,384 tokens take {16384/(2080/0.2695):.2f} s; at Ch 6.1's 6,743 tokens/s: {16384/6743:.2f} s")

print("\n== 10. vLLM memory arithmetic (server-startup.csv, failure-startup.csv)")
cap = 0.80 * 11.63
print(f"cap = 0.80 x 11.63 GiB = {cap:.2f} GiB; logged KV memory 5.59 GiB -> everything else {cap-5.59:.2f} GiB; model loading 2.98 GiB -> remainder {cap-5.59-2.98:.2f} GiB")
print(f"2,976 blocks x 64 tokens x 28,672 B = {2976*64*28672/2**30:.3f} GiB; logged 5.59 GiB; difference {5.59-2976*64*28672/2**30:.3f} GiB = {(5.59-2976*64*28672/2**30)*2**30/(64*28672):.0f} blocks")
print(f"0.99 run: 229,376 tokens x 28,672 B = {229376*28672/2**30:.2f} GiB; 0.80 run: 190,464 tokens = {190464*28672/2**30:.2f} GiB; difference {(229376-190464)*28672/2**30:.2f} GiB; cap difference 0.19 x 11.63 = {0.19*11.63:.2f} GiB")
print(f"3 GiB taken run: 116,736 tokens x 28,672 B = {116736*28672/2**30:.2f} GiB; free 8.31 GiB at start")

print("\n== 23. small items")
print(f"128 users, compute side 14.83 ms: 128 / 0.01483 = {128/0.01483:.0f} tokens/s (the chapter prints 8,633: the unrounded step gives it)")
b = {r["batch"]: r for r in rd("hand-loop-batch.csv")}
print("hand-loop-batch.csv columns:", list(rd("hand-loop-batch.csv")[0].keys()))
print("per-user speed at 64 users in vLLM 48.3 tok/s against the hand loop at batch 1 (53.3): ratio", round(48.3/53.3, 3))
