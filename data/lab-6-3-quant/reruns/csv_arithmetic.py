"""Exact arithmetic on the committed Lab 6.3 CSVs behind the 2026-12-02 technical review (findings d-6 #1-4, 13-17).
No new measurement: every input is a column of a CSV in the parent folder. Python standard library only.
Usage: python3 csv_arithmetic.py
"""
import csv, statistics as st
from collections import defaultdict
rd = lambda f: list(csv.DictReader(open(f"../{f}")))

print("== 1. decode-profile.csv: the profiler's 'Python issue' time against the unprofiled loop (formats.csv eager_ms)")
fm = {r["format"]: float(r["eager_ms"]) for r in rd("formats.csv")}
for r in rd("decode-profile.csv"):
    f = r["format"].replace("-bit float", "-bit").replace(" (LLM.int8)", "").replace(" (NF4)", "")
    key = {"16-bit": "16-bit float", "8-bit": "8-bit (LLM.int8)", "4-bit": "4-bit (NF4)"}[f]
    print(f"{key:18s} profiled issue {float(r['python_issue_ms']):7.2f} ms | loop {fm[key]:6.2f} ms | ratio {float(r['python_issue_ms'])/fm[key]:.2f} | GPU busy {float(r['gpu_busy_ms']):6.2f} | loop / GPU busy {fm[key]/float(r['gpu_busy_ms']):.2f}")

print("\n== 2. verify-cost.csv: measured pass time against the chapter's floors")
P, BW, FL = 1_310_340_608, 336.2e9, 26.57e12
wfloor = 3_087_428_608 / BW * 1e3
print(f"weight-read floor {wfloor:.2f} ms")
for r in rd("verify-cost.csv"):
    if r["model"] != "1.5B 16-bit":
        continue
    n = int(r["tokens_in_pass"]); ms = float(r["ms"]); cf = 2 * P * n / FL * 1e3
    print(f"n={n:4d} measured {ms:6.2f} ms | compute floor {cf:6.2f} ms | max(floors) {max(cf, wfloor):6.2f} | measured / max(floors) {ms/max(cf, wfloor):.2f}")

print("\n== 3. NF4 against int4 at about the same bits (scheme-perplexity.csv, formats.csv)")
f16 = float([r for r in rd("formats.csv") if r["format"] == "16-bit float"][0]["ppl"])
nf4 = float([r for r in rd("formats.csv") if r["format"] == "4-bit (NF4)"][0]["ppl"])
print(f"NF4 {nf4} = +{100*(nf4/f16-1):.1f} % over 16-bit {f16}")
for r in rd("scheme-perplexity.csv"):
    if r["scheme"].startswith("int4 group"):
        print(f"{r['scheme']:16s} bits {r['bits']} group {r['group']} ppl {r['ppl']} (+{r['ppl_vs_16bit_pct']} %)")

print("\n== 4. spec-decode.csv: eager baselines and the speed-up means")
rows = rd("spec-decode.csv")
eager = [r for r in rows if r["target"] == "1.5B 16-bit" and r["mode"] == "eager"]
plain = {r["prompt"]: float(r["plain_ms_per_token"]) for r in eager}
print("plain ms per token by prompt (eager):", plain, "| median of prompts 0-4:", st.median([plain[str(i)] for i in range(5)]))
ref = st.median([plain[str(i)] for i in range(5)])
for k in (1, 2, 3, 4, 6, 8):
    rk = [r for r in eager if int(r["k"]) == k]
    printed = st.mean(float(r["speedup"]) for r in rk)
    fixed = st.mean((ref if r["prompt"] == "5" else float(r["plain_ms_per_token"])) / float(r["spec_ms_per_token"]) for r in rk)
    five = st.mean(float(r["speedup"]) for r in rk if r["prompt"] != "5")
    print(f"k={k}: mean of printed speed-ups {printed:.4f} | prompt 5 baseline set to {ref:.2f} ms: {fixed:.4f} | mean over prompts 0-4 only {five:.4f}")
print("prompt 5 baseline against the median of the other five: +%.0f %%" % (100 * (plain['5'] / ref - 1)))
print("c = t_draft / t_target recovered from predicted_speedup = tokens_per_round_predicted / (c k + 1):")
cs = defaultdict(list)
for r in rows:
    cs[(r["target"], r["mode"])].append((float(r["predicted_tokens_per_round"]) / float(r["predicted_speedup"]) - 1) / int(r["k"]))
for key, v in cs.items():
    print(f"  {key}: min {min(v):.3f} median {st.median(v):.3f} max {max(v):.3f}")
gp = [float(r["plain_ms_per_token"]) for r in rows if r["target"] == "1.5B 16-bit" and r["mode"] == "graph"]
print(f"graph-mode plain target step: {min(gp):.3f} to {max(gp):.3f} ms; draft step = c x that = {st.median(cs[('1.5B 16-bit','graph')])*st.median(gp):.2f} ms; against the 7 B graph step 22.787 ms: c = {st.median(cs[('1.5B 16-bit','graph')])*st.median(gp)/22.787:.3f}")
print("graph mode, 16-bit target, by k: formula (mean predicted) / measured (mean)")
for k in (1, 2, 3, 4, 6, 8):
    g = [r for r in rows if r["target"] == "1.5B 16-bit" and r["mode"] == "graph" and int(r["k"]) == k]
    print(f"  k={k}: {st.mean(float(r['predicted_speedup']) for r in g):.3f} / {st.mean(float(r['speedup']) for r in g):.3f}")
print("alpha by prompt at k = 3, eager:", {r["prompt"]: r["alpha"] for r in eager if r["k"] == "3"})
for pr in ("3",):
    a = [float(r["alpha"]) for r in eager if r["prompt"] == pr]
    print(f"prompt {pr} alpha averaged over the six k: {st.mean(a):.3f}")

print("\n== 13. dequant-microbench.csv: what the fused kernel reaches")
for r in rd("dequant-microbench.csv"):
    print(f"{r['method']:45s} {r['stored_bytes']} B in {r['ms']} ms = {r['effective_GBps']} GB/s")
print(f"time at the 16-bit product's 321.3 GB/s for 7,741,440 B: {7741440/321.3e9*1e6:.1f} us (+ 5.7 us launch floor = {7741440/321.3e9*1e6+5.7:.1f}); measured 43.5 us")

print("\n== 14. the 7 B ceiling")
print(f"5,853,116,416 / 336.2e9 = {5853116416/BW*1e3:.2f} ms; 4,763,121,664 / 336.2e9 = {4763121664/BW*1e3:.2f} ms; difference in bytes {5853116416-4763121664:,}")

print("\n== 17. activation-outliers.csv: where layers.1.mlp.down_proj ranks")
ao = rd("activation-outliers.csv")
print(ao[0].keys())
vals = sorted(float(r["max_over_median"]) for r in ao)
top = max(ao, key=lambda r: float(r["max_over_median"]))
print(f"{len(ao)} layers | largest {top}")
print(f"min {vals[0]} median {st.median(vals)} max {vals[-1]}")

print("\n== 6/15. the step costs behind c (printed by the notebook, not saved): can spec-decode.csv + verify-cost.csv reproduce them?")
ver = {(r["model"], int(r["tokens_in_pass"])): float(r["ms"]) for r in rd("verify-cost.csv")}
for tt in (13.53,):
    ds = []
    for r in rows:
        if r["target"] == "1.5B 16-bit" and r["mode"] == "graph":
            k = int(r["k"]); E_ = float(r["predicted_tokens_per_round"]); pred = float(r["predicted_speedup"])
            tv = ver.get(("1.5B 16-bit", k + 1), tt)        # the notebook falls back to the target step when k + 1 was not timed
            ds.append(((E_ / pred) * tt - tv) / k)         # predicted = E t_t / (k t_d + t_v)
    print(f"graph: target step {tt} ms (spec-decode.csv plain steps 13.535 to 13.610) -> draft step implied by the 36 runs: {min(ds):.2f} to {max(ds):.2f} ms, median {st.median(ds):.2f}; c = {st.median(ds)/tt:.3f}")
eg = [(float(r["predicted_tokens_per_round"]) / float(r["predicted_speedup"]) - 1) / int(r["k"]) for r in rows if r["target"] == "1.5B 16-bit" and r["mode"] == "eager"]
print(f"eager: t_verify = t_target in the formula, so c = {min(eg):.3f} to {max(eg):.3f} directly; 17.66 / 20.93 = {17.66/20.93:.3f}")
print("graph-step values of the chapter, relative to the 11.94 ms of formats.csv: 12.49 ->", f"{12.488/11.9406-1:+.1%}", "| 13.53 ->", f"{13.53/11.9406-1:+.1%}")
print("4-bit graph step: 7.75 (formats.csv), 8.33 (verify-cost.csv), 9.39 (spec-decode.csv plain median):", f"{8.33/7.7519-1:+.1%}", f"{9.3915/7.7519-1:+.1%}")

print("\n== 6/16. tokens per round, measured against the formula with the alpha of the same runs (16-bit target, mean over the six prompts)")
for mode in ("eager", "graph"):
    for k in (1, 2, 3, 4, 6, 8):
        g = [r for r in rows if r["target"] == "1.5B 16-bit" and r["mode"] == mode and int(r["k"]) == k]
        print(f"{mode:5s} k={k}: measured {st.mean(float(r['tokens_per_round']) for r in g):.3f} | formula {st.mean(float(r['predicted_tokens_per_round']) for r in g):.3f}")
print("Ch 6.3 part 7: E at alpha 0.7, k 4:", round((1 - 0.7**5) / 0.3, 3), "| S at c = 0.3:", round((1 - 0.7**5) / 0.3 / (0.3 * 4 + 1), 3), "| S at c = 0.05:", round((1 - 0.7**5) / 0.3 / (0.05 * 4 + 1), 3))
print("draft kernels by layer count, 1,169 x 24 / 28 =", round(1169 * 24 / 28))

print("\n== 13. decode-profile.csv: bandwidth of the fused 4-bit kernel over the whole model")
nf4_body = 1214085120 - 466747392      # formats.csv weight_bytes minus the 16-bit embedding (233,373,696 x 2 B)
print(f"{nf4_body:,} B in 4.808 ms (196 launches) = {nf4_body/4.808e-3/1e9:.0f} GB/s = {nf4_body/4.808e-3/336.2e9:.0%} of 336.2 GB/s")
