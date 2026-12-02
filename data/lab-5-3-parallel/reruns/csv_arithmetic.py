"""Exact arithmetic on the committed Lab 5.3 CSVs and the chapter's formulas, behind six wordings of Ch 5.3
(no new measurement, no GPU, standard library only).

 1. checkpoint bytes of the 7 B model (Ch 5.3 In production)
 2. the all-reduce message size: 2^24 float32 numbers, and what the bus bandwidth would be for "64 MB" of 10^6 bytes
 3. ring against the naive all-reduce, counted per direction (Ch 5.3 part 2)
 4. published link bandwidths on one per-direction basis, and the ratios (Ch 5.3 part 6; published figures, not measured)
 5. the strong-scaling table split into the part that is communication and the part that is not (Ch 5.3 "What the lab measured")
 6. the 13a weight spread and the chance loss (Lab 5.3 playground 13a)

Run: python3 data/lab-5-3-parallel/reruns/csv_arithmetic.py
"""
import csv
import math
import pathlib

D = pathlib.Path(__file__).resolve().parents[1]
rd = lambda name: list(csv.DictReader((D / name).open()))

print("1. checkpoint of the 7 B model (GB = 10^9 bytes)")
P = 7e9
for label, b in (("weights bf16 + gradients bf16 + Adam state = 16 B (what every GPU holds in training)", 16),
                 ("weights bf16 + Adam state (fp32 master, momentum, variance), no gradients = 2 + 12 = 14 B", 14),
                 ("only the fp32 master weights + momentum + variance = 12 B", 12)):
    print(f"   {b:>2} B/param x 7e9 = {b * P / 1e9:6.1f} GB   {label}")

print("\n2. the all-reduce message and the bus bandwidth")
n_bytes = 2 ** 24 * 4
print(f"   2^24 float32 = {n_bytes:,} bytes = {n_bytes / 1e6:.3f} MB (10^6 B) = {n_bytes / 2 ** 20:.0f} MiB;  256 float32 = {256 * 4:,} bytes = 1 KiB")
for r in rd("allreduce-size.csv"):
    if int(r["message_bytes"]) != n_bytes:
        continue
    w, ms, bus = int(r["processes"]), float(r["median_ms"]), float(r["bus_bandwidth_GBps"])
    f = 2 * (w - 1) / w
    ok = f * n_bytes / (ms / 1000) / 1e9
    wrong = f * 64e6 / (ms / 1000) / 1e9
    print(f"   {w} procs: {ms} ms; 2(N-1)/N x {n_bytes:,} B / time = {ok:.2f} GB/s (csv {bus}); with 64 x 10^6 B it would read {wrong:.2f} GB/s "
          f"({100 * (ok / wrong - 1):.1f} % lower)")

print("\n3. N = 4 workers, vector of S bytes: bytes in each direction and link time (time = bytes in one direction / bandwidth, links full duplex)")
N = 4
naive_in, naive_out = (N - 1), (N - 1)
ring_in = ring_out = 2 * (N - 1) / N
print(f"   naive, worker 0: receives {naive_in} S, then sends {naive_out} S back (one after the other: the sends wait for the last receive) "
      f"-> {naive_in + naive_out} S of link time")
print(f"   ring, every worker: sends {ring_out:.2f} S and receives {ring_in:.2f} S at the same time -> {ring_out:.2f} S of link time")
print(f"   sent plus received: naive worker 0 {naive_in + naive_out} S, ring worker {ring_in + ring_out:.1f} S; link-time ratio {(naive_in + naive_out) / ring_out:.1f} = N")

print("\n4. published bandwidths on one per-direction basis (GB/s)")
links = {"NVLink A100 (600 both directions added)": 600 / 2, "NVLink H100 (900 both directions added)": 900 / 2,
         "PCIe 4.0 x16": 32, "PCIe 5.0 x16": 64, "InfiniBand NDR (400 Gb/s per direction, / 8)": 400 / 8}
for k, v in links.items():
    print(f"   {k:<48} {v:6.1f} GB/s per direction")
a100, h100, p4, p5, ib = 300, 450, 32, 64, 50
print(f"   per direction: NVLink A100 / PCIe 4 = {a100 / p4:.1f}, A100 / IB NDR = {a100 / ib:.1f}, H100 / PCIe 5 = {h100 / p5:.1f}, H100 / IB NDR = {h100 / ib:.1f}")
print(f"   mixed basis the old table invited: 600 / 32 = {600 / 32:.1f}, 900 / 64 = {900 / 64:.1f}; IB NDR / PCIe 4 = {ib / p4:.2f}, PCIe 5 / IB NDR = {p5 / ib:.2f}")
print(f"   gloo bus bandwidth, 2 procs, is {3.301:.2f} GB/s: {a100 / 3.301:.0f} x below the A100 NVLink per-direction figure")

print("\n5. strong scaling (global batch 256), fastest of 4 repeats by step time, as in the chapter's table (ms)")
rows = rd("scaling.csv")
best = {}
for w in (1, 2, 4):
    cand = [r for r in rows if r["scenario"] == "strong" and int(r["processes"]) == w]
    best[w] = min(cand, key=lambda r: float(r["step_ms"]))
    r = best[w]
    print(f"   {w} proc: compute {float(r['compute_ms']):.1f}  wait {float(r['wait_ms']):.1f}  all-reduce block {float(r['allreduce_ms']):.1f}  "
          f"opt {float(r['opt_ms']):.1f}  step {float(r['step_ms']):.1f}   compute+opt {float(r['compute_ms']) + float(r['opt_ms']):.1f}")
g = lambda w, k: float(best[w][k + "_ms"])
nc = lambda w: g(w, "compute") + g(w, "opt")
print(f"   compute + opt: 1 proc {nc(1):.1f} -> 2 procs {nc(2):.1f} -> 4 procs {nc(4):.1f} ms (the same total work, split over more processes)")
print(f"   4 procs: compute + opt alone {nc(4):.1f} ms = {nc(4) / g(1, 'step'):.2f} x the whole 1-process step ({g(1, 'step'):.1f} ms)")
print(f"   step 1 -> 4 procs: +{g(4, 'step') - g(1, 'step'):.1f} ms = compute +{g(4, 'compute') - g(1, 'compute'):.1f}, opt +{g(4, 'opt') - g(1, 'opt'):.1f} "
      f"(not communication: +{nc(4) - nc(1):.1f}), wait +{g(4, 'wait') - g(1, 'wait'):.1f}, all-reduce block +{g(4, 'allreduce') - g(1, 'allreduce'):.1f}")
print(f"   2 -> 4 procs: all-reduce block x{g(4, 'allreduce') / g(2, 'allreduce'):.2f}, compute + opt x{nc(4) / nc(2):.2f}")
allr = [r for r in rows if r["scenario"] == "strong" and int(r["processes"]) in (2, 4)]
print("   load average (1 min) saved with these runs:", sorted({r["machine_load_avg_1min"] for r in rows}))

print("\n6. playground 13a")
for r in rd("failure-seeds.csv"):
    print(f"   {r['mode']:<18} spread {r['weight_spread_between_ranks']}  held-out loss {r['eval_loss_rank0']} / {r['eval_loss_rank1']}")
print(f"   ln 10 = {math.log(10):.4f} (the loss of a guess that gives all 10 classes the same probability)")
