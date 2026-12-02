"""Client against server mean TTFT and ITL in Lab 7.1's main sweep, over the SAME requests (CPU, from the saved CSVs).

Review finding: summarize() drops the first 5 s of each run for the client means (sched_s >= 5), but the server means are
(_sum delta) / (_count delta) of the Prometheus histograms over the whole run, warm-up included. This script recomputes the client
mean over all requests of requests-raw.csv (the same set the server counted, apart from requests that did not finish) and prints the
three offsets. Run from the repository root:  python3 data/lab-7-1-serve/reruns/client_vs_server.py
"""
import csv, pathlib, platform, statistics

D = pathlib.Path(__file__).resolve().parents[1]
raw = list(csv.DictReader((D / "requests-raw.csv").open()))
sweep = list(csv.DictReader((D / "sweep-main.csv").open()))

def itl_mean(rows):  # mean over all gaps: per-request mean ITL weighted by its number of gaps (chunks - 1)
    num = sum(float(r["itl_ms_mean"]) * (int(r["chunks"]) - 1) for r in rows if r["itl_ms_mean"] != "")
    den = sum(int(r["chunks"]) - 1 for r in rows if r["itl_ms_mean"] != "")
    return num / den

print("python", platform.python_version())
print("client TTFT mean: after = scheduled >= 5 s (the table of Ch 7.1), all = every finished request; server = histogram delta over the whole run")
print(f"{'rate':>4} {'sent':>5} {'sent/s':>6} {'n all':>5} | {'after':>8} {'all':>8} {'server':>8} | {'(after-srv)/srv':>15} {'(after-srv)/after':>17} | "
      f"{'all-srv ms':>10} {'all-srv %':>9} | {'send lag mean ms':>16}")
for s in sweep:
    rate = s["offered"]
    rows = [r for r in raw if r["server"] == "main" and r["rate"] == rate]
    after = [float(r["ttft_ms"]) for r in rows if float(r["sched_s"]) >= 5.0]
    allm = [float(r["ttft_ms"]) for r in rows]
    c_after, c_all, srv = float(s["ttft_ms_mean"]), statistics.mean(allm), float(s["server_ttft_ms_mean"])
    lag = statistics.mean(float(r["send_lag_ms"]) for r in rows)
    print(f"{rate:>4} {s['requests_sent']:>5} {int(s['requests_sent']) / 30:6.2f} {len(rows):5d} | {c_after:8.1f} {c_all:8.1f} {srv:8.1f} | "
          f"{100 * (c_after - srv) / srv:14.1f}% {100 * (c_after - srv) / c_after:16.1f}% | {c_all - srv:10.1f} {100 * (c_all - srv) / srv:8.1f}% | {lag:16.2f}")
print()
print("ITL mean (ms): client after warm-up (csv) | client all requests | server")
for s in sweep:
    rate = s["offered"]
    rows = [r for r in raw if r["server"] == "main" and r["rate"] == rate]
    print(f"{rate:>4} {float(s['itl_ms_mean']):8.2f} {itl_mean(rows):8.2f} {float(s['server_itl_ms_mean']):8.2f}")
print()
g = [r for r in sweep if float(r["offered"]) >= 18]
print("rates 18..32, (client after - server) / server: %.1f to %.1f %%; divided by the client mean instead: %.1f to %.1f %%" % (
    min(100 * (float(r["ttft_ms_mean"]) - float(r["server_ttft_ms_mean"])) / float(r["server_ttft_ms_mean"]) for r in g),
    max(100 * (float(r["ttft_ms_mean"]) - float(r["server_ttft_ms_mean"])) / float(r["server_ttft_ms_mean"]) for r in g),
    min(100 * (float(r["ttft_ms_mean"]) - float(r["server_ttft_ms_mean"])) / float(r["ttft_ms_mean"]) for r in g),
    max(100 * (float(r["ttft_ms_mean"]) - float(r["server_ttft_ms_mean"])) / float(r["ttft_ms_mean"]) for r in g)))
r32 = [r for r in sweep if r["offered"] == "32"][0]
gap = float(r32["ttft_ms_mean"]) - float(r32["server_ttft_ms_mean"])
rows = [r for r in raw if r["server"] == "main" and r["rate"] == "32"]
true = statistics.mean(float(r["ttft_ms"]) for r in rows) - float(r32["server_ttft_ms_mean"])
print(f"at 32 requests/s: gap in the table {gap:.1f} ms, of which the warm-up window explains {gap - true:.1f} ms ({100 * (gap - true) / gap:.1f} %); offset left {true:.1f} ms")
