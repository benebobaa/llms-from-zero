"""GPU rerun of Lab 7.1 steady-window capacity: open loop, 128 in / 128 out, Poisson,
rates 18, 19, 20, 21, 22, 24 requests/s, 3 repeats of 60 s each.

Same vLLM server settings as Lab 7.1's main sweep (--dtype float16 --max-model-len 4096
--gpu-memory-utilization 0.80, default --max-num-seqs). Throughput is counted over the
steady window [15 s, 60 s] (excluding the first 15 s and the drain) from the server's
Prometheus counters (vllm:request_success_total, vllm:generation_tokens_total,
vllm:prompt_tokens_total), following Lab 7.2's method.

Writes capacity-repeat.csv in LAB_OUT_DIR (or the script's directory by default).

Run on the ai VM with the Lab 6.2/7.1 vLLM venv:
    LAB_OUT_DIR=. /home/book/work/lfs62/vllm-venv/bin/python capacity_repeat.py > capacity_repeat-output.txt
"""
import asyncio
import csv
import importlib.metadata
import os
import pathlib
import platform
import random
import re
import statistics
import subprocess
import time

import httpx


def find_source():
    here = pathlib.Path(__file__).resolve()
    for cand in (
        here.parents[3] / "notebooks/src/lab-7-1-serve.py" if len(here.parents) > 3 else pathlib.Path("__none__"),
        here.parent / "lab-7-1-serve.py",
        pathlib.Path("notebooks/src/lab-7-1-serve.py"),
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError("lab-7-1-serve.py not found")


def load_lab_helpers(src_path):
    text = src_path.read_text(encoding="utf-8")
    cells = re.split(r"^# %%.*$", text, flags=re.M)
    ns = {"__file__": str(src_path)}
    for c in cells:
        if "MODEL_ID =" in c and "def save_csv" in c:
            exec(compile(c, str(src_path), "exec"), ns)
        elif "def start_server(" in c:
            exec(compile(c.split("\nstartup_rows = []")[0], str(src_path), "exec"), ns)
        elif "def make_prompt(" in c:
            exec(compile(c.split("\nif srv:")[0], str(src_path), "exec"), ns)
    return ns


SRC = find_source()
ns = load_lab_helpers(SRC)
assert ns["HAVE_VLLM"], "NVIDIA GPU and vLLM required"

BASE = ns["BASE"]
SERVED = ns["SERVED"]
make_prompt = ns["make_prompt"]
parse_metrics = ns["parse_metrics"]
metric = ns["metric"]
pct = ns["pct"]
run_async = ns["run_async"]

out_base = pathlib.Path(os.environ.get("LAB_OUT_DIR", str(pathlib.Path(__file__).resolve().parent)))
out_base.mkdir(parents=True, exist_ok=True)

RATES = [18, 19, 20, 21, 22, 24]
REPEATS = 3
DURATION = 60.0
WIN = (15.0, 60.0)
N_IN, N_OUT = 128, 128


async def stream_req(client, prompt, n_out, t_sched, t0_run, results):
    rec = {"status": None, "error": "", "chunks": 0, "sched_s": t_sched - t0_run, "send_lag_ms": 0.0, "cancelled": False}
    results.append(rec)
    body = {"model": SERVED, "prompt": prompt, "max_tokens": n_out, "temperature": 0, "ignore_eos": True, "stream": True}
    t_send, stamps = time.perf_counter(), []
    rec["send_lag_ms"] = (t_send - t_sched) * 1e3
    try:
        async with client.stream("POST", f"{BASE}/v1/completions", json=body) as r:
            rec["status"] = r.status_code
            if r.status_code != 200:
                rec["error"] = (await r.aread()).decode(errors="replace")[:300]
            else:
                async for line in r.aiter_lines():
                    if line.startswith("data:") and "[DONE]" not in line:
                        stamps.append(time.perf_counter())
    except asyncio.CancelledError:
        rec["cancelled"] = True
        raise
    except Exception as e:
        rec["error"] = repr(e)[:200]
    finally:
        rec["chunks"] = len(stamps)
        if stamps:
            rec["ttft_ms"] = (stamps[0] - t_sched) * 1e3
            rec["itl"] = [(b - a) * 1e3 for a, b in zip(stamps, stamps[1:])]
    return rec


async def counter_poller(stop, store, every=0.25):
    async with httpx.AsyncClient(timeout=5.0, limits=httpx.Limits(max_connections=None)) as c:
        while not stop.is_set():
            t = time.perf_counter()
            try:
                m = parse_metrics((await c.get(f"{BASE}/metrics")).text)
                store.append({
                    "ts": time.time(),
                    "running": metric(m, "vllm:num_requests_running"),
                    "waiting": metric(m, "vllm:num_requests_waiting"),
                    "kv": metric(m, "vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"),
                    "prompt": metric(m, "vllm:prompt_tokens_total"),
                    "gen": metric(m, "vllm:generation_tokens_total"),
                    "done": metric(m, "vllm:request_success_total"),
                    "preemptions": metric(m, "vllm:num_preemptions_total"),
                })
            except Exception:
                pass
            await asyncio.sleep(max(0.0, every - (time.perf_counter() - t)))


async def open_loop_no_drain(rate, duration, seed):
    rng = random.Random(seed)
    arrivals, t = [], 0.0
    while True:
        t += rng.expovariate(rate)
        if t >= duration:
            break
        arrivals.append(t)
    prompts = [make_prompt(seed * 1_000_003 + i, N_IN) for i in range(len(arrivals))]
    store, stop, tasks, results = [], asyncio.Event(), [], []
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    async with httpx.AsyncClient(timeout=None, limits=limits) as client:
        t0, t0_wall = time.perf_counter(), time.time()
        pol = asyncio.create_task(counter_poller(stop, store))
        for i, a in enumerate(arrivals):
            await asyncio.sleep(max(0.0, t0 + a - time.perf_counter()))
            tasks.append(asyncio.create_task(stream_req(client, prompts[i], N_OUT, t0 + a, t0, results)))
        await asyncio.sleep(max(0.0, t0 + duration - time.perf_counter()))
        pending = [tk for tk in tasks if not tk.done()]
        for p in pending:
            p.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        stop.set()
        await pol
    return {
        "rate": rate,
        "duration": duration,
        "seed": seed,
        "arrivals_count": len(arrivals),
        "t0_wall": t0_wall,
        "results": results,
        "cancelled": len(pending),
        "store": store,
    }


async def wait_idle(timeout=120.0):
    t = time.time()
    async with httpx.AsyncClient(timeout=5.0) as c:
        while time.time() - t < timeout:
            m = parse_metrics((await c.get(f"{BASE}/metrics")).text)
            if metric(m, "vllm:num_requests_running") == 0 and metric(m, "vllm:num_requests_waiting") == 0:
                return time.time() - t
            await asyncio.sleep(0.5)
    return float("nan")


def nearest(store, t_wall):
    return min(store, key=lambda s: abs(s["ts"] - t_wall))


def summarize_steady(run, rep):
    store = run["store"]
    a = nearest(store, run["t0_wall"] + WIN[0])
    b = nearest(store, run["t0_wall"] + WIN[1])
    dt = b["ts"] - a["ts"]
    d_done = b["done"] - a["done"]
    d_gen = b["gen"] - a["gen"]
    d_prompt = b["prompt"] - a["prompt"]
    d_preempt = b["preemptions"] - a["preemptions"]
    win_store = [s for s in store if a["ts"] <= s["ts"] <= b["ts"]]

    # Client-side latencies over requests arriving in [15 s, 55 s), counting requests still without a first token at 60 s at their lower bound
    meas = [r for r in run["results"] if r["status"] == 200 and r["chunks"] > 0 and WIN[0] <= r["sched_s"] < WIN[1] - 5.0]
    late = [r for r in run["results"] if WIN[0] <= r["sched_s"] < WIN[1] - 5.0 and not (r["status"] == 200 and r["chunks"] > 0)]
    ttft = [r["ttft_ms"] for r in meas] + [(WIN[1] - r["sched_s"]) * 1e3 for r in late]
    itl = [g for r in meas for g in r["itl"]]
    lags = [r["send_lag_ms"] for r in run["results"]]

    return {
        "offered": run["rate"],
        "repeat": rep,
        "seed": run["seed"],
        "duration_s": run["duration"],
        "window_start_s": round(a["ts"] - run["t0_wall"], 2),
        "window_end_s": round(b["ts"] - run["t0_wall"], 2),
        "window_s": round(dt, 2),
        "requests_sent": run["arrivals_count"],
        "actual_arrival_rate_per_s": round(run["arrivals_count"] / run["duration"], 2),
        "requests_per_s": round(d_done / dt, 2),
        "requests_per_s_from_out_tokens": round(d_gen / N_OUT / dt, 2),
        "requests_per_s_from_in_tokens": round(d_prompt / N_IN / dt, 2),
        "output_tokens_per_s": round(d_gen / dt, 1),
        "prompt_tokens_per_s": round(d_prompt / dt, 1),
        "running_max": int(max(s["running"] for s in store)),
        "running_median_win": round(statistics.median(s["running"] for s in win_store), 1),
        "waiting_max": int(max(s["waiting"] for s in store)),
        "waiting_at_15s": int(a["waiting"]),
        "waiting_at_60s": int(b["waiting"]),
        "kv_usage_max": round(max(s["kv"] for s in store), 3),
        "preemptions_win": int(d_preempt),
        "requests_measured": len(meas),
        "no_first_token": len(late),
        "ttft_ms_p50": round(pct(ttft, 0.5), 1) if ttft else "",
        "ttft_ms_p95": round(pct(ttft, 0.95), 1) if ttft else "",
        "ttft_ms_p99": round(pct(ttft, 0.99), 1) if ttft else "",
        "itl_ms_p50": round(pct(itl, 0.5), 2) if itl else "",
        "itl_ms_p99": round(pct(itl, 0.99), 2) if itl else "",
        "send_lag_ms_p99": round(pct(lags, 0.99), 2) if lags else "",
        "cancelled_at_end": run["cancelled"],
    }


driver = subprocess.run(
    ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
    capture_output=True, text=True, check=True,
).stdout.strip()
print(
    f"Python {platform.python_version()} | vLLM {ns['VLLM_VERSION']} | httpx {importlib.metadata.version('httpx')} "
    f"| GPU: {ns['MACHINE']} | driver {driver}",
    flush=True,
)

rows = []
csv_path = out_base / "capacity-repeat.csv"
srv = None
try:
    srv = ns["start_server"]("capacity")
    print("warm-up: 6 s at 4 requests/s (discarded)", flush=True)
    run_async(open_loop_no_drain(4, 6.0, seed=99))
    run_async(wait_idle())
    time.sleep(3)

    print(
        f"{'rate':>4} {'rep':>3} {'sent/s':>6} | {'req/s':>6} {'out/128':>7} {'in/128':>6} {'tok/s':>7} | "
        f"{'runMax':>6} {'w@15':>4} {'w@60':>4} {'wMax':>4} | {'TTFT p50':>8} {'p99':>8} {'ITL p50':>7} {'lag99':>6}",
        flush=True,
    )
    for rep in range(1, REPEATS + 1):
        for rate in RATES:
            seed = 71000 + rep * 1000 + int(rate * 10)
            run = run_async(open_loop_no_drain(rate, DURATION, seed=seed))
            row = summarize_steady(run, rep)
            rows.append(row)
            print(
                f"{row['offered']:4d} {rep:3d} {row['actual_arrival_rate_per_s']:6.2f} | "
                f"{row['requests_per_s']:6.2f} {row['requests_per_s_from_out_tokens']:7.2f} {row['requests_per_s_from_in_tokens']:6.2f} "
                f"{row['output_tokens_per_s']:7.1f} | {row['running_max']:6d} {row['waiting_at_15s']:4d} "
                f"{row['waiting_at_60s']:4d} {row['waiting_max']:4d} | {row['ttft_ms_p50']:8.1f} {row['ttft_ms_p99']:8.1f} "
                f"{row['itl_ms_p50']:7.2f} {row['send_lag_ms_p99']:6.2f}",
                flush=True,
            )
            with csv_path.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
            run_async(wait_idle())
            time.sleep(3)

    # Sort rows by (offered, repeat) for tidy committed CSV
    rows.sort(key=lambda r: (r["offered"], r["repeat"]))
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"\nsaved {csv_path} ({len(rows)} rows)", flush=True)

    print("\n=== Summary by offered rate (median and min-max range across 3 repeats, steady window 15-60 s) ===", flush=True)
    for rate in RATES:
        sub = [r for r in rows if r["offered"] == rate]
        rps = [r["requests_per_s"] for r in sub]
        rps_out = [r["requests_per_s_from_out_tokens"] for r in sub]
        tps = [r["output_tokens_per_s"] for r in sub]
        wmax = [r["waiting_max"] for r in sub]
        w60 = [r["waiting_at_60s"] for r in sub]
        print(
            f"  {rate:2d} req/s | done: med {statistics.median(rps):5.2f} ({min(rps):.2f}..{max(rps):.2f}) req/s "
            f"| out/128: med {statistics.median(rps_out):5.2f} ({min(rps_out):.2f}..{max(rps_out):.2f}) req/s "
            f"| tok/s: med {statistics.median(tps):6.1f} ({min(tps):.1f}..{max(tps):.1f}) "
            f"| w@60: {w60} wMax: {wmax}",
            flush=True,
        )
finally:
    if srv is not None:
        ns["stop_server"](srv)
    print("vLLM servers still running:", [s.name for s in ns["RUNNING"]], flush=True)
