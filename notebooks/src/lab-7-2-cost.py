# %% [markdown]
# # Lab 7.2 · Capacity and Cost per Token
#
# **Goal:** turn the measurements of Lab 7.1 into two numbers a service owner needs: *how many users one GPU
# carries at a latency target* and *what a million tokens cost to produce*. You write the formula by hand,
# **measure the GPU's power draw** (`nvidia-smi --query-gpu=power.draw`) while a vLLM server runs the Lab 7.1
# workload at several request rates and at several concurrencies, measure what a long prompt costs next to a long
# answer, fit the cost of one input token and one output token, build a small cost calculator whose hourly price
# is a parameter you set, and then get three wrong answers from correct numbers on purpose.
#
# **Runs on:** the capacity table and the calculator (sections 2 and 6) need only Python and NumPy. The measurements
# (sections 3 to 5) need an NVIDIA GPU with at least 12 GB and vLLM; the book's numbers are from an RTX 3060 12 GB.
# The server is started by the notebook as a child process bound to `127.0.0.1` and stopped again by its PID. The
# GPU's power comes from the driver (`nvidia-smi`), which reports **board power only**: not the CPU, the memory
# of the host, the power supply's losses or the cooling.
#
# **What is measured, what is assumed, what is not run here.** Measured: throughput, latency, GPU board power and
# energy, on this card. Assumed: every price (electricity, the card's price and life, the think time of a user)
# is a labelled parameter at the top of section 2 that you change. Quoted: two cloud GPU prices and a token price
# list, each with its URL and the date it was fetched. Not run here: any GPU other than the 3060 (so a cloud
# price is for a card whose speed this lab did not measure), wall-socket power, several GPUs, FP8.
#
# **Versions tested:** printed by the last cell.

# %%
import asyncio
import bisect
import collections
import concurrent.futures
import csv
import datetime
import importlib.metadata
import json
import math
import os
import pathlib
import platform
import random
import re
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
import warnings

warnings.filterwarnings("ignore")
import numpy as np

try:
    VLLM_VERSION = importlib.metadata.version("vllm")
except importlib.metadata.PackageNotFoundError:
    VLLM_VERSION = None
ON_GPU = shutil.which("nvidia-smi") is not None
HAVE_VLLM = ON_GPU and VLLM_VERSION is not None
QUICK = os.environ.get("LAB_QUICK") == "1"  # a short smoke run for debugging; the book's numbers are from the full run
print("vLLM:", VLLM_VERSION, "| NVIDIA GPU found:", ON_GPU, "| quick mode:", QUICK)

# The serving model of Vols 6-7 (data/models.json), pinned to one revision, as in Lab 7.1.
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
SERVED, PORT = "qwen", 8022
BASE = f"http://127.0.0.1:{PORT}"  # loopback only
WORK = pathlib.Path(os.environ.get("LAB_WORK", ".work/lab-7-2"))
WORK.mkdir(parents=True, exist_ok=True)


def out_dir():
    forced = os.environ.get("LAB_OUT_DIR")
    if forced:
        d = pathlib.Path(forced)
        d.mkdir(parents=True, exist_ok=True)
        return d
    for candidate in (pathlib.Path("data"), pathlib.Path("../data")):
        if candidate.is_dir():
            d = candidate / "lab-7-2-cost"
            d.mkdir(parents=True, exist_ok=True)
            return d
    return pathlib.Path(".")


def save_csv(name, rows):
    path = out_dir() / name
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("saved", path, f"({len(rows)} rows)")


def pct(xs, q):
    """Nearest-rank percentile (q in 0..1): the value of an actual request."""
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def gpu_name():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip().splitlines()[0]
    except Exception:
        return f"{platform.system()} {platform.machine()} (no NVIDIA GPU)"


MACHINE = gpu_name()

# %% [markdown]
# ## 1 · Predict first
#
# Write your answers down before you run anything. You have Lab 7.1's numbers: on this card, for 128 prompt
# tokens in and 128 tokens out, the knee was at 20 requests per second, the throughput ceiling 19.3 requests
# per second (2,470 output tokens per second), and the p95 TTFT was 118.9 ms at 16 requests per second and
# 293.3 ms at 20. Ch 6.1 measured a prefill speed of 6,743 tokens per second at 4,096 tokens.
#
# 1. **Idle and full power.** The card's power limit is 170 W. With the model loaded and no request in flight, how
#    many watts does it draw? At the throughput ceiling?
# 2. **Energy per million tokens.** At the ceiling, how many kilowatt-hours does a million output tokens take?
#    (Answer from your two power guesses and 2,470 tokens per second.)
# 3. **Utilisation.** If the card is paid for by the hour and only serves 10 % of its ceiling, does a million tokens
#    cost about the same, 2 times, 5 times or 10 times what it costs at the ceiling?
# 4. **Input against output.** One input token (a prompt token) or one output token: which costs the GPU more
#    time, and by what factor, on a busy server?
# 5. **Prompt length.** A request with 1,024 prompt tokens and 128 output tokens instead of 128 and 128: how
#    does the server's capacity in requests per second change?
# 6. **Capacity.** How many users does the card carry at a p95 TTFT of 200 ms, if each user sends one request a
#    minute?

# %%
PREDICT = {"idle_watts": None, "full_load_watts": None, "kwh_per_million_output_tokens_at_ceiling": None,
           "cost_ratio_at_10pct_utilisation": None, "input_vs_output_token_gpu_time": None,
           "capacity_req_per_s_at_1024_in": None, "users_at_p95_200ms": None}
print("write your predictions into PREDICT:", list(PREDICT))

# %% [markdown]
# ## 2 · Build: capacity and cost per million tokens, by hand
#
# **Capacity.** A *service level target* is a sentence such as "p95 TTFT at most 200 ms". The capacity at that
# target is the highest request rate at which a measured run still meets it. We take the open-loop sweep of
# Lab 7.1 (`data/lab-7-1-serve/sweep-main.csv`; the five columns we need are copied below so this notebook runs
# on its own) and read off, for each target, the highest *measured* rate that meets it. No interpolation: between
# two measured rates we know nothing.
#
# **Users.** Requests per second are not users. If one user sends a request every `THINK_S` seconds on average,
# then `users = rate × THINK_S`. `THINK_S` is an **assumption** (a chat user may send one message a minute; an
# automated client many per second): change it.
#
# **Cost per million tokens.** If the machine costs `H` dollars an hour and produces `T` tokens per second:
#
# ```
# tokens per hour      = 3600 × T
# cost per token       = H ÷ (3600 × T)
# cost per million     = H ÷ (3600 × T) × 1,000,000
# ```
#
# and the utilisation `u` enters through `T`: a card that could do `T_max` but serves a share `u` of it makes
# `T = u × T_max` tokens per second, and the hour costs the same.

# %%
# --- ASSUMPTIONS: every number here is yours to change; none is a quote ------------------------------------
THINK_S = 60.0            # seconds between two requests of one user (assumption)
CARD_USD = 300.0          # what the card cost, in dollars (assumption: look up what a card costs where you are)
CARD_YEARS = 3.0          # years it is used, 24 hours a day (assumption)
KWH_USD = 0.10            # electricity, dollars per kWh (assumption: use your tariff)
HOST_WATTS = 0.0          # extra watts for the host machine, not measured here (assumption; 0 = GPU board only)
# --- QUOTED PRICES, fetched 2026-11-30 from the providers' own pages; not for this card (see below) ----------
CLOUD_PRICES = [
    # (what, USD per hour, URL, date fetched)
    ("Runpod RTX 3090 24 GB, Secure Cloud", 0.50, "https://www.runpod.io/pricing", "2026-11-30"),
    ("Runpod RTX 3090 24 GB, Community Cloud", 0.22, "https://www.runpod.io/pricing", "2026-11-30"),
    ("Runpod L4 24 GB, Secure Cloud", 0.69, "https://www.runpod.io/pricing", "2026-11-30"),
]
# A token price list (output tokens against input tokens), fetched 2026-11-30 from
# https://platform.claude.com/docs/en/about-claude/pricing : USD per million input / output tokens
API_PRICES = [("Claude Opus 5.5", 4.0, 20.0), ("Claude Sonnet 5.5", 2.0, 10.0), ("Claude Haiku 5.5 (prompts up to 100,000 tokens)", 0.10, 0.50)]

# Lab 7.1's open-loop sweep (data/lab-7-1-serve/sweep-main.csv, RTX 3060, vLLM 0.34.0, 128 tokens in and out,
# 30 s per rate): offered req/s, throughput req/s, throughput tokens/s, TTFT p95 ms, TTFT p99 ms, ITL p99 ms.
SWEEP_71 = [
    (2, 1.89, 241.8, 52.1, 67.2, 27.0), (4, 3.9, 498.8, 70.8, 82.3, 27.96), (8, 6.9, 883.4, 83.8, 93.7, 31.11),
    (12, 11.68, 1495.4, 95.9, 110.1, 49.24), (16, 15.66, 2004.5, 118.9, 128.0, 53.71), (18, 17.5, 2239.6, 186.9, 209.5, 93.42),
    (20, 18.44, 2360.3, 293.3, 349.9, 133.26), (22, 18.83, 2409.7, 2924.4, 3019.6, 205.98), (24, 18.19, 2328.4, 4055.6, 4352.8, 187.58),
    (28, 19.12, 2447.4, 10166.0, 12168.2, 172.55), (32, 19.29, 2469.6, 15038.7, 15476.2, 230.94),
]
for cand in ("data/lab-7-1-serve/sweep-main.csv", "../data/lab-7-1-serve/sweep-main.csv"):
    if pathlib.Path(cand).exists():
        rows = list(csv.DictReader(open(cand)))
        from_csv = [(float(r["offered"]), float(r["throughput_req_per_s"]), float(r["throughput_tokens_per_s"]),
                     float(r["ttft_ms_p95"]), float(r["ttft_ms_p99"]), float(r["itl_ms_p99"])) for r in rows]
        assert [tuple(map(float, t)) for t in SWEEP_71] == from_csv, "the copy in this notebook differs from the CSV"
        print("the copied sweep equals", cand)
        break
CEILING_TOK_S = max(r[2] for r in SWEEP_71)
CEILING_REQ_S = max(r[1] for r in SWEEP_71)
print(f"ceiling in Lab 7.1: {CEILING_REQ_S} requests/s = {CEILING_TOK_S} output tokens/s")


def capacity(sweep, p95_target_ms):
    """Highest measured offered rate whose p95 TTFT is at most the target (None if even the lowest fails)."""
    ok = [r for r in sweep if r[3] <= p95_target_ms]
    return max(ok, key=lambda r: r[0]) if ok else None


TARGETS_MS = [100, 200, 500, 1000]
cap_rows = []
print(f"{'p95 TTFT target':>16} {'capacity req/s':>15} {'p95 there':>10} {'tokens/s':>9} {'users at THINK_S':>17} {'share of ceiling':>17}")
for tgt in TARGETS_MS:
    r = capacity(SWEEP_71, tgt)
    if r is None:
        print(f"{tgt:>13} ms   not met at any measured rate")
        continue
    users = r[0] * THINK_S
    print(f"{tgt:>13} ms {r[0]:>15} {r[3]:>8.1f} ms {r[2]:>9.0f} {users:>17,.0f} {r[2] / CEILING_TOK_S:>16.0%}")
    cap_rows.append({"p95_ttft_target_ms": tgt, "capacity_req_per_s": r[0], "p95_ttft_ms_there": r[3], "tokens_per_s_there": r[2],
                     "next_rate_measured_req_per_s": min([x[0] for x in SWEEP_71 if x[0] > r[0]] or [""]),
                     "users_at_think_s": users, "think_s_assumed": THINK_S, "share_of_ceiling": round(r[2] / CEILING_TOK_S, 3)})
save_csv("capacity.csv", cap_rows)


def cost_per_mtok(usd_per_hour, tokens_per_s):
    """The formula of this section."""
    return usd_per_hour / (3600.0 * tokens_per_s) * 1e6


def hourly_owned(watts):
    """A card you own: its price spread over CARD_YEARS (24 h a day) plus electricity at `watts` (+ HOST_WATTS)."""
    return CARD_USD / (CARD_YEARS * 8760.0) + KWH_USD * (watts + HOST_WATTS) / 1000.0


print("\nworked example of the formula (the hourly cost is a made-up 0.20 $/h, only to show the arithmetic):")
for u in (1.0, 0.5, 0.1):
    t = u * CEILING_TOK_S
    print(f"  utilisation {u:>4.0%}: {t:7.1f} tokens/s -> {3600 * t / 1e6:6.2f} M tokens/hour -> ${cost_per_mtok(0.20, t):.4f} per million tokens")

# %% [markdown]
# ## 3 · Start the server and the power meter
#
# `nvidia-smi --query-gpu=power.draw ... -lms 200` prints one line per 200 ms until it is stopped. On an Ampere
# card the driver reports the **average over the last second**, so one reading is smooth; windows of 20 seconds are
# plenty. The notebook starts the meter as a child process, keeps every reading with its time stamp, and stops the
# meter by its PID at the end. We read the meter before the server starts (the GPU with nothing on it), then with
# the server up and idle (the model's 3 GB resident, no request), then under load.

# %%
class PowerMeter:
    FIELDS = "timestamp,power.draw,utilization.gpu,clocks.sm,clocks.mem,memory.used,temperature.gpu,pstate"

    def __init__(self, period_ms=200):
        self.samples, self.proc, self.period_ms = [], None, period_ms  # (epoch s, watts, util %, sm MHz, mem MHz, MiB, C, pstate)

    def start(self):
        self.proc = subprocess.Popen(["nvidia-smi", f"--query-gpu={self.FIELDS}", "--format=csv,noheader,nounits", "-lms", str(self.period_ms)],
                                     stdout=subprocess.PIPE, text=True, bufsize=1)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            p = [x.strip() for x in line.split(",")]
            try:
                ts = datetime.datetime.strptime(p[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
                self.samples.append((ts, float(p[1]), float(p[2]), float(p[3]), float(p[4]), float(p[5]), float(p[6]), p[7]))
            except (ValueError, IndexError):
                pass

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()  # this process only, by its handle
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def window(self, t_a, t_b):
        ts = [s[0] for s in self.samples]
        return self.samples[bisect.bisect_left(ts, t_a): bisect.bisect_right(ts, t_b)]


def power_stats(samples):
    w = [s[1] for s in samples]
    return {"n_samples": len(w), "power_w_mean": round(statistics.mean(w), 1), "power_w_min": min(w), "power_w_max": max(w),
            "gpu_util_pct_mean": round(statistics.mean(s[2] for s in samples), 1), "sm_clock_mhz_mean": round(statistics.mean(s[3] for s in samples)),
            "mem_clock_mhz_mean": round(statistics.mean(s[4] for s in samples)), "mem_used_mib": samples[-1][5], "temp_c_mean": round(statistics.mean(s[6] for s in samples), 1),
            "pstates": "/".join(sorted({s[7] for s in samples}))}


VLLM_BIN = str(pathlib.Path(sys.executable).parent / "vllm")
RUNNING, PHASES = [], []  # PHASES: (label, t_start, t_end) of every measured window, for the power trace


class ServerFailed(Exception):
    pass


class Server:
    def __init__(self, name, proc, log_path):
        self.name, self.proc, self.log_path, self.startup_s = name, proc, log_path, None

    def log(self):
        return pathlib.Path(self.log_path).read_text(errors="replace")


if HAVE_VLLM:
    import httpx


def start_server(name, extra=(), max_model_len=4096, util=0.80, wait_s=900):
    """Start `vllm serve` on 127.0.0.1 in its own process group and wait for /health (as in Lab 7.1)."""
    log_path = WORK / f"server-{name}.log"
    cmd = [VLLM_BIN, "serve", MODEL_ID, "--revision", REVISION, "--host", "127.0.0.1", "--port", str(PORT),
           "--dtype", "float16", "--served-model-name", SERVED, "--max-model-len", str(max_model_len),
           "--gpu-memory-utilization", str(util), *extra]
    print("$", " ".join(cmd[1:]))
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=open(log_path, "w"), stderr=subprocess.STDOUT, start_new_session=True)
    srv = Server(name, proc, log_path)
    RUNNING.append(srv)
    while time.time() - t0 < wait_s:
        if proc.poll() is not None:
            RUNNING.remove(srv)
            raise ServerFailed(f"server '{name}' exited with code {proc.returncode} after {time.time() - t0:.0f} s")
        try:
            if httpx.get(f"{BASE}/health", timeout=2).status_code == 200:
                srv.startup_s = time.time() - t0
                print(f"server '{name}' ready after {srv.startup_s:.0f} s")
                return srv
        except Exception:
            pass
        time.sleep(1)
    stop_server(srv)
    raise ServerFailed(f"server '{name}' not ready after {wait_s} s")


def stop_server(srv):
    """Stop the server this notebook started, by its process group (its own PID), never by name."""
    if srv is None:
        return
    try:
        os.killpg(srv.proc.pid, signal.SIGINT)
        srv.proc.wait(90)
    except Exception:
        pass
    try:
        os.killpg(srv.proc.pid, signal.SIGKILL)  # anything the server's own children left behind
    except ProcessLookupError:
        pass
    srv.proc.wait()
    if srv in RUNNING:
        RUNNING.remove(srv)
    time.sleep(4)
    print(f"server '{srv.name}' stopped")


meter = PowerMeter()
if ON_GPU:
    meter.start()
    import atexit
    atexit.register(meter.stop)
    atexit.register(lambda: [stop_server(s) for s in list(RUNNING)])

IDLE_S = 8.0 if QUICK else 30.0
idle_rows, srv = [], None
if HAVE_VLLM:
    time.sleep(2)
    ta = time.time()
    time.sleep(IDLE_S)
    tb = time.time()
    PHASES.append(("idle-no-server", ta, tb))
    idle_rows.append({"phase": "gpu idle, no server process", "window_s": IDLE_S, **power_stats(meter.window(ta, tb))})
    srv = start_server("cost")
    print("idle, nothing running on the card:", idle_rows[0])
else:
    print("no GPU or no vLLM installed: skipping the measurement sections (2 and 6 still run)")

# %% [markdown]
# ## 4 · Measure: power and throughput under load
#
# The load generator is Lab 7.1's (Poisson arrivals drawn in advance, unlimited client connections, latency from
# the scheduled arrival, fixed token counts with `ignore_eos`), with three changes for this lab:
#
# 1. **A steady window.** Throughput and power are read over a window inside the run (seconds 15 to 45 of a 45-second
#    run for the sweep; the lengths are set where `DURATION` and `WIN` are defined), not over the whole run. Throughput comes from the **server's own counters**
#    (`vllm:prompt_tokens_total`, `vllm:generation_tokens_total`, `vllm:request_success_total`) read four times a second
#    (every 0.25 s) at both ends of the window; power is the mean of the meter's readings inside the same window. Energy is mean
#    power × window length.
# 2. **No drain.** At the end of a run the requests still in flight are cancelled, the notebook waits until the
#    server is idle again, and the next run starts. Above the ceiling this measures what the server *completes*
#    per second, which is the capacity, without waiting minutes for the queue to empty.
# 3. **Shapes.** The number of prompt and output tokens per request is a parameter, so the same code can measure
#    a prefill-heavy request and a decode-heavy one.

# %%
WARMUP_S = 5.0
# Run lengths and steady windows (seconds from the start of a run). A first full run of this notebook with 30-second runs and a
# window from second 10 showed that near and above the knee the batch is still filling in that window (the server counts tokens of
# requests that have not finished), so the sweep runs 45 s with the window from second 15, the closed loops 40 s from second 15,
# and the saturated shapes 70 s from second 30.
if QUICK:
    DURATION, WIN, LOW_DURATION, LOW_WIN, CLOSED_DURATION, CLOSED_WIN, SHAPE_DURATION, SHAPE_WIN = 14.0, (4.0, 14.0), 14.0, (4.0, 14.0), 14.0, (4.0, 14.0), 20.0, (8.0, 20.0)
else:
    DURATION, WIN, LOW_DURATION, LOW_WIN, CLOSED_DURATION, CLOSED_WIN, SHAPE_DURATION, SHAPE_WIN = 45.0, (15.0, 45.0), 60.0, (15.0, 60.0), 40.0, (15.0, 40.0), 70.0, (30.0, 70.0)
LONG_IDS = None
if HAVE_VLLM:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    LONG_IDS = tok("The library opens at nine and closes at five. Bread is baked in the village every morning. " * 900).input_ids


def make_prompt(i, n):
    """n token ids, different for every i (two ids that depend on i, then a window of a long text): no shared prefix."""
    lead = [1000 + (i * 7919) % 100000, 1000 + (i * 104729) % 100000]
    off = (i * 211 + 13) % (len(LONG_IDS) - n)
    return lead + LONG_IDS[off: off + n - 2]


def run_async(coro):
    with concurrent.futures.ThreadPoolExecutor(1) as ex:
        return ex.submit(asyncio.run, coro).result()


def parse_metrics(text):
    out = {}
    for line in text.splitlines():
        if line.startswith("#") or "_bucket" in line:
            continue
        m = re.match(r"(vllm:[a-zA-Z0-9_:]+)(?:\{[^}]*\})?\s+(\S+)$", line)
        if m:
            try:
                out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(2))
            except ValueError:
                pass
    return out


def metric(m, *names):
    for n in names:
        if n in m:
            return m[n]
    return float("nan")


async def stream_request(client, prompt, n_out, t_sched, t0_run):
    body = {"model": SERVED, "prompt": prompt, "max_tokens": n_out, "temperature": 0, "ignore_eos": True, "stream": True}
    t_send, stamps, status, err = time.perf_counter(), [], None, ""
    try:
        async with client.stream("POST", f"{BASE}/v1/completions", json=body) as r:
            status = r.status_code
            if status != 200:
                err = (await r.aread()).decode(errors="replace")[:300]
            else:
                async for line in r.aiter_lines():
                    if line.startswith("data:") and "[DONE]" not in line:
                        stamps.append(time.perf_counter())
    except asyncio.CancelledError:
        raise
    except Exception as e:
        err = repr(e)[:200]
    res = {"status": status, "error": err, "chunks": len(stamps), "sched_s": t_sched - t0_run, "send_lag_ms": (t_send - t_sched) * 1e3}
    if stamps:
        res.update(ttft_ms=(stamps[0] - t_sched) * 1e3, itl=[(b - a) * 1e3 for a, b in zip(stamps, stamps[1:])])
    return res


async def poller(stop, store, every=0.25):
    async with httpx.AsyncClient(timeout=5.0, limits=httpx.Limits(max_connections=None)) as c:
        while not stop.is_set():
            t = time.perf_counter()
            try:
                m = parse_metrics((await c.get(f"{BASE}/metrics")).text)
                store.append({"ts": time.time(), "running": metric(m, "vllm:num_requests_running"), "waiting": metric(m, "vllm:num_requests_waiting"),
                              "kv": metric(m, "vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"),
                              "prompt": metric(m, "vllm:prompt_tokens_total"), "gen": metric(m, "vllm:generation_tokens_total"),
                              "done": metric(m, "vllm:request_success_total")})
            except Exception:
                pass
            await asyncio.sleep(max(0.0, every - (time.perf_counter() - t)))


async def load_run(mode, load, duration, n_in, n_out, seed=0):
    """mode 'open': Poisson arrivals at `load` requests/s. mode 'closed': `load` users, each sending the next request when the last ends.
    At `duration` seconds everything still in flight is cancelled (no drain)."""
    rng = random.Random(seed)
    arrivals = []
    if mode == "open":
        t = 0.0
        while True:
            t += rng.expovariate(load)
            if t >= duration:
                break
            arrivals.append(t)
        prompts = [make_prompt(seed * 1_000_003 + i, n_in) for i in range(len(arrivals))]
    counter = iter(range(10**9))
    store, stop, tasks, results = [], asyncio.Event(), [], []
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    async with httpx.AsyncClient(timeout=None, limits=limits) as client:
        t0, t0_wall = time.perf_counter(), time.time()
        pol = asyncio.create_task(poller(stop, store))
        if mode == "open":
            for i, a in enumerate(arrivals):
                await asyncio.sleep(max(0.0, t0 + a - time.perf_counter()))
                tasks.append(asyncio.create_task(stream_request(client, prompts[i], n_out, t0 + a, t0)))
            await asyncio.sleep(max(0.0, t0 + duration - time.perf_counter()))
        else:
            async def user():
                out = []
                while time.perf_counter() < t0 + duration:
                    prompt = make_prompt(seed * 1_000_003 + next(counter), n_in)
                    out.append(await stream_request(client, prompt, n_out, time.perf_counter(), t0))
                return out
            tasks = [asyncio.create_task(user()) for _ in range(int(load))]
            await asyncio.sleep(max(0.0, t0 + duration - time.perf_counter()))
        done = [t for t in tasks if t.done() and not t.cancelled()]
        pending = [t for t in tasks if not t.done()]
        for p in pending:
            p.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        for d in done:
            r = d.result()
            results += r if isinstance(r, list) else [r]
        stop.set()
        await pol
    return {"mode": mode, "load": load, "n_in": n_in, "n_out": n_out, "t0_wall": t0_wall, "results": results, "cancelled": len(pending), "store": store}


async def wait_idle(timeout=120.0):
    t = time.time()
    async with httpx.AsyncClient(timeout=5.0) as c:
        while time.time() - t < timeout:
            m = parse_metrics((await c.get(f"{BASE}/metrics")).text)
            if metric(m, "vllm:num_requests_running") == 0 and metric(m, "vllm:num_requests_waiting") == 0:
                return time.time() - t
            await asyncio.sleep(0.5)
    return float("nan")


def nearest(store, t):
    return min(store, key=lambda s: abs(s["ts"] - t))


def measure(run, label, win):
    """Throughput (server counters) and power over the steady window [win] of one run, plus client-side latency.
    running_max, waiting_max and kv_usage_max are the maxima over the whole run, not over the window."""
    store = run["store"]
    a, b = nearest(store, run["t0_wall"] + win[0]), nearest(store, run["t0_wall"] + win[1])
    dt = b["ts"] - a["ts"]
    p = meter.window(a["ts"], b["ts"])
    ps = power_stats(p)
    PHASES.append((label, a["ts"], b["ts"]))
    d_prompt, d_gen, d_done = b["prompt"] - a["prompt"], b["gen"] - a["gen"], b["done"] - a["done"]
    energy_j = ps["power_w_mean"] * dt
    meas = [r for r in run["results"] if r["status"] == 200 and r["chunks"] > 0 and WARMUP_S <= r["sched_s"] < win[1] - 5.0]
    late = [r for r in run["results"] if WARMUP_S <= r["sched_s"] < win[1] - 5.0 and not (r["status"] == 200 and r["chunks"] > 0)]
    # `late` holds only requests that ended without a first token (an error). Requests still in flight when the run ended were cancelled in
    # load_run and are not in run["results"], so they are in neither list: above the ceiling the p95 below leaves out the slowest requests.
    ttft = [r["ttft_ms"] for r in meas] + [(win[1] - r["sched_s"]) * 1e3 for r in late]
    itl = [g for r in meas for g in r["itl"]]
    row = {"label": label, "mode": run["mode"], "load": run["load"], "n_in": run["n_in"], "n_out": run["n_out"], "window_s": round(dt, 2),
           "requests_per_s": round(d_done / dt, 2), "requests_per_s_from_out_tokens": round(d_gen / run["n_out"] / dt, 2),
           "requests_per_s_from_in_tokens": round(d_prompt / run["n_in"] / dt, 2), "prompt_tokens_per_s": round(d_prompt / dt, 1), "output_tokens_per_s": round(d_gen / dt, 1),
           "power_w_mean": ps["power_w_mean"], "power_w_max": ps["power_w_max"], "gpu_util_pct_mean": ps["gpu_util_pct_mean"],
           "sm_clock_mhz_mean": ps["sm_clock_mhz_mean"], "temp_c_mean": ps["temp_c_mean"], "energy_j_window": round(energy_j, 1),
           "j_per_request": round(energy_j / d_done, 2) if d_done else "",
           "j_per_output_token": round(energy_j / d_gen, 4) if d_gen else "",
           "j_per_token_in_and_out": round(energy_j / (d_gen + d_prompt), 4) if d_gen + d_prompt else "",
           "kwh_per_million_output_tokens": round(energy_j / d_gen * 1e6 / 3.6e6, 4) if d_gen else "",
           "running_max": max(s["running"] for s in store), "waiting_max": max(s["waiting"] for s in store), "kv_usage_max": round(max(s["kv"] for s in store), 3),
           "requests_measured": len(meas), "no_first_token": len(late),
           "ttft_ms_p50": round(pct(ttft, .5), 1) if ttft else "", "ttft_ms_p95": round(pct(ttft, .95), 1) if ttft else "",
           "ttft_ms_p99": round(pct(ttft, .99), 1) if ttft else "", "itl_ms_p50": round(pct(itl, .5), 2) if itl else "",
           "cancelled_at_end": run["cancelled"]}
    return row


def show(r):
    f = lambda x, w, d=1: f"{x:{w}.{d}f}" if isinstance(x, (int, float)) else f"{str(x):>{w}}"
    print(f"{str(r['label']):>22} {f(r['requests_per_s'], 6, 2)} req/s {f(r['prompt_tokens_per_s'], 8, 0)} in/s {f(r['output_tokens_per_s'], 7, 0)} out/s  "
          f"{f(r['power_w_mean'], 6)} W  util {f(r['gpu_util_pct_mean'], 5, 0)}%  J/out-tok {f(r['j_per_output_token'], 7, 4)}  "
          f"TTFT p50/p95 {f(r['ttft_ms_p50'], 7)}/{f(r['ttft_ms_p95'], 7)} ms  run {r['running_max']:.0f} wait {r['waiting_max']:.0f}")


def one(mode, load, n_in, n_out, label, seed, duration, win):
    run = run_async(load_run(mode, load, duration, n_in, n_out, seed=seed))
    row = measure(run, label, win=win)
    run_async(wait_idle())
    time.sleep(3)
    return row

# %% [markdown]
# ### 4a · Idle with the server up, and the warm-up
#
# The server holds the model's weights and its KV cache in the card's memory even when no request is in flight.
# That is the card's **idle floor** for a service: you pay for it every hour whether or not anybody asks.

# %%
if srv:
    print("warm-up: 6 s at 4 requests/s (discarded)")
    run_async(load_run("open", 4, 6.0, 128, 128, seed=99))
    run_async(wait_idle())
    for k, (lo, hi) in enumerate([(0, IDLE_S), (IDLE_S, 2 * IDLE_S)]):
        ta = time.time()
        time.sleep(hi - lo)
        tb = time.time()
        PHASES.append((f"idle-server-up-{k + 1}", ta, tb))
        idle_rows.append({"phase": f"server up, no request, {lo:.0f} to {hi:.0f} s after the last one", "window_s": hi - lo, **power_stats(meter.window(ta, tb))})
    for r in idle_rows:
        print(f"  {r['phase']:55s} {r['power_w_mean']:6.1f} W (min {r['power_w_min']}, max {r['power_w_max']})  util {r['gpu_util_pct_mean']} %  "
              f"SM {r['sm_clock_mhz_mean']} MHz  mem used {r['mem_used_mib']:.0f} MiB  pstates {r['pstates']}")
    save_csv("idle-power.csv", idle_rows)
    IDLE_W = idle_rows[2]["power_w_mean"]  # the card at rest with the model loaded, after it has left its busy state
    mt = parse_metrics(httpx.get(f"{BASE}/metrics", timeout=5).text)
    print("counters read from /metrics:", [k for k in mt if k.endswith("_total") and ("token" in k or "success" in k)])

# %% [markdown]
# ### 4b · The open-loop sweep with power
#
# The Lab 7.1 workload (128 tokens in, 128 out) at a ladder of request rates. Compare the throughput and the TTFT
# columns with Lab 7.1's table: this is a second run of the same experiment, with the power meter added.

# %%
POWER_RATES = [1, 2, 8, 16] if QUICK else [0.1, 0.3, 1, 2, 4, 8, 12, 16, 18, 20, 22, 24, 32]
sweep_rows = []
if srv:
    for rate in POWER_RATES:
        # below 1 request/s a window holds only a handful of requests, so those runs last longer
        dur, win = (LOW_DURATION, LOW_WIN) if rate < 1 else (DURATION, WIN)
        row = one("open", rate, 128, 128, f"open {rate}/s", seed=int(rate * 10) + 7200, duration=dur, win=win)
        sweep_rows.append(row)
        show(row)
    save_csv("power-sweep.csv", sweep_rows)

# %% [markdown]
# ### 4c · Concurrency: what batching does to the energy bill
#
# A closed loop of `C` users (each waits for its answer before sending the next request) never overloads a server,
# so it is the right tool for one question: how much does the server produce, and how much does it draw, when
# exactly `C` requests are in flight? (Lab 7.1's rule about closed loops is about *latency at a rate*; here we
# fix the concurrency on purpose and call the result what it is.)

# %%
CONCURRENCY = [1, 16, 256] if QUICK else [1, 2, 4, 8, 16, 32, 64, 128, 256]
conc_rows = []
if srv:
    for c in CONCURRENCY:
        row = one("closed", c, 128, 128, f"{c} users", seed=7300 + c, duration=CLOSED_DURATION, win=CLOSED_WIN)
        conc_rows.append(row)
        show(row)
    save_csv("concurrency-power.csv", conc_rows)

# %% [markdown]
# ### 4d · Request shapes at saturation
#
# Now the same server with requests of other shapes, offered far above what it can do (so it is saturated and what
# completes per second is its capacity for that shape). A prompt of 1,024 tokens and a single output token is
# almost pure **prefill**; 16 tokens in and 512 out is almost pure **decode**; the rest are mixtures. These runs last
# 70 seconds with the window from second 30 (170 seconds for the longest answers), because a server fed long prompts or long answers needs a while to fill its batch. The
# requests per second are counted three ways (requests finished, output tokens ÷ `n_out`, prompt tokens ÷ `n_in`); in a
# steady state the three agree, and the notebook prints them so you can see whether the window was steady.

# %%
# (prompt tokens, output tokens, offered requests/s, run seconds, window): a request of 512 output tokens lasts about a minute on a
# saturated server, so that shape runs 170 s with the window from second 100.
SHAPES = [(1024, 1, 14, SHAPE_DURATION, SHAPE_WIN), (2048, 1, 8, SHAPE_DURATION, SHAPE_WIN), (128, 128, 40, SHAPE_DURATION, SHAPE_WIN),
          (16, 128, 50, SHAPE_DURATION, SHAPE_WIN), (16, 512, 10, 170.0, (100.0, 170.0)), (1024, 128, 12, SHAPE_DURATION, SHAPE_WIN),
          (512, 256, 10, SHAPE_DURATION, SHAPE_WIN)]
if QUICK:
    SHAPES = SHAPES[:3] + SHAPES[4:5]
    SHAPES[-1] = (16, 512, 10, 30.0, (15.0, 30.0))
shape_rows = []
if srv:
    for n_in, n_out, rate, dur, win in SHAPES:
        row = one("open", rate, n_in, n_out, f"{n_in} in / {n_out} out", seed=7400 + n_in + n_out, duration=dur, win=win)
        shape_rows.append(row)
        show(row)
        print(f"{'':>22} requests/s three ways: completions {row['requests_per_s']}, output tokens / n_out {row['requests_per_s_from_out_tokens']}, "
              f"prompt tokens / n_in {row['requests_per_s_from_in_tokens']}")
    save_csv("shapes.csv", shape_rows)

# %% [markdown]
# ### 4e · Stop the server, keep the power trace
#
# The meter ran from before the server started. The trace keeps every reading, tagged with the window it belongs
# to (an empty tag means a gap between windows).

# %%
if srv:
    stop_server(srv)
    srv = None
    time.sleep(3)
    tail_start, tail_end = time.time() - 3.0, time.time()
    meter.stop()
    t_first = meter.samples[0][0]
    trace = []
    for s in meter.samples:
        label = next((p[0] for p in PHASES if p[1] <= s[0] <= p[2]), "")
        trace.append({"t_s": round(s[0] - t_first, 2), "power_w": s[1], "gpu_util_pct": s[2], "sm_clock_mhz": s[3], "mem_used_mib": s[5], "window": label})
    save_csv("power-trace.csv", trace)
    print(f"meter: {len(meter.samples)} readings over {meter.samples[-1][0] - t_first:.0f} s; highest reading {max(s[1] for s in meter.samples)} W")

# %% [markdown]
# *Optional, no GPU:* set the environment variable `LAB_REUSE_DIR` to a folder holding the CSV files of sections 4a to 4d
# (for example the book's `data/lab-7-2-cost/`) and the next cell loads them instead of measuring, so sections 5 to 9
# run on your laptop with your own prices.

# %%
REUSE_DIR = os.environ.get("LAB_REUSE_DIR")


def reuse(name):
    rows = list(csv.DictReader(open(pathlib.Path(REUSE_DIR) / name)))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
                if r[k] == int(r[k]) and k in ("n_in", "n_out", "load"):
                    r[k] = int(r[k])
            except ValueError:
                pass
    return rows


if REUSE_DIR and not sweep_rows:
    idle_rows, sweep_rows = reuse("idle-power.csv"), reuse("power-sweep.csv")
    conc_rows, shape_rows = reuse("concurrency-power.csv"), reuse("shapes.csv")
    IDLE_W = idle_rows[2]["power_w_mean"]
    print("loaded the measurements from", REUSE_DIR)

# %% [markdown]
# ## 5 · Input tokens against output tokens
#
# What does one input token cost the GPU, and one output token? We cannot time a single token, but a saturated server
# gives an equation. If the GPU is busy the whole window, then in every second it spends exactly one second, and it spends
# it on prompt tokens (`X` per second), output tokens (`Y` per second) and, for every output token, on reading the KV cache
# of the request it belongs to (a decode step reads the cache of every running request, Ch 6.1, so the longer the context,
# the more it reads). Write `Z` for the thousands of cached tokens read per second: each output token reads about
# `n_in + n_out/2` of them on average, so `Z = Y × (n_in + n_out/2) ÷ 1000`. Then:
#
# ```
# 1 second  =  a × X  +  b × Y  +  d × Z        (a, b in seconds per token; d in seconds per thousand cached tokens read)
# ```
#
# Each saturated run of 4d gives one such equation (`X` and `Y` are the server's own counters over the window), seven
# runs, three unknowns: a least-squares fit finds `a`, `b` and `d`. The same fit on the power draw (watts instead of one
# second) gives the energy of each kind of work. The model is a simplification, so the notebook prints, for every shape,
# how busy it says the GPU was; it should say 1.00.

# %%
fit_rows, FIT = [], None
if shape_rows and len(shape_rows) >= 4:
    XX = np.array([[r["prompt_tokens_per_s"], r["output_tokens_per_s"],
                    r["output_tokens_per_s"] * (r["n_in"] + r["n_out"] / 2) / 1000.0] for r in shape_rows])
    ones = np.ones(len(shape_rows))
    watts = np.array([r["power_w_mean"] for r in shape_rows])
    (a_s, b_s, d_s), *_ = np.linalg.lstsq(XX, ones, rcond=None)
    (a_j, b_j, d_j), *_ = np.linalg.lstsq(XX, watts, rcond=None)
    (a2_s, b2_s), *_ = np.linalg.lstsq(XX[:, :2], ones, rcond=None)  # the same without the cache-read term
    FIT = {"a_s": a_s, "b_s": b_s, "d_s": d_s, "a_j": a_j, "b_j": b_j, "d_j": d_j}
    print(f"GPU time: input token {a_s * 1e3:.4f} ms (= {1 / a_s:,.0f} input tokens/s) | output token {b_s * 1e3:.4f} ms | "
          f"reading the cache {d_s * 1e3:.4f} ms per thousand cached tokens")
    print(f"energy:   input token {a_j * 1e3:.2f} mJ | output token {b_j * 1e3:.2f} mJ | reading the cache {d_j * 1e3:.2f} mJ per thousand cached tokens")
    print(f"without the cache term the fit is a = {a2_s * 1e3:.4f} ms, b = {b2_s * 1e3:.4f} ms (output / input = {b2_s / a2_s:.1f})")
    print(f"\n{'shape':>20} {'X in/s':>8} {'Y out/s':>8} {'predicted busy':>15} {'(no cache term)':>16}")
    for r, xr in zip(shape_rows, XX):
        busy, busy2 = float(xr @ np.array([a_s, b_s, d_s])), float(xr[:2] @ np.array([a2_s, b2_s]))
        print(f"{r['label']:>20} {xr[0]:>8.0f} {xr[1]:>8.0f} {busy:>15.3f} {busy2:>16.3f}")
        fit_rows.append({"shape": r["label"], "n_in": r["n_in"], "n_out": r["n_out"], "prompt_tokens_per_s": xr[0], "output_tokens_per_s": xr[1],
                         "cached_thousands_read_per_s": round(xr[2], 2), "predicted_busy_fraction": round(busy, 3),
                         "predicted_busy_fraction_no_cache_term": round(busy2, 3), "measured_power_w": r["power_w_mean"],
                         "fit_power_w": round(float(xr @ np.array([a_j, b_j, d_j])), 1)})
    save_csv("token-cost-fit.csv", fit_rows)
    save_csv("token-cost-coefficients.csv",
             [{"fit": "gpu time", "unit": "ms", "a_input_token": round(a_s * 1e3, 5), "b_output_token": round(b_s * 1e3, 5), "d_per_thousand_cached_tokens_read": round(d_s * 1e3, 5)},
              {"fit": "energy", "unit": "mJ", "a_input_token": round(a_j * 1e3, 4), "b_output_token": round(b_j * 1e3, 4), "d_per_thousand_cached_tokens_read": round(d_j * 1e3, 4)},
              {"fit": "gpu time, no cache term", "unit": "ms", "a_input_token": round(a2_s * 1e3, 5), "b_output_token": round(b2_s * 1e3, 5), "d_per_thousand_cached_tokens_read": 0}])
    print("\ncost of one output token against one input token, at saturation, by the fit (context = tokens the output token reads):")
    for ctx in (192, 1088, 4000):
        print(f"  context {ctx:>5} tokens: output token {(b_s + d_s * ctx / 1000) * 1e3:.3f} ms = {(b_s + d_s * ctx / 1000) / a_s:.1f} x an input token")
    print("\nthe same two numbers at batch 1 (closed loop, 1 user), for contrast:")
    one_user = next((r for r in conc_rows if r["load"] == 1), None)
    if one_user:
        print(f"  1 user: {one_user['output_tokens_per_s']} output tokens/s -> {1e3 / one_user['output_tokens_per_s']:.2f} ms per output token, "
              f"{one_user['j_per_output_token']} J per output token; at 256 users: "
              f"{conc_rows[-1]['output_tokens_per_s']} tokens/s -> {1e3 / conc_rows[-1]['output_tokens_per_s']:.2f} ms, {conc_rows[-1]['j_per_output_token']} J")
    pf = next((r for r in shape_rows if r["n_in"] == 1024 and r["n_out"] == 1), None)
    if pf:
        print(f"  an input token needs no such help: 1,024 in / 1 out saturates at {pf['prompt_tokens_per_s']} prompt tokens/s = {1e3 / pf['prompt_tokens_per_s']:.3f} ms each, "
              f"{pf['power_w_mean'] / pf['prompt_tokens_per_s'] * 1e3:.1f} mJ each (Ch 6.1's hand loop alone: 6,965 tokens/s at 1,024)")

# %% [markdown]
# ## 6 · The cost calculator
#
# Three hourly prices, each stated, none a measurement of anyone's real bill:
#
# - **owned card:** `CARD_USD ÷ (CARD_YEARS × 8,760)` plus electricity at the *measured* power for that load (the
#   power at a given token rate is interpolated from the open-loop sweep of 4b, with the idle reading at zero),
# - **cloud, Secure Cloud and Community Cloud:** the quoted RTX 3090 price. It is **not this card**: a 3090 is
#   a bigger Ampere GPU whose speed this lab did not measure, so dividing its price by the 3060's tokens per second
#   says what the 3060's *speed* would cost at that price, not what a 3090 would cost. The price is a stand-in for
#   "an hourly price" so you can see the formula work. Replace it with the hourly price of your own machine.
#
# The table gives the cost per million output tokens at several utilisations of the *capacity at your p95 target*.

# %%
P_TARGET_MS = 200  # the p95 TTFT target used for the capacity below (change it)
power_curve = []   # (output tokens/s, watts) from the sweep of 4b, with the idle reading at zero
if sweep_rows:
    power_curve = [(0.0, IDLE_W)] + sorted((r["output_tokens_per_s"], r["power_w_mean"]) for r in sweep_rows)


def watts_at(tok_s):
    xs, ys = zip(*power_curve)
    return float(np.interp(tok_s, xs, ys))


cap = capacity(SWEEP_71, P_TARGET_MS)
cap_tok_s = cap[2] if cap else CEILING_TOK_S
calc_rows = []
print(f"capacity at p95 TTFT <= {P_TARGET_MS} ms (Lab 7.1 sweep): {cap[0] if cap else None} requests/s = {cap_tok_s} output tokens/s")
if power_curve:
    hdr = f"{'utilisation':>12} {'tokens/s':>9} {'watts':>7} {'owned $/h':>10} {'owned $/M':>10} {'energy only $/M':>16} {'cloud sec. $/M':>15} {'cloud comm. $/M':>16}"
    print(hdr)
    for u in (1.0, 0.75, 0.5, 0.25, 0.10, 0.05, 0.01):
        t = u * cap_tok_s
        w = watts_at(t)
        h_own = hourly_owned(w)
        row = {"utilisation_of_capacity": u, "output_tokens_per_s": round(t, 1), "watts_interpolated": round(w, 1), "owned_usd_per_hour": round(h_own, 4),
               "owned_usd_per_million": round(cost_per_mtok(h_own, t), 4), "energy_only_usd_per_million": round(KWH_USD * (w + HOST_WATTS) / 1000 / (3600 * t) * 1e6, 4),
               "cloud_secure_usd_per_million": round(cost_per_mtok(CLOUD_PRICES[0][1], t), 4),
               "cloud_community_usd_per_million": round(cost_per_mtok(CLOUD_PRICES[1][1], t), 4)}
        calc_rows.append(row)
        print(f"{u:>12.0%} {t:>9.1f} {w:>7.1f} {h_own:>10.4f} {row['owned_usd_per_million']:>10.4f} {row['energy_only_usd_per_million']:>16.4f} "
              f"{row['cloud_secure_usd_per_million']:>15.4f} {row['cloud_community_usd_per_million']:>16.4f}")
    save_csv("cost-per-mtok.csv", calc_rows)
    print(f"\nowned card: {CARD_USD / (CARD_YEARS * 8760):.4f} $/h for the card + {KWH_USD} $/kWh; hourly cost at idle {hourly_owned(IDLE_W):.4f} $/h, "
          f"idle electricity alone {KWH_USD * IDLE_W / 1000 * 24 * 30:.2f} $ per 30 days")
    if FIT:
        h_sat = hourly_owned(max(r["power_w_mean"] for r in shape_rows))
        print(f"\ninput and output tokens at saturation, owned card at {h_sat:.4f} $/h (GPU time from the fit of section 5):")
        print(f"  one million input tokens {h_sat / 3600 * FIT['a_s'] * 1e6:8.4f} $ | one million output tokens at context 192: "
              f"{h_sat / 3600 * (FIT['b_s'] + FIT['d_s'] * 0.192) * 1e6:8.4f} $, at context 1,088: {h_sat / 3600 * (FIT['b_s'] + FIT['d_s'] * 1.088) * 1e6:8.4f} $")
    save_csv("assumptions-and-prices.csv",
             [{"kind": "assumption", "name": "THINK_S", "value": THINK_S, "unit": "s", "source": "assumed", "date": ""},
              {"kind": "assumption", "name": "CARD_USD", "value": CARD_USD, "unit": "USD", "source": "assumed", "date": ""},
              {"kind": "assumption", "name": "CARD_YEARS", "value": CARD_YEARS, "unit": "years", "source": "assumed", "date": ""},
              {"kind": "assumption", "name": "KWH_USD", "value": KWH_USD, "unit": "USD/kWh", "source": "assumed", "date": ""},
              {"kind": "assumption", "name": "HOST_WATTS", "value": HOST_WATTS, "unit": "W", "source": "assumed", "date": ""}]
             + [{"kind": "quoted price", "name": n, "value": p, "unit": "USD/hour", "source": u, "date": d} for n, p, u, d in CLOUD_PRICES]
             + [{"kind": "quoted price", "name": n + " input", "value": i, "unit": "USD per million tokens", "source": "https://platform.claude.com/docs/en/about-claude/pricing", "date": "2026-11-30"}
                for n, i, o in API_PRICES]
             + [{"kind": "quoted price", "name": n + " output", "value": o, "unit": "USD per million tokens", "source": "https://platform.claude.com/docs/en/about-claude/pricing", "date": "2026-11-30"}
                for n, i, o in API_PRICES])
for n, i, o in API_PRICES:
    print(f"price list: {n}: input {i} / output {o} USD per million tokens, output = {o / i:.1f} x input")

# %% [markdown]
# ## 7 · Checkpoint
#
# Compare with your run. The watts and the tokens per second depend on your card; the shapes must match: an idle
# floor well above zero, power that rises less than throughput does, energy per token that falls as concurrency
# rises, a capacity that drops sharply when the prompt grows, and an output token that costs much more GPU time than an
# input token.

# %%
if sweep_rows:
    lo, hi = sweep_rows[0], sweep_rows[-1]
    print(f"idle with the server up: {IDLE_W} W")
    print(f"open loop {lo['load']}/s: {lo['output_tokens_per_s']} tok/s at {lo['power_w_mean']} W = {lo['j_per_output_token']} J per output token")
    print(f"open loop {hi['load']}/s: {hi['output_tokens_per_s']} tok/s at {hi['power_w_mean']} W = {hi['j_per_output_token']} J per output token "
          f"= {hi['kwh_per_million_output_tokens']} kWh per million output tokens")
    for r in sweep_rows:
        print(f"  {r['load']:>3}/s  TTFT p95 {r['ttft_ms_p95']} ms   (Lab 7.1 at the same rate: {next((x[3] for x in SWEEP_71 if x[0] == r['load']), '-')} ms)")
if conc_rows:
    print(f"closed loop: {conc_rows[0]['load']} user {conc_rows[0]['j_per_output_token']} J/token -> {conc_rows[-1]['load']} users {conc_rows[-1]['j_per_output_token']} J/token")
if FIT:
    print(f"output token / input token at context 192: {(FIT['b_s'] + FIT['d_s'] * 0.192) / FIT['a_s']:.1f} x GPU time")
print("your predictions:", PREDICT)

# %% [markdown]
# ## 8 · Explore
#
# | Knob | Try | Question |
# | --- | --- | --- |
# | `THINK_S` | 10, 60, 600 | How many users does the same capacity carry? Which kind of product has which think time? |
# | `P_TARGET_MS` | 100, 500, 5000 | Which targets give the same capacity, and why does that happen at the knee? |
# | `CARD_USD`, `CARD_YEARS` | 150 and 600 dollars; 1 and 5 years | Which part of the hourly cost dominates, the card or the electricity? At what price of electricity do they cross? |
# | `KWH_USD`, `HOST_WATTS` | 0.30 dollars per kWh; 60 W for the host | How much of the cost per million tokens is energy? What did leaving the host out do? |
# | `CLOUD_PRICES` | the community price; a price from a page you fetch yourself | At which hourly price does the cloud beat the owned card for this card's speed? For what utilisation? |
# | `SHAPES` | 4,096 in and 1 out; 64 in and 1,024 out | Does the linear model of section 5 still predict the capacity? Where does it fail? |
# | `CONCURRENCY` | add 3, 6, 12 | Where does the energy per token stop falling? |
# | `DURATION`, `WIN` | 60 s and (20, 60) | Do the numbers move? Which ones, and by how much? |

# %% [markdown]
# ## 9 · Failure playground
#
# Three ways to get a wrong cost from right numbers. Each cell prints a report a colleague might write. For each:
# what is the symptom, what is wrong with the calculation (not with the measurements), what evidence convinces you,
# and what do you change?

# %% [markdown]
# ### 9a · "A million tokens costs X, so the bill will be X per million"
#
# The report divides the hourly price by the server's **peak** throughput. The service then runs for a day with the
# traffic below: an invented, plausible office-hours profile (requests per second, each hour; all of it below the
# capacity, so every request is served). Before you run it: will the invoice divided by the tokens actually served
# be near the report's number?

# %%
DAY_RATES = [0.5] * 7 + [2, 6, 12, 16, 16, 10, 14, 16, 14, 12, 8, 6, 4, 3, 2, 1, 0.5]  # assumed profile, 24 hours
assert len(DAY_RATES) == 24
day_rows = []
if power_curve:
    hours_cost, tokens_total = 0.0, 0.0
    for h, rate in enumerate(DAY_RATES):
        t = rate * 128.0  # every request produces 128 output tokens and all are served
        hours_cost += hourly_owned(watts_at(t))
        tokens_total += t * 3600
        day_rows.append({"hour": h, "requests_per_s": rate, "output_tokens_per_s": t, "watts_interpolated": round(watts_at(t), 1)})
    peak_report = cost_per_mtok(hourly_owned(watts_at(CEILING_TOK_S)), CEILING_TOK_S)
    actual = hours_cost / tokens_total * 1e6
    print(f"  report: 'at the ceiling of {CEILING_TOK_S} tokens/s a million tokens cost ${peak_report:.4f}'")
    print(f"  the day: ${hours_cost:.3f} for {tokens_total / 1e6:.1f} M output tokens -> ${actual:.4f} per million tokens "
          f"| mean utilisation of the ceiling {tokens_total / 86400 / CEILING_TOK_S:.1%}")
    save_csv("day-profile.csv", day_rows)
    save_csv("day-summary.csv", [{"day_cost_usd": round(hours_cost, 4), "million_output_tokens_served": round(tokens_total / 1e6, 2),
                                  "mean_output_tokens_per_s": round(tokens_total / 86400, 1), "usd_per_million_actual": round(actual, 4),
                                  "usd_per_million_reported_at_ceiling": round(peak_report, 4)}])
# Questions: which of the three inputs of the formula did the report get wrong? How would you get the honest number
# for a service whose traffic you do not know yet (hint: which two numbers do you need)? What does it do to the
# result if the card is shared with something else for most of the day? Which line of the table of section 6 is
# closest to this day?

# %% [markdown]
# ### 9b · "Our price is per output token, so a long prompt is free"
#
# A colleague measures the 128-in / 128-out workload, concludes the server does about as many requests per second
# as Lab 7.1's ceiling, and plans for a customer whose requests have 1,024 tokens in and 128 out ("same answers,
# just a longer question"). Compare the plan with the measurement of 4d.

# %%
pref_rows = []
if shape_rows:
    base = next(r for r in shape_rows if r["n_in"] == 128 and r["n_out"] == 128)
    long = next((r for r in shape_rows if r["n_in"] == 1024 and r["n_out"] == 128), None)
    if long:
        plan = base["requests_per_s"]
        print(f"  plan: output tokens are what is priced and produced, 128 per request, so {plan} requests/s, {base['output_tokens_per_s']} output tokens/s")
        print(f"  measured at 1,024 in / 128 out: {long['requests_per_s']} requests/s, {long['output_tokens_per_s']} output tokens/s, "
              f"{long['prompt_tokens_per_s']} prompt tokens/s, {long['power_w_mean']} W")
        print(f"  the plan is {plan / long['requests_per_s']:.2f} times too optimistic; cost per request is {plan / long['requests_per_s']:.2f} times the plan")
        pref_rows.append({"quantity": "requests per second at saturation", "plan_from_128_128": plan, "measured_1024_128": long["requests_per_s"]})
        pref_rows.append({"quantity": "output tokens per second", "plan_from_128_128": base["output_tokens_per_s"], "measured_1024_128": long["output_tokens_per_s"]})
        pref_rows.append({"quantity": "joules per request", "plan_from_128_128": base["j_per_request"], "measured_1024_128": long["j_per_request"]})
        if FIT:
            def gpu_s(n_in, n_out):
                return FIT["a_s"] * n_in + FIT["b_s"] * n_out + FIT["d_s"] * n_out * (n_in + n_out / 2) / 1000
            pref_rows.append({"quantity": "GPU milliseconds per request, from the fit of section 5", "plan_from_128_128": round(gpu_s(128, 128) * 1e3, 2),
                              "measured_1024_128": round(gpu_s(1024, 128) * 1e3, 2)})
            pref_rows.append({"quantity": "share of that time spent on the prompt (fit)", "plan_from_128_128": round(FIT["a_s"] * 128 / gpu_s(128, 128), 3),
                              "measured_1024_128": round(FIT["a_s"] * 1024 / gpu_s(1024, 128), 3)})
            print(f"  the fit of section 5 puts a request of 1,024/128 at {gpu_s(1024, 128) * 1e3:.1f} ms of GPU time against {gpu_s(128, 128) * 1e3:.1f} ms for 128/128 "
                  f"({gpu_s(1024, 128) / gpu_s(128, 128):.2f} x); the prompt is {FIT['a_s'] * 1024 / gpu_s(1024, 128):.0%} of it")
        save_csv("prefill-ignored.csv", pref_rows)
# Questions: where did the extra GPU time go (use prompt tokens per second and Ch 6.1's prefill speed)? Does the
# server still report 128 output tokens per request? Which of the two kinds of token would a price list have to
# charge to cover this customer, and by how much more than the 128/128 customer?

# %% [markdown]
# ### 9c · "Cost per request" and "cost per token", mixed
#
# A price list says: *one request costs the cost of the 128-in / 128-out request, plus a margin of 20 %*. Customers
# send other shapes. Below, the owned card's cost of one request of each measured shape at saturation, the flat
# price, and the cost per million output tokens of each shape.

# %%
mix_rows = []
if shape_rows:
    H_SAT = hourly_owned(max(r["power_w_mean"] for r in shape_rows))
    base = next(r for r in shape_rows if r["n_in"] == 128 and r["n_out"] == 128)
    flat = H_SAT / 3600 / base["requests_per_s"] * 1.20
    print(f"  flat price per request: ${flat * 1e3:.4f} per thousand requests (cost of a 128/128 request x 1.2)")
    print(f"{'shape':>20} {'cost/request':>13} {'$/M output tok':>15} {'flat price covers cost?':>25} {'margin':>8}  steady?")
    for r in shape_rows:
        cost_req = H_SAT / 3600 / r["requests_per_s"]
        per_m_out = cost_req / r["n_out"] * 1e6
        margin = flat / cost_req - 1
        est = [r["requests_per_s"], r["requests_per_s_from_out_tokens"], r["requests_per_s_from_in_tokens"]]
        steady = (max(est) - min(est)) / max(est) <= 0.10  # the three ways of counting requests agree within 10 %
        print(f"{r['label']:>20} {cost_req * 1e3:>10.4f} /k {per_m_out:>15.3f} {'yes' if flat >= cost_req else 'NO':>25} {margin:>+8.0%}  {'yes' if steady else 'NO: the window was not steady'}")
        mix_rows.append({"shape": r["label"], "n_in": r["n_in"], "n_out": r["n_out"], "usd_per_thousand_requests": round(cost_req * 1e3, 5),
                         "usd_per_million_output_tokens": round(per_m_out, 4), "flat_price_usd_per_thousand_requests": round(flat * 1e3, 5),
                         "margin_pct": round(100 * margin, 1), "request_counts_agree_within_10pct": steady})
    by_req = [m["shape"] for m in sorted(mix_rows, key=lambda m: m["usd_per_thousand_requests"])]
    by_tok = [m["shape"] for m in sorted(mix_rows, key=lambda m: m["usd_per_million_output_tokens"])]
    print("  cheapest to dearest per request:     ", by_req)
    print("  cheapest to dearest per output token:", by_tok)
    save_csv("per-request-vs-per-token.csv", mix_rows)
# Questions: which customers lose money at the flat price and which pay too much? Why do the two rankings
# disagree? What would a price in two parts (input tokens, output tokens) have to look like for every shape of the
# table to be covered, and which numbers of section 5 would you set it from?

# %% [markdown]
# ## 10 · Versions tested

# %%
print("Python", platform.python_version(), "|", platform.platform())
print("vLLM", VLLM_VERSION, "| httpx", importlib.metadata.version("httpx") if HAVE_VLLM else None, "| numpy", np.__version__)
for pkg in ("torch", "transformers"):
    try:
        print(pkg, importlib.metadata.version(pkg))
    except importlib.metadata.PackageNotFoundError:
        pass
print("model", MODEL_ID, "revision", REVISION, "| dtype float16 | --max-model-len 4096 --gpu-memory-utilization 0.80")
print("GPU:", MACHINE)
if ON_GPU:
    try:
        print("NVIDIA driver / power limit:", subprocess.run(["nvidia-smi", "--query-gpu=driver_version,power.limit", "--format=csv,noheader"],
                                                              capture_output=True, text=True).stdout.strip())
    except Exception:
        pass
print("power meter: nvidia-smi --query-gpu=power.draw, every 200 ms (board power, one-second average on Ampere)")
print("vLLM servers still running from this notebook:", [s.name for s in RUNNING])
