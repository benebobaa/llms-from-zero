# %% [markdown]
# # Lab 7.1 · Serving a Real Model
#
# **Goal:** run an open model behind an OpenAI-compatible HTTP API, read the raw bytes of a streamed
# answer, write a load generator whose arrivals do not wait for the server (an *open loop*), and use
# it to measure time to first token (TTFT) and inter-token latency (ITL) as percentiles at several
# request rates, until you find the *knee* where latency explodes. Read the server's own Prometheus
# `/metrics` (queue length, KV cache usage) while it is under load, check what `/health` says when the
# server is drowning, and see what a SIGTERM does to streams in flight. Then break your own measurement
# three ways: a closed loop sold as a rate, an average that hides the tail, and a percentile taken past
# the knee.
#
# **Runs on:** an NVIDIA GPU with at least 12 GB for the numbers in the book (an RTX 3060 12 GB). A free
# 16 GB Kaggle or Colab T4 should also run it (every memory setting is a fraction of the card, and the
# request rates are found by the notebook's own measurements) but this book did not run a T4. Section 2
# (a queue by hand) needs only Python and runs anywhere. The server is started by the notebook as a
# child process bound to `127.0.0.1` and stopped again; it is never reachable from another machine.
# Install: `uv venv && uv pip install vllm nbconvert ipykernel` (about 3 GB of weights are downloaded
# on the first run, no login needed).
#
# **Versions tested:** printed by the last cell.

# %%
import asyncio
import atexit
import collections
import concurrent.futures
import csv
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
import time
import warnings

warnings.filterwarnings("ignore")

try:
    VLLM_VERSION = importlib.metadata.version("vllm")
except importlib.metadata.PackageNotFoundError:
    VLLM_VERSION = None
ON_GPU = shutil.which("nvidia-smi") is not None
HAVE_VLLM = ON_GPU and VLLM_VERSION is not None
print("vLLM:", VLLM_VERSION, "| NVIDIA GPU found:", ON_GPU)

# The serving model of Vols 6-7 (data/models.json): Qwen2.5-1.5B-Instruct, Apache-2.0, ungated, at a
# pinned revision so everybody loads the same weights.
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
SERVED, PORT = "qwen", 8021
BASE = f"http://127.0.0.1:{PORT}"  # servers in this lab bind to the loopback address only
KV_PER_TOKEN = 2 * 28 * 2 * 128 * 2  # key+value x 28 layers x 2 KV heads x 128 head dim x 2 bytes = 28,672 (Ch 6.1)
WORK = pathlib.Path(os.environ.get("LAB_WORK", ".work/lab-7-1"))
WORK.mkdir(parents=True, exist_ok=True)


def out_dir():
    forced = os.environ.get("LAB_OUT_DIR")
    if forced:
        d = pathlib.Path(forced)
        d.mkdir(parents=True, exist_ok=True)
        return d
    for candidate in (pathlib.Path("data"), pathlib.Path("../data")):
        if candidate.is_dir():
            d = candidate / "lab-7-1-serve"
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
    """Percentile (q in 0..1) of a list, no interpolation: the sorted value at position round(q * (n - 1)),
    counting from 0, so always the value of an actual request (not the ceil(q * n) "nearest-rank" rule)."""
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
# Write your answers down before you run anything below. Lab 6.2 measured this model on this card with
# a *closed* loop (each simulated user waits for its answer before sending the next request): 2,703
# tokens per second at 64 users, each request 256 tokens in and 256 out, and a median time to first
# token of 735.9 ms.
#
# The workload of this lab is smaller per request: **128 prompt tokens in, exactly 128 tokens out**.
#
# 1. **The knee.** Using only the Lab 6.2 numbers above, at about what request rate (requests per second,
#    arriving at random) will the server stop keeping up? Hint: divide a token rate by tokens per request,
#    then decide whether a shorter request should raise or lower the answer.
# 2. **Below the knee.** At half that rate, will the p99 TTFT be about the same as the median, about
#    twice it, or ten times it?
# 3. **Above the knee.** At 1.25 times the rate of question 1, does latency settle at some higher value, or
#    keep growing for as long as the test runs? What does that make of the "p99" of a 30-second test?
# 4. **Closed against open.** A closed loop with 256 users and an open loop at the rate the closed loop
#    achieved: do they report the same TTFT?
# 5. **The cache.** At the knee, how many requests are running at the same moment, and what share of a
#    KV cache your server prints in section 3 do they fill (each holds up to 256 tokens)? Which resource,
#    memory or compute, runs out first on this workload?
# 6. **Health.** While the server is far past the knee, does `GET /health` still answer 200?
# 7. **Restart.** You send SIGTERM to the server while four 400-token streams are in flight. Do the
#    streams finish, or are they cut? Does a new request sent a moment later get an answer, a refusal, or
#    nothing? Does a setting change the answer?

# %%
PREDICT = {
    "knee_req_per_s": None,
    "p99_over_median_at_half_knee": None,
    "latency_above_knee_settles_or_grows": None,
    "closed_vs_open_same_ttft": None,
    "running_requests_and_cache_share_at_knee": None,
    "health_200_when_overloaded": None,
    "sigterm_streams_finish_or_cut": None,
}
print(PREDICT)

# %% [markdown]
# ## 2 · Build: a queue by hand, and why the way you generate load matters
#
# Before any GPU: a server that handles one request at a time, each taking a random time (exponential,
# mean 100 ms, so it can do 10 requests per second at most). Two ways to test it. **Open loop:** requests
# arrive at random times at a rate you choose (a Poisson process: the gaps between arrivals are
# exponential), whether or not the server is keeping up. **Closed loop:** `N` users, each sending the
# next request the moment the last answer arrives. A real population of users behaves like the first.
# A script with a fixed number of workers behaves like the second. For this queue the open-loop answers
# are known: with arrival rate `λ` and service rate `μ`, a request's time in the system is exponential with
# mean `1 / (μ - λ)`, so its p99 is `ln(100) / (μ - λ)`. The simulation must agree with that.

# %%
MU = 10.0  # requests per second the toy server can do


def sim_open(lam, n, seed=0):
    """Returns the latency of every request and the time the last one finished (to compute the throughput)."""
    rng = random.Random(seed)
    t_arr, free_at, lat = 0.0, 0.0, []
    for _ in range(n):
        t_arr += rng.expovariate(lam)
        start = max(t_arr, free_at)
        free_at = start + rng.expovariate(MU)
        lat.append(free_at - t_arr)
    return lat, free_at


def sim_closed(users, n, seed=0):
    """`users` requests are always in the system: a finished request is replaced at once. FIFO, one server."""
    rng = random.Random(seed)
    queue = collections.deque([0.0] * users)  # arrival times of the requests in the system
    now, lat = 0.0, []
    for _ in range(n):
        arr = queue.popleft()
        now += rng.expovariate(MU)  # the server is never idle in a closed loop with users >= 1
        lat.append(now - arr)
        queue.append(now)
    return lat, now


queue_rows = []
print(f"{'mode':>12} {'load':>10} {'mean s':>8} {'p50 s':>8} {'p99 s':>8} {'theory mean':>12} {'theory p99':>11}")
for lam in (2, 5, 8, 9, 9.5):
    lat, t_last = sim_open(lam, 400_000)
    th_mean, th_p99 = 1 / (MU - lam), math.log(100) / (MU - lam)
    queue_rows.append({"mode": "open", "load": lam, "mean_s": round(statistics.mean(lat), 3), "p50_s": round(pct(lat, .5), 3),
                       "p99_s": round(pct(lat, .99), 3), "theory_mean_s": round(th_mean, 3), "theory_p99_s": round(th_p99, 3),
                       "throughput_per_s": round(len(lat) / t_last, 2), "last_2000_mean_s": ""})
    r = queue_rows[-1]
    print(f"{'open':>12} {lam:>7} /s {r['mean_s']:8.3f} {r['p50_s']:8.3f} {r['p99_s']:8.3f} {th_mean:12.3f} {th_p99:11.3f}")
lat, t_last = sim_open(11, 20_000)
tail = lat[-2000:]
queue_rows.append({"mode": "open", "load": 11, "mean_s": round(statistics.mean(lat), 3), "p50_s": round(pct(lat, .5), 3),
                   "p99_s": round(pct(lat, .99), 3), "theory_mean_s": "", "theory_p99_s": "",
                   "throughput_per_s": round(len(lat) / t_last, 2), "last_2000_mean_s": round(statistics.mean(tail), 1)})
print(f"{'open':>12} {11:>7} /s {statistics.mean(lat):8.3f} {pct(lat, .5):8.3f} {pct(lat, .99):8.3f}   (over capacity: no steady state;"
      f" the last 2,000 requests of 20,000 waited {statistics.mean(tail):.1f} s on average;"
      f" the server finished {len(lat) / t_last:.2f} requests/s, at most {MU:.0f})")
for users in (1, 4, 16, 64):
    lat, wall = sim_closed(users, 200_000)
    queue_rows.append({"mode": "closed", "load": users, "mean_s": round(statistics.mean(lat), 3), "p50_s": round(pct(lat, .5), 3),
                       "p99_s": round(pct(lat, .99), 3), "theory_mean_s": round(users / MU, 3), "theory_p99_s": "",
                       "throughput_per_s": round(len(lat) / wall, 2), "last_2000_mean_s": ""})
    r = queue_rows[-1]
    print(f"{'closed':>12} {users:>5} users {r['mean_s']:8.3f} {r['p50_s']:8.3f} {r['p99_s']:8.3f} "
          f"{r['theory_mean_s']:12.3f}   throughput {r['throughput_per_s']:.2f} requests/s")
save_csv("queue-sim.csv", queue_rows)

# %% [markdown]
# Read the two blocks. In the open loop the mean latency goes `0.125 s, 0.2 s, 0.5 s, 1 s, 2 s` as the load
# goes from 2 to 9.5 requests per second, and at 11 (more than the server can do) it never settles. In the
# closed loop latency is exactly users `/ μ` and the throughput is the server's maximum, 10 per second,
# whatever the number of users: **a closed loop can only report the server's capacity and a latency that
# grows politely with the number of users. It cannot show you an overload, because it never creates one.**
# (This is a simulation of a made-up server, not a measurement. Section 6 does the same test on the real one.)

# %% [markdown]
# ## 3 · Start the server
#
# `vllm serve` is one process that loads the model and opens an HTTP port. Four settings matter for this
# lab; everything else is the library's default, and the notebook prints what your version chose.
#
# | Flag | What it limits | Here |
# | --- | --- | --- |
# | `--max-model-len` | the longest prompt + answer one request may have; longer ones are refused at once | 4096 |
# | `--gpu-memory-utilization` | the fraction of the card's memory the server may use (weights + cache + working memory) | 0.80 |
# | `--max-num-seqs` | how many requests may be *running* (decoding) at the same time; the rest wait | default |
# | `--max-num-batched-tokens` | the token budget of one step (decode tokens + prompt chunks), Ch 6.2 | default |

# %%
VLLM_BIN = str(pathlib.Path(sys.executable).parent / "vllm")
RUNNING = []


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
    """Start `vllm serve` on 127.0.0.1 in its own process group and wait for /health."""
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


atexit.register(lambda: [stop_server(s) for s in list(RUNNING)])


def startup_facts(srv):
    """What the server says about its own memory plan and settings, as (server, key, value) rows."""
    text, out = srv.log(), []
    pats = {
        "model_loading": r"(Model loading took [\d.]+ GiB[^\n]*)",
        "kv_memory_gib": r"Available KV cache memory: ([\d.]+) GiB",
        "kv_cache_tokens": r"GPU KV cache size: ([\d,]+) tokens",
        "max_concurrency_line": r"(Maximum concurrency for [\d,]+ tokens per request: [\d.]+x)",
        "max_num_seqs": r"max[_-]num[_-]seqs\W+(\d+)",                 # the first run's pattern ("max_num_seqs=") found nothing in the log
        "max_num_batched_tokens": r"max[_-]num[_-]batched[_-]tokens\W+(\d+)",
    }
    for key, pat in pats.items():
        m = re.search(pat, text)
        if m:
            out.append({"server": srv.name, "key": key, "value": (m.group(1) or m.group(0)).strip()})
    out.append({"server": srv.name, "key": "startup_s", "value": round(srv.startup_s, 1)})
    mt = httpx.get(f"{BASE}/metrics", timeout=5).text
    for key in ("block_size", "num_gpu_blocks"):
        m = re.search(rf'{key}="([^"]+)"', mt)
        if m:
            out.append({"server": srv.name, "key": key, "value": m.group(1)})
    return out


startup_rows = []
srv = None
if HAVE_VLLM:
    srv = start_server("main")
    startup_rows += startup_facts(srv)
    for r in startup_rows:
        print(f"  {r['key']:24s} {r['value']}")
    for line in srv.log().splitlines():
        if re.search(r"(non-default args|Graph capturing finished)", line):
            print(line[-300:])
else:
    print("no GPU or no vLLM installed: skipping the server sections")

# %% [markdown]
# ## 4 · The API: what a client sees
#
# The server speaks the OpenAI HTTP API, so any OpenAI client library works against it by changing the base
# URL. Underneath it is plain HTTP and JSON, and that is all this lab uses. Five things to look at: the
# service endpoints (`/health`, `/v1/models`, `/metrics`), a completion, a chat completion, the stream of
# server-sent events (SSE), and what a refusal looks like.

# %%
def errmsg(r):
    j = r.json()
    e = j.get("error", j)
    return str(e.get("message", e) if isinstance(e, dict) else e)


api_rows = []          # saved as api-tour.csv, so that every number the chapter quotes from this tour is in a file


def api_note(what, value):
    api_rows.append({"what": what, "value": value})


if srv:
    print("GET /health ->", httpx.get(f"{BASE}/health").status_code, "(empty body)")
    models = httpx.get(f"{BASE}/v1/models").json()["data"][0]
    print("GET /v1/models ->", {k: models[k] for k in ("id", "max_model_len", "owned_by") if k in models})
    mt = httpx.get(f"{BASE}/metrics").text
    print("GET /metrics ->", len(mt.splitlines()), "lines of Prometheus text; the ones starting with vllm: are the server's own")
    api_note("GET /metrics: lines of text", len(mt.splitlines()))
    api_note("GET /v1/models: max_model_len", models.get("max_model_len"))

    req = {"model": SERVED, "prompt": "The capital of France is", "max_tokens": 12, "temperature": 0}
    r = httpx.post(f"{BASE}/v1/completions", json=req).json()
    print("\nPOST /v1/completions", json.dumps(req))
    print("  text:", repr(r["choices"][0]["text"]), "| finish_reason:", r["choices"][0]["finish_reason"], "| usage:", r["usage"])
    api_note("completion: text", r["choices"][0]["text"])
    api_note("completion: finish_reason", r["choices"][0]["finish_reason"])
    api_note("completion: usage", json.dumps(r["usage"]))
    plain_prompt_tokens = r["usage"]["prompt_tokens"]

    chat = {"model": SERVED, "messages": [{"role": "user", "content": "The capital of France is"}], "max_tokens": 12, "temperature": 0}
    r = httpx.post(f"{BASE}/v1/chat/completions", json=chat).json()
    print("\nPOST /v1/chat/completions", json.dumps(chat))
    print("  message:", r["choices"][0]["message"], "| finish_reason:", r["choices"][0]["finish_reason"], "| usage:", r["usage"])
    print("  the chat endpoint applied the model's chat template: same words, more prompt tokens than the plain completion")
    api_note("chat: message", json.dumps(r["choices"][0]["message"]))
    api_note("chat: finish_reason", r["choices"][0]["finish_reason"])
    api_note("chat: usage", json.dumps(r["usage"]))
    api_note("chat: prompt tokens minus completion prompt tokens (the template)", r["usage"]["prompt_tokens"] - plain_prompt_tokens)

    print("\nrefusals:")
    r = httpx.post(f"{BASE}/v1/completions", json={**req, "model": "no-such-model"})
    print("  unknown model ->", r.status_code, errmsg(r)[:100])
    api_note("refusal: unknown model", f"{r.status_code} {errmsg(r)}")
    r = httpx.post(f"{BASE}/v1/completions", json={**req, "prompt": [1000] * 5000})
    print("  5,000-token prompt, --max-model-len 4096 ->", r.status_code, errmsg(r)[:170])
    api_note("refusal: 5,000-token prompt", f"{r.status_code} {errmsg(r)}")
    r = httpx.post(f"{BASE}/v1/completions", json={"model": SERVED, "prompt": "hi", "max_tokens": "many"})
    print("  malformed request ->", r.status_code, errmsg(r)[:100])
    api_note("refusal: max_tokens is text", f"{r.status_code} {errmsg(r)}")
    save_csv("api-tour.csv", api_rows)

# %% [markdown]
# ### 4b · The stream, byte by byte
#
# With `"stream": true` the server answers `200` at once and keeps the connection open, sending one *event*
# per token as `data: {json}` lines separated by blank lines, and a last `data: [DONE]`. The client's TTFT
# is the time to the first event; the gaps between events are the ITL. Below: every line of a short
# completion stream, with the time each line arrived (ms after the request was sent), then the chat
# stream (whose first event carries only the role) with the usage record at the end.

# %%
sse_rows = []


def raw_stream(path, body, label, show_first=3, show_last=3):
    t0 = time.perf_counter()
    lines = []
    with httpx.stream("POST", f"{BASE}{path}", json=body, timeout=60) as r:
        print(f"{label}: HTTP {r.status_code}, content-type {r.headers.get('content-type')}")
        for line in r.iter_lines():
            lines.append(((time.perf_counter() - t0) * 1e3, line))
    shown = [(i, t, l) for i, (t, l) in enumerate(lines)]
    keep = shown[:show_first * 2] + shown[-show_last * 2:] if len(shown) > (show_first + show_last) * 2 else shown
    last_i = -1
    for i, t, l in keep:
        if i - last_i > 1:
            print(f"   ... {i - last_i - 1} more lines ...")
        print(f"   {t:8.1f} ms | {l[:230]!r}")
        last_i = i
        sse_rows.append({"endpoint": path, "line_no": i, "t_ms": round(t, 1), "line": l[:230]})
    print(f"   {len(lines)} lines in all ({sum(1 for _, l in lines if l.startswith('data:')) - 1} events + [DONE])")


if srv:
    raw_stream("/v1/completions", {"model": SERVED, "prompt": "The capital of France is", "max_tokens": 16,
                                   "temperature": 0, "stream": True}, "completion stream")
    print()
    raw_stream("/v1/chat/completions", {"model": SERVED, "messages": [{"role": "user", "content": "Name one river in France."}],
                                        "max_tokens": 16, "temperature": 0, "stream": True,
                                        "stream_options": {"include_usage": True}}, "chat stream")
    save_csv("sse-events.csv", sse_rows)

# %% [markdown]
# ## 5 · The load generator
#
# About 60 lines of `asyncio` and `httpx`. The design rules, each of which the failure playground breaks:
#
# 1. **Arrivals do not wait for the server.** Arrival times are drawn in advance (exponential gaps), and one
#    task per request is created at its scheduled time, whatever has happened to the earlier requests.
# 2. **The client must not limit concurrency.** `httpx` allows 100 connections by default; with `max_connections=None`
#    a slow server cannot throttle the generator (and so quietly turn the test into a closed loop).
# 3. **Latency starts at the scheduled arrival, not at the moment the request got sent.** If the client falls
#    behind, that time is the user's wait too. The lag is recorded (`send_lag_ms`) so you can tell whether the
#    generator itself was healthy.
# 4. **A warm-up is dropped.** Requests scheduled in the first 5 seconds of a run are sent but not measured.
# 5. **A fixed workload.** Every request has `n_in` random prompt tokens (token ids, so nothing is shared and the
#    prefix cache cannot help) and asks for exactly `n_out` tokens (`ignore_eos`), so tokens per request are known.
# 6. **The server is watched at the same time.** A second task reads `/metrics` and `/health` twice a second.

# %%
WARMUP_S = 5.0
N_IN, N_OUT = 128, 128

if HAVE_VLLM:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    LONG_IDS = tok("The library opens at nine and closes at five. Bread is baked in the village every morning. " * 600).input_ids


def make_prompt(i, n):
    """n token ids, different for every i (two ids that depend on i, then a window of a long text)."""
    lead = [1000 + (i * 7919) % 100000, 1000 + (i * 104729) % 100000]
    off = (i * 211 + 13) % (len(LONG_IDS) - n)
    return lead + LONG_IDS[off: off + n - 2]


def run_async(coro):
    """Run a coroutine to completion from a notebook cell (in a thread, so a running event loop is no problem)."""
    with concurrent.futures.ThreadPoolExecutor(1) as ex:
        return ex.submit(asyncio.run, coro).result()


def parse_metrics(text):
    """{'vllm:name': value} summed over label sets; histogram buckets skipped, _sum and _count kept."""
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


async def stream_request(client, prompt, n_out, t_sched, t0_run, kind=""):
    body = {"model": SERVED, "prompt": prompt, "max_tokens": n_out, "temperature": 0, "ignore_eos": True, "stream": True}
    t_send, stamps, status, err, done, last, finish = time.perf_counter(), [], None, "", False, "", ""
    try:
        async with client.stream("POST", f"{BASE}/v1/completions", json=body) as r:
            status = r.status_code
            if status != 200:
                err = (await r.aread()).decode(errors="replace")[:300]
            else:
                async for line in r.aiter_lines():
                    if line.startswith("data:"):
                        if "[DONE]" in line:
                            done = True
                        else:
                            stamps.append(time.perf_counter())
                            last = line
    except asyncio.CancelledError:
        raise
    except Exception as e:  # connection problems are data, not crashes
        err = repr(e)[:200]
    try:
        finish = json.loads(last[5:])["choices"][0].get("finish_reason") or ""  # the last event says why the stream ended
    except Exception:
        pass
    res = {"kind": kind, "status": status, "error": err, "complete": done, "finish_reason": finish, "chunks": len(stamps), "n_in": len(prompt),
           "sched_s": t_sched - t0_run, "send_lag_ms": (t_send - t_sched) * 1e3}
    if stamps:
        res.update(ttft_ms=(stamps[0] - t_sched) * 1e3, e2e_ms=(stamps[-1] - t_sched) * 1e3, done_s=stamps[-1] - t0_run,
                   itl=[(b - a) * 1e3 for a, b in zip(stamps, stamps[1:])])
    return res


async def poller(stop, t0_run, store, every=0.5):
    """Reads the server's /metrics and /health twice a second until `stop` is set."""
    async with httpx.AsyncClient(timeout=5.0, limits=httpx.Limits(max_connections=None)) as c:
        while not stop.is_set():
            t = time.perf_counter()
            h_ms, h_status, m = None, 0, {}
            try:
                h = await c.get(f"{BASE}/health")
                h_status, h_ms = h.status_code, (time.perf_counter() - t) * 1e3
            except Exception:
                h_ms = (time.perf_counter() - t) * 1e3
            try:
                m = parse_metrics((await c.get(f"{BASE}/metrics")).text)
            except Exception:
                pass
            store.append({"t_s": round(t - t0_run, 2), "running": metric(m, "vllm:num_requests_running"),
                          "waiting": metric(m, "vllm:num_requests_waiting"),
                          "kv_usage": metric(m, "vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"),
                          "health_status": h_status, "health_ms": round(h_ms, 1)})
            await asyncio.sleep(max(0.0, every - (time.perf_counter() - t)))


async def load_run(mode, load, duration, n_in=N_IN, n_out=N_OUT, seed=0, drain_s=120.0):
    """mode 'open': Poisson arrivals at `load` requests/s for `duration` s. mode 'closed': `load` users in a loop."""
    rng = random.Random(seed)
    arrivals = []
    if mode == "open":
        t = 0.0
        while True:
            t += rng.expovariate(load)
            if t >= duration:
                break
            arrivals.append(t)
    # open loop: prompts are built before the clock starts, so building them cannot delay an arrival
    prompts = [make_prompt(seed * 1_000_003 + i, n_in) for i in range(len(arrivals))]
    counter = iter(range(10**9))
    store, stop, tasks = [], asyncio.Event(), []
    m_before = parse_metrics((await asyncio.to_thread(httpx.get, f"{BASE}/metrics", timeout=5)).text)
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    async with httpx.AsyncClient(timeout=None, limits=limits) as client:
        t0 = time.perf_counter()
        pol = asyncio.create_task(poller(stop, t0, store))
        if mode == "open":
            for i, a in enumerate(arrivals):
                await asyncio.sleep(max(0.0, t0 + a - time.perf_counter()))
                tasks.append(asyncio.create_task(stream_request(client, prompts[i], n_out, t0 + a, t0)))
            await asyncio.sleep(max(0.0, t0 + duration - time.perf_counter()))
        else:

            async def user():
                results = []
                while time.perf_counter() < t0 + duration:
                    prompt = make_prompt(seed * 1_000_003 + next(counter), n_in)
                    now = time.perf_counter()
                    results.append(await stream_request(client, prompt, n_out, now, t0))
                return results
            tasks = [asyncio.create_task(user()) for _ in range(int(load))]
        done, pending = await asyncio.wait(tasks, timeout=duration + drain_s if mode == "closed" else drain_s)
        t_end = time.perf_counter() - t0
        for p in pending:
            p.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        results = []
        for d in done:
            r = d.result()
            results += r if isinstance(r, list) else [r]
        stop.set()
        await pol
    m_after = parse_metrics((await asyncio.to_thread(httpx.get, f"{BASE}/metrics", timeout=5)).text)
    return {"mode": mode, "load": load, "duration": duration, "results": results, "unfinished": len(pending),
            "t_end": t_end, "store": store, "m_before": m_before, "m_after": m_after}


def summarize(run, label, n_out=N_OUT):
    d = run["duration"]
    res = [r for r in run["results"] if r["status"] == 200 and r["chunks"] > 0]
    meas = [r for r in res if r["sched_s"] >= WARMUP_S]
    ttft = [r["ttft_ms"] for r in meas]
    itl = [g for r in meas for g in r["itl"]]
    e2e = [r["e2e_ms"] for r in meas]
    st = [s for s in run["store"] if s["t_s"] >= WARMUP_S]
    ma, mb = run["m_after"], run["m_before"]

    def delta(*names):
        return metric(ma, *names) - metric(mb, *names)

    srv_ttft_n = delta("vllm:time_to_first_token_seconds_count")
    srv_itl_n = delta("vllm:inter_token_latency_seconds_count", "vllm:time_per_output_token_seconds_count")
    kv = [s["kv_usage"] for s in st if s["kv_usage"] == s["kv_usage"]]
    ok_h = [s for s in st if s["health_status"] == 200]
    row = {
        "label": label, "mode": run["mode"], "offered": run["load"], "duration_s": d, "n_in": N_IN, "n_out": n_out,
        "requests_sent": len(run["results"]) + run["unfinished"], "requests_measured": len(meas),
        "throughput_req_per_s": round(len(res) / run["t_end"], 2),
        "throughput_tokens_per_s": round(sum(r["chunks"] for r in res) / run["t_end"], 1),
        "unfinished_at_cutoff": run["unfinished"], "errors": sum(1 for r in run["results"] if r["status"] != 200),
        "drain_s": round(max(0.0, run["t_end"] - d), 1),
        "ttft_ms_mean": round(statistics.mean(ttft), 1) if ttft else "", "ttft_ms_p50": round(pct(ttft, .5), 1) if ttft else "",
        "ttft_ms_p95": round(pct(ttft, .95), 1) if ttft else "", "ttft_ms_p99": round(pct(ttft, .99), 1) if ttft else "",
        "ttft_ms_max": round(max(ttft), 1) if ttft else "",
        "itl_ms_mean": round(statistics.mean(itl), 2) if itl else "", "itl_ms_p50": round(pct(itl, .5), 2) if itl else "",
        "itl_ms_p95": round(pct(itl, .95), 2) if itl else "", "itl_ms_p99": round(pct(itl, .99), 2) if itl else "",
        "itl_ms_max": round(max(itl), 1) if itl else "",
        "e2e_s_p50": round(pct(e2e, .5) / 1e3, 2) if e2e else "", "e2e_s_p99": round(pct(e2e, .99) / 1e3, 2) if e2e else "",
        "send_lag_ms_p99": round(pct([r["send_lag_ms"] for r in run["results"]], .99), 2) if run["results"] else "",
        "send_lag_ms_max": round(max(r["send_lag_ms"] for r in run["results"]), 1) if run["results"] else "",
        "server_running_max": max((s["running"] for s in st), default=float("nan")),
        "server_waiting_max": max((s["waiting"] for s in st), default=float("nan")),
        "server_waiting_median": statistics.median([s["waiting"] for s in st]) if st else "",
        "kv_usage_max": round(max(kv), 3) if kv else "", "kv_usage_median": round(statistics.median(kv), 3) if kv else "",
        "preemptions": delta("vllm:num_preemptions_total"),
        "server_ttft_ms_mean": round(delta("vllm:time_to_first_token_seconds_sum") / srv_ttft_n * 1e3, 1) if srv_ttft_n else "",
        "server_itl_ms_mean": round(delta("vllm:inter_token_latency_seconds_sum", "vllm:time_per_output_token_seconds_sum")
                                    / srv_itl_n * 1e3, 2) if srv_itl_n else "",
        # the server's histograms cover the whole run, the warm-up included; these client means cover the same requests
        "ttft_ms_mean_all": round(statistics.mean(r["ttft_ms"] for r in res), 1) if res else "",
        "itl_ms_mean_all": round(statistics.mean(g for r in res for g in r["itl"]), 2) if res and any(r["itl"] for r in res) else "",
        "health_polls": len(st), "health_ok": len(ok_h),
        "health_ms_median": round(statistics.median([s["health_ms"] for s in st]), 1) if st else "",
        "health_ms_max": round(max(s["health_ms"] for s in st), 1) if st else "",
    }
    return row


def show_header():
    print(f"{'offered':>9} {'req/s':>8} {'tok/s':>7} {'TTFT p50':>9} {'p95':>8} {'p99':>8} {'ITL p50':>8} {'p99':>7} "
          f"{'run':>4} {'wait':>5} {'KV':>5} {'drain s':>8}")


def show_row(r):
    try:
        print(f"{r['offered']:>9} {r['throughput_req_per_s']:8.2f} {r['throughput_tokens_per_s']:7.0f} {r['ttft_ms_p50']:9.1f} "
              f"{r['ttft_ms_p95']:8.1f} {r['ttft_ms_p99']:8.1f} {r['itl_ms_p50']:8.2f} {r['itl_ms_p99']:7.2f} "
              f"{r['server_running_max']:4.0f} {r['server_waiting_max']:5.0f} {r['kv_usage_max']:5.2f} {r['drain_s']:8.1f}")
    except (TypeError, ValueError):
        print(r)


if srv:
    print("warm-up: 5 s at 4 requests/s (discarded)")
    run_async(load_run("open", 4, 6.0, seed=99))

# %% [markdown]
# ## 6 · Measure: the sweep over request rates, and the knee
#
# Open loop, 30 seconds per rate (the first 5 are dropped), Poisson arrivals, 128 tokens in and 128 out. The
# columns: *req/s* and *tok/s* are the **throughput of the whole run**: every request that finished (the
# warm-up included) divided by the time from the start of the run to the last answer, so the drain after the last
# arrival is counted. Below capacity they are slightly under the offered rate (the drain is in the denominator); above
# capacity they flatten at what the server can do. *run* and *wait* are the largest number of requests the server
# reported running and waiting; *KV* is the largest fraction of its KV cache in use; *drain* is how long after the
# last arrival the last answer came.

# %%
SWEEP_RATES = [2, 4, 8, 12, 16, 18, 20, 22, 24, 28, 32]  # requests per second; denser near the knee, found by a first coarse look
DURATION = 30.0
sweep_rows, raw_rows, ts_rows = [], [], []
RUNS = {}  # (label, rate) -> run dict, kept for the failure playground
if srv:
    show_header()
    for rate in SWEEP_RATES:
        run = run_async(load_run("open", rate, DURATION, seed=int(rate * 10)))
        RUNS[("main", rate)] = run
        row = summarize(run, "main")
        sweep_rows.append(row)
        show_row(row)
        for r in run["results"]:
            if r["status"] == 200 and r["chunks"] > 0:
                raw_rows.append({"server": "main", "rate": rate, "sched_s": round(r["sched_s"], 3), "send_lag_ms": round(r["send_lag_ms"], 2),
                                 "ttft_ms": round(r["ttft_ms"], 1), "e2e_ms": round(r["e2e_ms"], 1), "chunks": r["chunks"],
                                 "itl_ms_mean": round(statistics.mean(r["itl"]), 2) if r["itl"] else ""})
        for s in run["store"]:
            ts_rows.append({"server": "main", "rate": rate, **s})
        time.sleep(3)
    save_csv("sweep-main.csv", sweep_rows)
    save_csv("requests-raw.csv", raw_rows)

# %% [markdown]
# ### 6b · Where is the knee?
#
# A knee needs a definition written down before you look. Ours: the highest offered rate at which **both**
# p99 TTFT is at most 1,000 ms and p99 ITL is at most 150 ms (made-up service targets for a streaming
# product; yours are a product decision). Change the two numbers and see how far the "knee" moves; the
# *shape* of the curve does not depend on them.

# %%
TTFT_SLO_MS, ITL_SLO_MS = 1000.0, 150.0
KNEE = None
if sweep_rows:
    ok = [r for r in sweep_rows if r["ttft_ms_p99"] <= TTFT_SLO_MS and r["itl_ms_p99"] <= ITL_SLO_MS]
    KNEE = max(r["offered"] for r in ok) if ok else None
    cap = max(r["throughput_req_per_s"] for r in sweep_rows)
    print(f"knee by our definition: {KNEE} requests/s | highest run throughput of the sweep: {cap} requests/s "
          f"({max(r['throughput_tokens_per_s'] for r in sweep_rows):.0f} tokens/s)")
    first = sweep_rows[0]
    print(f"p99 TTFT at {first['offered']} requests/s: {first['ttft_ms_p99']} ms; at the top rate "
          f"({sweep_rows[-1]['offered']}): {sweep_rows[-1]['ttft_ms_p99']} ms")

# %% [markdown]
# ### 6c · The server's own view
#
# `/metrics` is Prometheus text. The lines that matter here: `vllm:num_requests_running`, `vllm:num_requests_waiting`,
# `vllm:kv_cache_usage_perc`, `vllm:num_preemptions_total`, and the histograms
# `vllm:time_to_first_token_seconds` and `vllm:inter_token_latency_seconds`. The table compares what the *server*
# measured for TTFT and ITL (its means, from the histograms' `_sum` and `_count`) with what the *client* measured.
# **Compare like with like.** The server's counters cover the whole run, the 5-second warm-up included, while the
# client's means (`ttft_ms_mean`, `itl_ms_mean`, like every percentile) drop the requests scheduled in the first 5 s. At
# high rates those early requests are fast, so dropping them lifts the client's mean, by about 1.5 s at 32 requests per
# second. The `_all` columns are the client's means over every finished request, the same set the server counted.

# %%
if sweep_rows:
    print(f"{'offered':>8} {'client TTFT mean':>17} {'(all requests)':>15} {'server TTFT mean':>17} {'client ITL mean':>16} {'(all requests)':>15} {'server ITL mean':>16} "
          f"{'running max':>12} {'waiting max':>12} {'KV max':>7} {'KV median':>10} {'preempt':>8}")
    for r in sweep_rows:
        print(f"{r['offered']:>8} {r['ttft_ms_mean']:17.1f} {r['ttft_ms_mean_all']:15.1f} {r['server_ttft_ms_mean']:17.1f} {r['itl_ms_mean']:16.2f} "
              f"{r['itl_ms_mean_all']:15.2f} {r['server_itl_ms_mean']:16.2f} {r['server_running_max']:12.0f} {r['server_waiting_max']:12.0f} "
              f"{r['kv_usage_max']:7.3f} {r['kv_usage_median']:10.3f} {r['preemptions']:8.0f}")
    save_csv("metrics-timeseries.csv", ts_rows)
    # a text view of the queue over time at the top rate, 1 second per character
    top = [s for s in ts_rows if s["rate"] == SWEEP_RATES[-1]]
    print(f"\nrequests waiting over time at {SWEEP_RATES[-1]} requests/s (one reading per second; each # is 4 requests):")
    for s in top[::2]:
        print(f"  t={s['t_s']:5.1f} s  running {s['running']:4.0f}  waiting {s['waiting']:4.0f}  {'#' * int(s['waiting'] // 4)}")

# %% [markdown]
# ## 6d · The other limit: a cache that is too small
#
# On this workload the KV cache should not be what limits the server: compare the largest number of running
# requests in the table above, times 256 tokens, with the cache size printed in section 3. A server fails
# differently when *memory* runs out first. Same workload, same sweep rates, but the KV cache is capped at
# 128 MiB (`--kv-cache-memory-bytes`), 4,681 tokens at 28,672 bytes each, which is about 18 requests of 256 tokens.
# Predict before you run it: where does the knee move, and which `/metrics` line shows why?

# %%
small_rows = []
if srv:
    stop_server(srv)
    srv = None
    srv_small = start_server("small-cache", extra=["--kv-cache-memory-bytes", str(128 * 2**20)])
    startup_rows += startup_facts(srv_small)
    print([r for r in startup_rows if r["server"] == "small-cache" and r["key"] in ("kv_cache_tokens", "kv_memory_gib")])
    run_async(load_run("open", 4, 6.0, seed=98))
    show_header()
    for rate in [r for r in SWEEP_RATES if r <= 32]:
        run = run_async(load_run("open", rate, DURATION, seed=int(rate * 10)))
        RUNS[("small-cache", rate)] = run
        row = summarize(run, "small-cache")
        small_rows.append(row)
        show_row(row)
        for s in run["store"]:
            ts_rows.append({"server": "small-cache", "rate": rate, **s})
        time.sleep(3)
    save_csv("sweep-small-cache.csv", small_rows)
    save_csv("metrics-timeseries.csv", ts_rows)
    stop_server(srv_small)

# %% [markdown]
# ## 6e · Health checks and a graceful restart
#
# Two questions an operator asks. *Is the server healthy?* `GET /health` is a **liveness** check: it says the
# process answers, not that users are happy. The poller read it twice a second during every run above; the
# table counts how often it answered 200 and how long it took. *Can I restart it without cutting users off?*
# The test: start four 400-token streams, send `SIGTERM` to the server process after one second, and watch the
# streams, a new request, and when the process exits. It runs twice: with vLLM's default (`--shutdown-timeout 0`,
# which the server's own help text describes as "0 = abort, >0 = wait") and with `--shutdown-timeout 60`.

# %%
health_rows = []
for r in sweep_rows:
    health_rows.append({k: r[k] for k in ("offered", "health_polls", "health_ok", "health_ms_median", "health_ms_max",
                                          "ttft_ms_p99", "server_waiting_max")})
if health_rows:
    print(f"{'offered':>8} {'polls':>6} {'answered 200':>13} {'median ms':>10} {'max ms':>8} | {'p99 TTFT ms':>12} {'max waiting':>12}")
    for r in health_rows:
        print(f"{r['offered']:>8} {r['health_polls']:6d} {r['health_ok']:13d} {r['health_ms_median']:10.1f} "
              f"{r['health_ms_max']:8.1f} | {r['ttft_ms_p99']:12.1f} {r['server_waiting_max']:12.0f}")
    save_csv("health-during-load.csv", health_rows)

# %%
async def sigterm_test(srv, n_streams=4, n_out=400, wait_before=1.0):
    """The probes, the streams and the process exit are watched by separate tasks, so that every time is the time the thing
    really happened: a probe that sleeps until +1.0 s must not set the time at which the streams ended or the process exited.
    A 25 s read timeout guards against a vLLM 0.34.0 default-shutdown race that can leave aborted SSE streams open and silent."""
    ev, t_exit_box = [], {}
    async with httpx.AsyncClient(timeout=httpx.Timeout(None, read=25.0), limits=httpx.Limits(max_connections=None)) as client:
        t0 = time.perf_counter()
        streams = [asyncio.create_task(stream_request(client, make_prompt(5000 + i, 64), n_out, time.perf_counter(), t0, "inflight"))
                   for i in range(n_streams)]
        await asyncio.sleep(wait_before)
        t_term = time.perf_counter()
        os.kill(srv.proc.pid, signal.SIGTERM)  # the server process itself, not the whole group
        ev.append(("SIGTERM sent", 0.0))

        async def watch_exit():                # when does the process exit?
            while srv.proc.poll() is None and time.perf_counter() - t_term < 120:
                await asyncio.sleep(0.02)
            t_exit_box["t"] = time.perf_counter() - t_term

        async def probe():
            for delay in (0.3, 1.0):
                await asyncio.sleep(max(0.0, t_term + delay - time.perf_counter()))
                for what, fn in (("GET /health", lambda: client.get(f"{BASE}/health", timeout=3)),
                                 ("new completion", lambda: client.post(f"{BASE}/v1/completions", timeout=5, json={
                                     "model": SERVED, "prompt": "Hello", "max_tokens": 4}))):
                    try:
                        r = await fn()
                        out = f"HTTP {r.status_code}"
                    except Exception as e:
                        out = type(e).__name__
                    ev.append((f"{what} at +{delay:.1f} s", out))

        exit_task = asyncio.create_task(watch_exit())
        res, _ = await asyncio.gather(asyncio.gather(*streams), probe())
        await exit_task
        # a stream ends when its last event arrived: done_s counts from t0, SIGTERM was sent t_term - t0 after it
        t_streams = max(r["done_s"] for r in res if "done_s" in r) - (t_term - t0)
        t_exit = t_exit_box["t"]
    return res, ev, t_streams, t_exit, srv.proc.poll()


restart_rows = []
if HAVE_VLLM:
    for label, extra in (("default", []), ("--shutdown-timeout 60", ["--shutdown-timeout", "60"])):
        print(f"\nserver with {label}:")
        srv_r = start_server("restart", extra=extra)
        res, ev, t_streams, t_exit, code = run_async(sigterm_test(srv_r))
        for what, out in ev:
            print(f"  {what:28s} {out}")
        for i, r in enumerate(res):
            print(f"  stream {i}: {r['chunks']} of 400 tokens, [DONE] seen: {r['complete']}, finish_reason: {r['finish_reason'] or '-'}, "
                  f"error: {r['error'] or '-'}")
            restart_rows.append({"server": label, "item": f"stream {i}", "tokens_received": r["chunks"], "tokens_requested": 400,
                                 "done_marker": r["complete"], "finish_reason": r["finish_reason"], "detail": r["error"]})
        print(f"  the last stream ended {t_streams:.2f} s after SIGTERM; the server process exited {t_exit:.2f} s after it, exit code {code}")
        restart_rows += [{"server": label, "item": w, "tokens_received": "", "tokens_requested": "", "done_marker": "",
                          "finish_reason": "", "detail": o} for w, o in ev]
        restart_rows.append({"server": label, "item": "seconds from SIGTERM to the last stream ending", "tokens_received": "",
                             "tokens_requested": "", "done_marker": "", "finish_reason": "", "detail": round(t_streams, 2)})
        restart_rows.append({"server": label, "item": "seconds from SIGTERM to process exit", "tokens_received": "",
                             "tokens_requested": "", "done_marker": "", "finish_reason": "", "detail": f"{t_exit:.2f}, exit code {code}"})
        stop_server(srv_r)
    save_csv("graceful-restart.csv", restart_rows)

# %% [markdown]
# ## 6f · Multi-GPU serving: explained, not run here
#
# Not run here: this book has one GPU. When a model does not fit one card, or one card's bandwidth is too slow
# for the latency target, a server splits the model across GPUs. In **tensor parallelism** (`--tensor-parallel-size N`
# in vLLM) every weight matrix is cut into `N` slices, one per GPU; each GPU computes its slice for every token and
# the GPUs add their partial results together with an **all-reduce** (twice per transformer layer, in the Megatron
# design). Each GPU then reads `1/N` of the weights per decode step, so the weight-read part of the step shrinks
# `N`-fold, but every layer pays a communication step, and the attention heads (and so the KV cache) are split
# too: `N` must divide the number of query heads, and with fewer KV heads than GPUs each GPU keeps a copy of one. The arithmetic below uses the published configurations
# (`data/models.json`); it is arithmetic, not a measurement.

# %%
CONFIGS = {  # layers, hidden, query heads, kv heads, head_dim, parameters  (data/models.json)
    "Qwen2.5-1.5B (serving model)": (28, 1536, 12, 2, 128, 1_543_714_304),
    "Qwen2.5-7B": (28, 3584, 28, 4, 128, 7_615_616_512),
    "Llama-3-70B": (80, 8192, 64, 8, 128, 70_553_706_496),
}
tp_rows = []
print(f"{'model':30s} {'N':>2} {'weights/GPU GB':>15} {'KV bytes/token/GPU':>19} {'all-reduce MB per 64-token step':>32}  note")
for name, (L, H, QH, KV, HD, P) in CONFIGS.items():
    for n in (1, 2, 4, 8):
        note = "" if QH % n == 0 else f"not allowed: {QH} query heads do not divide by {n}"
        if n > KV:
            kv_per_gpu, note = 2 * L * 1 * HD * 2, (note or "KV heads fewer than GPUs: each GPU keeps a copy of one")
        else:
            kv_per_gpu = 2 * L * (KV // n) * HD * 2
        w_gb = P * 2 / n / 1e9
        ar_mb = 0 if n == 1 else 2 * L * 64 * H * 2 / 1e6  # 2 all-reduces per layer, each 64 tokens x hidden x 2 bytes
        tp_rows.append({"model": name, "tp_size": n, "weights_gb_per_gpu_fp16": round(w_gb, 2), "kv_bytes_per_token_per_gpu": kv_per_gpu,
                        "allreduce_payload_mb_per_64_token_step": round(ar_mb, 1), "note": note})
        print(f"{name:30s} {n:>2} {w_gb:15.2f} {kv_per_gpu:19,d} {ar_mb:32.1f}  {note}")
save_csv("tp-arithmetic.csv", tp_rows)

# %% [markdown]
# ## 7 · Checkpoint
#
# Compare with your run. Timings depend on your GPU and CPU; the shapes must match: flat latency, then a knee, then a
# wall; throughput that stops at a ceiling; a queue that appears only past the knee.

# %%
if sweep_rows:
    lo, hi = sweep_rows[0], sweep_rows[-1]
    print(f"open loop, {lo['offered']} requests/s: throughput {lo['throughput_req_per_s']}, TTFT p50/p99 {lo['ttft_ms_p50']}/{lo['ttft_ms_p99']} ms, "
          f"ITL p50/p99 {lo['itl_ms_p50']}/{lo['itl_ms_p99']} ms")
    print(f"open loop, {hi['offered']} requests/s: throughput {hi['throughput_req_per_s']}, TTFT p50/p99 {hi['ttft_ms_p50']}/{hi['ttft_ms_p99']} ms, "
          f"max waiting {hi['server_waiting_max']:.0f}, drain {hi['drain_s']} s")
    print("knee:", KNEE, "requests/s | health answered 200 in",
          f"{sum(r['health_ok'] for r in sweep_rows)} of {sum(r['health_polls'] for r in sweep_rows)} polls across the sweep")
print("your predictions:", PREDICT)

# %% [markdown]
# ## 8 · Explore
#
# | Knob | Try | Question |
# | --- | --- | --- |
# | `SWEEP_RATES` | add rates between the last two below the knee and the first above it | How sharp is the knee? Between which two rates does p99 TTFT grow most? |
# | `N_IN`, `N_OUT` | 1,024 in and 32 out; 32 in and 512 out | Which workload has the lower knee in requests per second, and which in tokens per second? Which of TTFT and ITL moves? |
# | `DURATION` | 15 and 60 seconds | Which rows change, and which do not? (Failure playground 9c.) |
# | `TTFT_SLO_MS` | 300, 3,000 | How far does the knee move? Is the "capacity" of the server a property of the server? |
# | `--max-num-seqs` | 16 and 64 (add to `start_server(extra=...)`) | With a limit of 16, where do the other requests wait, and which `/metrics` line shows it? What happens to ITL? |
# | `--max-num-batched-tokens` | 512 and 8,192 | What changes in ITL p99 at a rate near the knee, and why? (Ch 6.2, part 6.) |
# | `--kv-cache-memory-bytes` | 64 MiB, 256 MiB | At which cache size does the knee stop being a cache knee? Watch `vllm:num_preemptions_total`. |
# | `WARMUP_S` | 0 | Does the first rate's p99 change? Why is a warm-up needed? |

# %% [markdown]
# ## 9 · Failure playground
#
# Three ways to get the wrong answer from a correct server. Each cell prints a "report" a colleague might write.
# For each: what is the symptom, what is wrong with the measurement (not the server), what evidence convinces
# you, and what do you change?

# %% [markdown]
# ### 9a · "The server does N requests per second at a p99 of X ms"
#
# A colleague measures with a script of `C` workers that each send a request, wait for the answer and send
# the next (a closed loop), then reports the requests per second the script achieved as the load the server
# was tested at. Below: the closed loop at 16, 64 and 256 workers, then the open loop at the rate the 256-worker
# run achieved, and at 1.25 times that rate. Before you run it: what do you expect the open loop to show?

# %%
cl_rows = []
srv = None
if HAVE_VLLM:
    srv = start_server("main-again")
    startup_rows += startup_facts(srv)
    run_async(load_run("open", 4, 6.0, seed=97))
    show_header()
    for users in (16, 64, 256):
        run = run_async(load_run("closed", users, DURATION, seed=7000 + users))
        row = summarize(run, "closed-loop")
        row["offered"] = f"{users} users"
        cl_rows.append(row)
        show_row(row)
        time.sleep(3)
    rate0 = cl_rows[-1]["throughput_req_per_s"]
    print(f"\n  report: 'we tested at {rate0} requests/s; p99 TTFT {cl_rows[-1]['ttft_ms_p99']} ms, p99 ITL {cl_rows[-1]['itl_ms_p99']} ms'")
    print("  the same rate, from users who do not wait for the server:")
    for mult in (1.0, 1.25):
        rate = round(rate0 * mult, 1)
        run = run_async(load_run("open", rate, DURATION, seed=7100 + int(mult * 100)))
        row = summarize(run, "open-loop-at-closed-rate")
        cl_rows.append(row)
        show_row(row)
        time.sleep(3)
    save_csv("closed-vs-open.csv", cl_rows)

# %% [markdown]
# Questions: how many requests were in the system during the 256-user run, and what did that do to TTFT? Why did
# the closed loop's throughput stop at a ceiling while its TTFT kept looking bounded? What would an honest report of
# the closed-loop run have said (a capacity, a latency at a fixed number of users)? What does the open loop
# add that no number of closed-loop workers can?

# %% [markdown]
# ### 9b · "The average latency is fine"
#
# A dashboard shows the *mean* TTFT and the *mean* ITL and turns red above 1,500 ms and 100 ms. Below: the sweep
# of section 6, with the mean, the median and the tail side by side, and the number of requests each percentile
# stands on. Find the rate where the dashboard is still green and a real user is not.

# %%
tail_rows = []
if sweep_rows:
    print(f"{'offered':>8} {'n':>5} | {'TTFT mean':>9} {'p50':>7} {'p95':>8} {'p99':>8} {'max':>8} | {'ITL mean':>8} {'p50':>6} {'p99':>7} {'max':>7} | dashboard")
    for r in sweep_rows:
        green = r["ttft_ms_mean"] < 1500 and r["itl_ms_mean"] < 100
        tail_rows.append({"offered": r["offered"], "requests_measured": r["requests_measured"],
                          **{k: r[k] for k in ("ttft_ms_mean", "ttft_ms_p50", "ttft_ms_p95", "ttft_ms_p99", "ttft_ms_max",
                                               "itl_ms_mean", "itl_ms_p50", "itl_ms_p95", "itl_ms_p99", "itl_ms_max")},
                          "mean_dashboard_green": green})
        print(f"{r['offered']:>8} {r['requests_measured']:5d} | {r['ttft_ms_mean']:9.1f} {r['ttft_ms_p50']:7.1f} {r['ttft_ms_p95']:8.1f} "
              f"{r['ttft_ms_p99']:8.1f} {r['ttft_ms_max']:8.1f} | {r['itl_ms_mean']:8.2f} {r['itl_ms_p50']:6.2f} {r['itl_ms_p99']:7.2f} "
              f"{r['itl_ms_max']:7.1f} | {'green' if green else 'red'}")
    save_csv("tail.csv", tail_rows)

# %% [markdown]
# Questions: at which rate does the mean first stay green while p99 is more than three times the mean? How many of
# the 127 inter-token gaps of one request does a single slow step affect? Why is the tail of ITL (a step shared with a
# prompt chunk, Ch 6.2) a different story from the tail of TTFT (waiting in a queue)? How many requests does a
# p99 stand on at the lowest rate, and what is the p99 of 20 numbers? What would you alert on instead of the mean?

# %% [markdown]
# ### 9c · "Latency explodes past the knee, and the p99 of the test depends on how long you ran it"
#
# Above the knee the queue grows for as long as requests keep arriving faster than they leave, so the TTFT of the
# k-th request is larger than that of the (k-1)-th. Below: the TTFT of every request against its arrival time
# at a rate above the knee and one below it, and then the p99 of the same rate measured over three different test
# lengths. Predict: do the three p99 values agree?

# %%
over_rows, dur_rows = [], []
OVER = None
if sweep_rows and srv:
    cap = max(r["throughput_req_per_s"] for r in sweep_rows)
    OVER = round(cap * 1.25, 1)
    below = KNEE if KNEE else SWEEP_RATES[1]
    for rate in (below, OVER):
        run = run_async(load_run("open", rate, DURATION, seed=int(rate * 10) + 5))
        print(f"\nrate {rate} requests/s: TTFT (ms) of requests by arrival time, median of each 5-second slice")
        res = [r for r in run["results"] if r["status"] == 200 and r["chunks"] > 0]
        for lo in range(0, int(DURATION), 5):
            sl = [r["ttft_ms"] for r in res if lo <= r["sched_s"] < lo + 5]
            if sl:
                over_rows.append({"rate": rate, "arrival_from_s": lo, "arrival_to_s": lo + 5, "requests": len(sl),
                                  "ttft_ms_p50": round(pct(sl, .5), 1), "ttft_ms_p99": round(pct(sl, .99), 1)})
                print(f"  arrivals {lo:2d}-{lo + 5:2d} s: n={len(sl):3d}  median {pct(sl, .5):8.1f}  p99 {pct(sl, .99):8.1f}  {'#' * min(60, int(pct(sl, .5) // 250))}")
        print(f"  unfinished when we stopped waiting: {run['unfinished']}; drain {max(0, run['t_end'] - DURATION):.1f} s after the last arrival")
        time.sleep(3)
    print(f"\np99 TTFT at {OVER} requests/s against the length of the test:")
    for d in (15.0, 30.0, 60.0):
        run = run_async(load_run("open", OVER, d, seed=int(OVER * 10) + 9))
        row = summarize(run, f"duration-{int(d)}s")
        dur_rows.append({k: row[k] for k in ("label", "offered", "duration_s", "requests_measured", "throughput_req_per_s",
                                             "ttft_ms_p50", "ttft_ms_p95", "ttft_ms_p99", "ttft_ms_max", "server_waiting_max", "drain_s")})
        print(f"  {d:4.0f} s: n={row['requests_measured']:4d}  TTFT p50 {row['ttft_ms_p50']:8.1f}  p99 {row['ttft_ms_p99']:8.1f}  "
              f"max waiting {row['server_waiting_max']:.0f}  drain {row['drain_s']} s")
        time.sleep(3)
    save_csv("overload-slices.csv", over_rows)
    save_csv("duration-vs-percentile.csv", dur_rows)

# %% [markdown]
# Questions: what is the slope of the median TTFT against arrival time above the knee, and what is the server doing
# (check `vllm:num_requests_waiting`) that makes it that? Why does p99 depend on the length of the test only above
# the knee? What would you report for "the latency at this rate" past the knee (hint: not a percentile)? How long does it
# take for the queue of the longest test to empty after the arrivals stop, and what does `/health` say meanwhile?

# %%
if srv:
    stop_server(srv)
    srv = None
    save_csv("server-startup.csv", startup_rows)

# %% [markdown]
# ## 10 · Versions tested

# %%
print("Python", platform.python_version(), "|", platform.platform())
print("vLLM", VLLM_VERSION, "| httpx", importlib.metadata.version("httpx") if HAVE_VLLM else None)
for pkg in ("torch", "transformers"):
    try:
        print(pkg, importlib.metadata.version(pkg))
    except importlib.metadata.PackageNotFoundError:
        pass
try:
    import torch
    print("PyTorch CUDA runtime", torch.version.cuda)
except Exception:
    pass
print("model", MODEL_ID, "revision", REVISION, "| dtype float16")
print("GPU:", MACHINE)
if ON_GPU:
    try:
        print("NVIDIA driver", subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                              capture_output=True, text=True).stdout.strip())
    except Exception:
        pass
print("vLLM servers still running from this notebook:", [s.name for s in RUNNING])
