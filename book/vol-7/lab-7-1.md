# Lab 7.1 · Serve a Model, Load-Test It Open Loop, Find the Knee, and Break the Measurement

**Goal:** serve the model with vLLM on the loopback address; call it through the OpenAI-compatible API and read the raw bytes of a stream; write an open-loop load generator (asyncio + httpx) and measure TTFT and inter-token latency as percentiles at 11 request rates; find the knee; read the server's `/metrics` during the load; see what `/health` says when the server is drowning and what `SIGTERM` does to streams in flight; then get three wrong answers from a correct server on purpose.

**Time:** about 3 hours, of which about 30 minutes are the notebook running (it starts four to five servers, about 35 seconds each, and sweeps for about 25 minutes). **Runs on:** an NVIDIA GPU with at least 12 GB for the numbers in the book (the RTX 3060 12 GB); a free 16 GB Kaggle or Colab T4 should also run it, because every memory setting is a fraction of the card and the knee is found by the notebook itself, but this book did not run a T4. The queue by hand (section 2) needs only Python. The notebook starts `vllm serve` as a child process bound to `127.0.0.1` and stops it again; it needs about 3 GB of disk for the weights.

**Versions tested:** the book's numbers come from the `ai` machine: NVIDIA GeForce RTX 3060 12 GB (compute capability 8.6, driver 580.178.04), Python 3.12.3, **vLLM 0.34.0** with the PyTorch it pins, 2.14.0 (CUDA runtime 13.0), transformers 5.22.2, httpx 0.29.0, Linux, model `Qwen/Qwen2.5-1.5B-Instruct` at revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` in float16, executed headless on 2026-11-30 in the virtual environment of Lab 6.2 (`uv pip install vllm nbconvert ipykernel`). Not run here: a T4, other vLLM versions (defaults such as `--max-num-seqs` and the shutdown behaviour change between versions; the notebook prints what yours did), several GPUs, and a load balancer in front of several replicas.

{{diagram lab-7-1-01.jsx | What you will build}}

{{notebook notebooks/lab-7-1-serve.ipynb | Lab 7.1 · Serving a real model}}

## Steps

The notebook walks through each step with code you run and change. In outline:

1. **Predict first.** Before running anything, write down: the request rate at which the server stops keeping up (using only Lab 6.2's numbers); the p99 against the median TTFT at half that rate; whether latency above the knee settles or keeps growing; whether a closed loop and an open loop at the same rate report the same TTFT; how many requests run at the knee and how much of the cache they fill; whether `/health` still says 200 when the server is far past the knee; and whether `SIGTERM` finishes or cuts streams in flight.
2. **Build a queue by hand** (`queue-sim.csv`). One server that does 10 requests per second, tested open loop and closed loop; check the simulation against `1 ÷ (μ − λ)`.
3. **Start the server** (`vllm serve`, loopback only) and read what it planned (`server-startup.csv`).
4. **Call the API.** `/health`, `/v1/models`, `/metrics`; a completion; a chat completion; three refusals (`api-tour.csv`); then the stream byte by byte, with the time of each line (`sse-events.csv`).
5. **Write the load generator.** Poisson arrivals drawn in advance, unlimited client connections, latency from the scheduled arrival, a dropped warm-up, a fixed workload (128 tokens in, 128 out), and a poller for `/metrics` and `/health`.
6. **Measure.**
   - **a.** the sweep over request rates, 30 s each (`sweep-main.csv`, `requests-raw.csv`);
   - **b.** the knee, from a definition you write down first;
   - **c.** the server's own view: running and waiting requests, KV cache usage, server-side against client-side latency over the same requests (`metrics-timeseries.csv`; the notebook adds `ttft_ms_mean_all` and `itl_ms_mean_all` for this);
   - **d.** the same sweep with the KV cache capped at 128 MiB (`sweep-small-cache.csv`);
   - **e.** `/health` during the load (`health-during-load.csv`) and a `SIGTERM` test with and without `--shutdown-timeout` (`graceful-restart.csv`);
   - **f.** tensor parallelism as arithmetic, not run here (`tp-arithmetic.csv`).
7. **Check** your Predict answers against the printed numbers.
8. **Break the measurement three ways** (`closed-vs-open.csv`, `tail.csv`, `overload-slices.csv`, `duration-vs-percentile.csv`).

## Checkpoint

On the RTX 3060 the notebook printed these lines (yours differ in the timings; the shapes must match: flat latency, a knee, a wall; a throughput that flattens; a queue that appears only past the knee):

```text
```text
        open       2 /s    0.125    0.087    0.577        0.125       0.576
      closed    64 users    6.396    6.359    8.370        6.400   throughput 10.00 requests/s
server 'main' ready after 34 s
  kv_cache_tokens          190,464
  max_concurrency_line     Maximum concurrency for 4,096 tokens per request: 46.50x
POST /v1/completions ... usage: {'prompt_tokens': 5, 'total_tokens': 17, 'completion_tokens': 12, ...}
POST /v1/chat/completions ... usage: {'prompt_tokens': 34, 'total_tokens': 36, 'completion_tokens': 2, ...}
  unknown model -> 404 The model `no-such-model` does not exist. Valid aliases: qwen.
   34 lines in all (16 events + [DONE])
  offered    req/s   tok/s  TTFT p50      p95      p99  ITL p50     p99  run  wait    KV  drain s
        2     1.89     242      47.3     52.1     67.2    11.12   27.00    8     0  0.01      1.2
       20    18.44    2360     165.2    293.3    349.9    41.66  133.26  209     0  0.24      3.5
       22    18.83    2410     330.9   2924.4   3019.6    75.10  205.98  256    62  0.31      6.8
       32    19.29    2470    8989.7  15038.7  15476.2   100.34  230.94  256   294  0.32     19.7
knee by our definition: 20 requests/s | highest run throughput of the sweep: 19.29 requests/s (2470 tokens/s)
[{'server': 'small-cache', 'key': 'kv_cache_tokens', 'value': '4,672'}]
        8     6.90     884      54.6    506.6    586.3    11.96   46.67   22     7  1.00      1.4
       12     9.61    1230    4767.8   7472.1   7922.5    12.57   96.76   26    81  1.00      8.3
knee: 20 requests/s | health answered 200 in 675 of 675 polls across the sweep
  stream 0: 86 of 400 tokens, [DONE] seen: True, finish_reason: abort, error: -
  stream 0: 400 of 400 tokens, [DONE] seen: True, finish_reason: length, error: -
 256 users    25.01    3201     837.4   1354.9   1364.1    44.19  274.20  256    20  0.34      3.1
     25.0    18.65    2387    3189.3   6540.9   6704.3    99.65  192.61  256   127  0.32     10.3
      22   571 |    1055.6   330.9   2924.4   3019.6   3063.3 |    78.93  75.10  205.98  305.7 | green
      24   580 |    1307.1   336.3   4055.6   4352.8   4564.7 |    84.81  95.90  187.58  216.8 | green
    15 s: n= 236  TTFT p50    234.5  p99    387.0  max waiting 0  drain 3.8 s
    30 s: n= 581  TTFT p50    192.0  p99    926.5  max waiting 12  drain 5.0 s
    60 s: n=1312  TTFT p50    232.8  p99   5565.9  max waiting 125  drain 9.6 s
```

**Provenance notes.** The API tour values (614 metric lines, usage records, refusal texts) were captured against a fresh server and saved to `api-tour.csv` (`data/lab-7-1-serve/reruns/api_tour.py`). The `SIGTERM` test was re-run for three repeats per setting with streams, probes and process exit watched in separate tasks (`data/lab-7-1-serve/reruns/restart-repeat.csv`): with `--shutdown-timeout 60` all four streams finished in a median of 3.52 s (3.51 to 3.52 s) and the server exited in 6.19 s (6.19 to 6.23 s); with the default `--shutdown-timeout 0`, tokens stopped immediately at `SIGTERM` (median +0.001 s, 84 to 86 of 400 tokens), while a vLLM 0.34.0 shutdown race left the four streams open past a 25 s cutoff in all three repeats until the client disconnected (then exit in 0.30 to 0.32 s; the first single run in `graceful-restart.csv` closed with `finish_reason: abort` within 1.0 s). Steady-window open-loop capacity (18 to 24 requests/s, three 60 s repeats each, server counters over seconds 15 to 60) is saved in `data/lab-7-1-serve/reruns/capacity-repeat.csv` (at 24 requests/s saturated: median 18.49 completed requests/s, range 18.22 to 19.20; by generated tokens, 19.16 requests/s, range 18.92 to 19.17). `queue-sim.csv` was re-run on the CPU with the throughput of the 11-requests-per-second row corrected to 10.08 (`data/lab-7-1-serve/reruns/queue_sim.py`). Client means over all requests, next to the server's, are computed from `requests-raw.csv` by `data/lab-7-1-serve/reruns/client_vs_server.py`.

You are done with the build part when:

- the queue simulation agrees with `1 ÷ (μ − λ)`, and you can say why the closed loop's throughput never exceeds 10 per second whatever the number of users;
- your sweep has a flat region, a knee and a wall, your own definition of the knee gives a number, and the throughput flattens while the offered rate keeps rising (the plateau is a 30-second whole-run average, so a lower bound on capacity);
- you can say from the `/metrics` columns which resource limited the server with the default cache (the running count stopped at a cap, the KV cache stayed under a third full) and which with the small one (KV cache 100 %, preemptions growing, ITL flat);
- the stream you printed shows one `data:` line per token and a final `data: [DONE]`, and you can compute TTFT and ITL from the timestamps;
- you know what the server did to the four streams on `SIGTERM` with the default setting, and with `--shutdown-timeout 60`.

## Explore

The notebook's Explore table has eight knobs: the list of rates (add some between the last rate below the knee and the first above it), the prompt and answer lengths (1,024 in and 32 out; 32 in and 512 out), the length of each run (15 and 60 s), the two numbers of the knee definition, `--max-num-seqs` (16 and 64), `--max-num-batched-tokens` (512 and 8,192), `--kv-cache-memory-bytes` (64 and 256 MiB) and the warm-up. For each, write one sentence: *what changed, and why*.

## Failure playground

| | Break | Symptom you will see | What you are learning |
| --- | --- | --- | --- |
| 9a | a closed loop of 16, 64 and 256 workers, reported as "requests per second tested", then an open loop at the rate the 256 workers achieved | 8.94, 22.16 and 25.01 requests per second with p99 TTFT 261.8, 677.0 and 1,364.1 ms; the open loop at 25.0 gives a median TTFT of 3,189.3 ms and p99 6,704.3 ms, and a throughput (18.65) below the closed loop's | a closed loop cannot overload a server and may not even measure the same capacity; what an honest report of it would say |
| 9b | a dashboard that watches only the mean TTFT (red above 1,500 ms) and the mean ITL (red above 100 ms) | green at 22 and 24 requests per second, where p99 TTFT is 3,019.6 and 4,352.8 ms; red only at 28 | the mean and the median describe the early arrivals, not the user who waits; how many requests a percentile stands on |
| 9c | a percentile taken above the knee | at 24.1 requests per second the median TTFT by arrival-time slice goes 131.1 to 6,428.7 ms; the p99 is 387.0 ms over 15 s, 926.5 ms over 30 s and 5,565.9 ms over 60 s; the 24 requests per second run of the sweep gave 4,352.8 ms | above the knee a percentile depends on how long you ran; one run is not a measurement; what to report instead |

Diagnose each one in writing before you fix it: the symptom, the cause, the evidence that convinced you, the fix. Review 7.1 has hints.
