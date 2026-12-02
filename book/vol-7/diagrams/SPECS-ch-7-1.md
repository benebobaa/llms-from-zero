# Diagram specs: Ch 7.1 and Lab 7.1

The illustrator draws only what is written here. Every number comes from `book/vol-7/ch-7-1.md`, `lab-7-1.md`, `data/models.json`, or `data/lab-7-1-serve/*.csv`
(executed on the RTX 3060 on 2026-11-30: vLLM 0.34.0, PyTorch 2.14.0+cu130, model Qwen2.5-1.5B-Instruct at revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, float16,
`--max-model-len 4096 --gpu-memory-utilization 0.80`, workload 128 random prompt tokens in and exactly 128 tokens out).
House style as `book/vol-6/diagrams/SPECS-ch-6-2.md`: one `<svg viewBox="0 0 760 H">`, `var(--cds-*)` colours only, series told apart by tone, marker, dash and direct labels
(never colour alone), a plain-text `aria-label` / `<title>` stating each diagram's one point. Chart diagrams read a `*.props.json` generated from the CSV by `data/make-props.py`
(never typed by hand). Simulation, arithmetic or model values and measured values must be visibly different (dashed vs solid, label "simulation" / "arithmetic" / "measured").

Fixed numbers: KV cache 28,672 B per token; the server planned 190,464 tokens of KV cache (2,976 blocks of 64 tokens, 5.59 GiB available); ready 33.6 s after start (3.97 s loading weights);
`--max-num-seqs` default 256 (the running count stopped at 256); knee 20 requests/s by the definition "p99 TTFT <= 1,000 ms and p99 ITL <= 150 ms"; 30 s throughput plateau 19.29 requests/s = 2,470 tokens/s at 32 offered (a whole-run average, drain included: a lower bound on capacity).

## ch-7-1-01 · Ch 7.1 at a glance (concept map)
Point: a service is a client, a front end, a queue, a scheduler and a GPU, watched by the server's own metrics, and its quality is read at the knee of the latency curve.
Left to right: **Client / load generator** (box; "arrivals on a clock: open loop") -> **HTTP front end** ("validate, tokenize; refusals 404 / 400 here") -> **Waiting queue** (`vllm:num_requests_waiting`) -> **Scheduler** ("admit if running < `--max-num-seqs` and KV blocks are free") -> **Running batch on the GPU** (`vllm:num_requests_running`, "weights read once per step" Ch 6.2) -> back to the client as **SSE stream: one event per token, `data: [DONE]`**.
Under the scheduler a small grid labelled **KV cache** with `vllm:kv_cache_usage_perc`. Along the bottom, a strip **/metrics (Prometheus text)** feeding three tags: "queue", "KV cache", "TTFT / ITL histograms".
Three result tags with measured numbers: "knee: 20 requests/s", "30 s plateau: 19.3 requests/s = 2,470 tokens/s (whole-run average)", "idle TTFT 47.3 ms, ITL 11.12 ms (p50 at 2 requests/s)".
Tags "part 1 ... part 9" pointing to the chapter sections. A dashed side box "not run here: tensor parallelism across GPUs" attached to the GPU box.

## ch-7-1-02 · The lifecycle of a request
Point: four gates between arrival and first token, each with its own setting and its own metric.
A horizontal path with four numbered gates and, under each, the setting and the metric:
1 **Front end** ("parse JSON, check model name and length, tokenize") - setting `--max-model-len 4096` - refusals: "404 unknown model", "400 prompt 5,000 tokens > 4,096" (quote the lab's messages shortened).
2 **Waiting queue** - metric `vllm:num_requests_waiting` ("0 up to 20 requests/s, 62 at 22, 294 at 32").
3 **Admission** ("running < `--max-num-seqs` (256 here) AND free KV blocks for the prompt; step budget `--max-num-batched-tokens`") - settings `--max-num-seqs`, `--max-num-batched-tokens`, `--gpu-memory-utilization 0.80` (-> 190,464 tokens of KV cache).
4 **Running batch** ("shares each step with the others; each token -> text -> one SSE event; blocks freed at the end") - metric `vllm:num_requests_running` ("8 at 2 requests/s, 209 at 20, 256 from 22").
Below the path, the timing at light load as one bar: "TTFT 47.3 ms" then "127 gaps of about 11 ms" = "about 1.5 s end to end (median at 2 requests/s)". A small box "start-up: 33.6 s until /health answers (3.97 s of it loading the weights)".

## ch-7-1-03 · The stream in time
Point: the first event marks TTFT, the gaps are ITL, and the last event carries the finish reason before `[DONE]`.
A time axis in ms (0 to 190), the data of `data/lab-7-1-serve/sse-events.csv`, endpoint `/v1/completions`: the request leaves the client at 0 (arrow labelled "POST, stream: true"); event ticks at 27.0, 37.3, 47.7 ms ... and the last at 183.5 ms ("finish_reason: length"), then "data: [DONE]" at 183.6 ms. Brackets: "TTFT 27.0 ms" from 0 to the first tick; "ITL 10.3 ms" between the first two ticks and "10.4 ms" between the next two; a note "16 events, mean gap (183.5 - 27.0) / 15 = 10.4 ms".
Beside the axis, three raw SSE lines drawn as monospaced text boxes (shortened exactly as in the chapter): the first event (`"text":" Paris"`), a middle event, the last event (`"finish_reason":"length"`), and `data: [DONE]`, each with a blank line after it (draw the blank line as a faint gap).
Below, a second, smaller strip for the chat stream (14 events): first event "delta: role assistant, content empty" at 29.9 ms, the text events, and the last before `[DONE]`: "choices: [], usage: prompt 35, completion 12, total 47".

## ch-7-1-04 · Load-test setup: open loop and closed loop
Point: an open loop sends on a clock and the queue can grow without limit; a closed loop sends when the last answer returns and can hold at most as many requests as it has workers.
Left panel "Open loop": a timeline of arrival ticks at random gaps (exponential, mean 1 / rate); each tick spawns an arrow to the server; below the server a queue drawn as a stack that grows to the right when the arrival ticks outpace the finished ones. Labels: "arrival times drawn in advance", "latency starts at the scheduled arrival", "client connections unlimited".
Right panel "Closed loop": N = 3 workers drawn as loops (send -> wait -> send); the server queue never holds more than 3; label "at most N requests in the system, whatever the server does".
Bottom, a measured comparison (a small table drawn as text, from `data/lab-7-1-serve/closed-vs-open.csv`): "closed loop, 256 workers: 25.01 requests/s, TTFT p99 1,364.1 ms" and "open loop at 25.0 requests/s: TTFT p99 6,704.3 ms; at 31.3: 15,443.5 ms"; and the toy simulation (`data/lab-7-1-serve/queue-sim.csv`, label "simulation"): "closed, 1 / 16 / 64 users: throughput 10.00 requests/s each".

## ch-7-1-05 · Measured: latency percentiles against the offered rate (the knee)
Point: latency is flat, then explodes within a few requests per second; throughput stops at a ceiling.
Three small multiples sharing the x axis, offered rate (2, 4, 8, 12, 16, 18, 20, 22, 24, 28, 32 requests/s, linear), data `data/lab-7-1-serve/sweep-main.csv`.
Top: `ttft_ms_p50`, `ttft_ms_p95`, `ttft_ms_p99` (three lines, p50 solid, p95 dashed, p99 thick; log y axis from 10 ms to 20,000 ms: 47.3 to 8,989.7; 52.1 to 15,038.7; 67.2 to 15,476.2) with a horizontal dotted guide at 1,000 ms labelled "target: p99 TTFT <= 1,000 ms".
Middle: `itl_ms_p50` (11.12 to 100.34) and `itl_ms_p99` (27.00 to 230.94; the 150 ms guide dotted, "target: p99 ITL <= 150 ms"); annotation "p50 flattens at about 100 ms: the batch is full".
Bottom: `throughput_req_per_s` (1.89 to 19.29) with a dashed diagonal "offered = throughput" and a dotted horizontal "30 s plateau 19.3 requests/s (2,470 tokens/s)".
A vertical band across all three at 20 to 22 labelled "knee: 20 requests/s (p99 TTFT 349.9 ms) -> 22 requests/s (3,019.6 ms)". Direct labels at the right end of each line (no legend). Caption "open loop, Poisson arrivals, 128 tokens in and out, 30 s per rate (first 5 s dropped); vLLM 0.34.0 on an RTX 3060".

## ch-7-1-06 · A dashboard sketched from real numbers
Point: the same three server signals (running, waiting, KV cache) tell a compute-limited server from a cache-limited one.
Two columns of three stacked time-series panels, x = seconds into the run (0 to 50), data `data/lab-7-1-serve/metrics-timeseries.csv`.
Left column "default cache (190,464 tokens), 32 requests/s": `running` (rises 0 to 256 by about second 8 and stays), `waiting` (0 until about second 8, then up to a peak of about 300 near second 30 and back to 0 near second 45, the queue draining after the arrivals stop at 30 s), `kv_usage` (max 0.322, a flat low line with a dotted 100 % guide above it). Row labels as the metric names. Sub-caption "ITL p50 100.34 ms; TTFT p50 8,989.7 ms".
Right column "128 MiB cache (4,672 tokens), 12 requests/s" (rows with `server == small-cache`, `rate == 12`): `running` (levels at about 26), `waiting` (climbing to 81), `kv_usage` (pinned at 1.0). Sub-caption "ITL p50 12.57 ms; TTFT p50 4,767.8 ms; preemptions 152".
Between the columns, a small comparison table drawn as text: "ITL p50 (32 vs 12 req/s): 100.3 ms vs 12.6 ms; KV max (32 vs 12 req/s): 32.2 % vs 100 %; preemptions (as plotted): 0 vs 152". A banner "same symptom (TTFT explodes), opposite fixes".

## lab-7-1-01 · What you will build
Point: a queue by hand, then a real server, a load generator that does not wait, a knee, and three broken measurements.
A left-to-right pipeline of six boxes: **1 Queue by hand** (open vs closed loop; `queue-sim.csv`) -> **2 `vllm serve` on 127.0.0.1** (API tour and raw SSE; `server-startup.csv`, `sse-events.csv`) -> **3 Load generator** (asyncio + httpx, Poisson arrivals; `sweep-main.csv`, `requests-raw.csv`) -> **4 /metrics poller** (running, waiting, KV cache, `/health`; `metrics-timeseries.csv`, `health-during-load.csv`) -> **5 Other limits** (128 MiB cache `sweep-small-cache.csv`; SIGTERM test `graceful-restart.csv`; tensor parallelism "not run here" `tp-arithmetic.csv`) -> **6 Failure playground** (9a closed loop as a rate, 9b the mean, 9c past the knee; `closed-vs-open.csv`, `tail.csv`, `overload-slices.csv`, `duration-vs-percentile.csv`).
Under boxes 2 to 4 a small sketch: notebook (client + poller) -> HTTP / SSE -> `vllm serve` (loopback only, "started and stopped by the notebook") -> GPU. A strip along the bottom: "Versions tested: vLLM 0.34.0, PyTorch 2.14.0+cu130, RTX 3060".
