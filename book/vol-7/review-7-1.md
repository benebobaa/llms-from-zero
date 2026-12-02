# Review 7.1 · Serving a Real Model

Answer in writing, in your own words. Hints are below each question; answers are in the Instructor Companion, not here. Questions marked **(lab)** need your Lab 7.1 notebook.

## Questions

**1. Concept.** A server's answer to `"stream": true` is HTTP 200 followed by a series of lines. Describe what is in the stream, how a client turns its timestamps into TTFT, ITL and TPOT, and why a client that checks only for the final `data: [DONE]` can be fooled.

> Hint: what does the last event before `[DONE]` carry, and what did the lab's `finish_reason` say for a stream cut by `SIGTERM`?

**2. Concept.** Explain in your own words why a test with a fixed number of workers, each waiting for its answer before sending the next request, cannot find the knee of a server, and what an open-loop test does differently. Use the one-server queue of section 2.

> Hint: in the queue by hand, how many requests can a closed loop of 16 users ever have in the system, and what was its throughput at 1, 16 and 64 users?

**3. Trace.** A server can do at most 19 requests per second of the lab's workload (128 tokens in, 128 out), and requests arrive at random at 24 per second for 60 seconds. How many requests arrive, how many can the server finish in those 60 seconds, and how large is the backlog when the arrivals stop? How long does it take to empty at the same service rate? Then say why the TTFT of the last request that arrived is much larger than that of the first.

> Hint: arrivals minus finishes, divided by the service rate. Compare with the 60-second run of Failure playground 9c (drain and maximum queue), but expect the two not to match, for two reasons. Arrivals minus finishes counts every request in the system, the running ones (up to 256) as well as the waiting ones, while the lab's maximum queue counts only the waiting ones. And the lab's server did more than the 19 of the question: that run averaged 20.51 requests per second.

**4. Read this diagram.** In the chart of TTFT and ITL percentiles against the offered rate, find the knee by the lab's definition (p99 TTFT at most 1,000 ms and p99 ITL at most 150 ms). Which of the two curves, TTFT or ITL, stops growing above the knee, and what in the server explains that? What do the throughput numbers do above the knee?

> Hint: what limits how many requests run at once, and what has no such limit?

**5. Debug (lab).** The first dashboard of a new service turns red when the mean TTFT exceeds 1,500 ms or the mean ITL exceeds 100 ms. Your sweep shows it green at two rates above the knee. Find them in `tail.csv`, say what the median, the mean and the p99 TTFT were there, and propose two alerts that would have fired. For each, say which line of `/metrics` or which percentile it reads.

> Hint: `vllm:num_requests_waiting` was zero up to the knee. What does it say at the rates above?

**6. Debug (lab).** Two servers show the same symptom, a p99 TTFT of tens of seconds. Using `sweep-main.csv` and `sweep-small-cache.csv`, say how you would tell a compute-limited server from a cache-limited one from four columns, and give one fix for each.

> Hint: compare ITL p50, the maximum KV cache usage, the number of running requests and the preemptions at one rate above each server's knee.

**7. Debug (lab).** `/health` returned 200 in every one of the lab's polls, including at a rate where the p99 TTFT was 15 seconds. Then, during a drain with `--shutdown-timeout 60`, it still returned 200 while new requests got a 500. What does `/health` actually tell you? Name two signals you would route and alert on instead, and say where they come from.

> Hint: look at `health-during-load.csv` next to the p99 TTFT column, and at `graceful-restart.csv`.

**8. Design.** You run one replica of this model and a product manager wants "p99 time to first token under one second at 15 requests per second, 128 tokens in and out". Using your own sweep, say whether it is met, how much headroom there is before the knee, what you would change in the test to be sure it also holds for bursts, and what you would measure to prove it holds in production. Then say what you would do to restart the replica without cutting off anybody.

> Hint: compare 15 requests per second with the knee and with the throughput of the sweep (a 30-second whole-run average, so a lower bound on what the server can do). A Poisson process sometimes sends far more than its mean in one second. Which `--shutdown-timeout` is long enough?

## Checkable lab outputs

Compare these with your notebook before you move on (the timings depend on your GPU and CPU; the arithmetic and the shapes do not):

- the queue by hand: open loop at 2 requests per second, mean about `0.125` s and p99 about `0.58` s; closed loop at any number of users, throughput `10.00` requests per second
- vLLM 0.34.0 on the RTX 3060 at `--gpu-memory-utilization 0.80 --max-model-len 4096`: a KV cache of `190,464` tokens (`2,976` blocks of 64); the same words cost `5` prompt tokens as a completion and `34` as a chat message; a 16-token completion stream is `34` lines (`16` events and `[DONE]`)
- the sweep: p99 TTFT about `67` ms at 2 requests per second, about `350` ms at 20, about `3,020` ms at 22; throughput about `19` requests per second (`2,470` tokens per second) at the top; running requests stop at `256`; the KV cache stays under `0.33`
- the 128 MiB cache holds `4,672` tokens; its throughput stops near `9.6` to `9.9` requests per second with ITL p50 about `12.6` ms
- `/health` answered 200 in `675` of `675` polls; with the default setting `SIGTERM` stops tokens immediately (median `+0.001` s, `84` to `86` of 400 tokens: either closing with `finish_reason: abort` as in the first run, or hanging open until the client disconnects as in all three repeats, then exiting in `0.30` to `0.32` s), with `--shutdown-timeout 60` all four finish (median `3.52` s; process exit `6.19` s)
