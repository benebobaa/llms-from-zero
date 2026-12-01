# Load testing: open and closed loops

## What and why

Only an open-loop test, whose arrivals follow a clock, can overload a server; a closed loop never does. A **closed loop** uses a fixed number of workers, and each one waits for its answer before it sends the next request. Real users do not wait for each other, so an **open loop** draws every arrival time in advance and sends each request on time, whatever the server is doing. The arrivals are a **Poisson process**: random gaps with a chosen mean rate. A closed loop reports a capacity and a polite latency. It cannot show a queue growing without limit. A **p99** is the value that 99 % of requests stay under.

## Diagram

{{diagram ../../vol-7/diagrams/ch-7-1-04.jsx | The two ways to test: an open loop sends on a clock and the queue can grow without limit; a closed loop sends when the last answer returns}}

## Minimal example

From `load_run` in `notebooks/src/lab-7-1-serve.py`:

```python
t = 0.0
while True:
    t += rng.expovariate(load)        # exponential gaps = Poisson arrivals
    if t >= duration: break
    arrivals.append(t)
for a in arrivals:                     # one task per request, at its time
    await asyncio.sleep(max(0.0, t0 + a - time.perf_counter()))
    tasks.append(asyncio.create_task(stream_request(client, prompt, n_out, t0 + a, t0)))
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `0.125 s` / `0.577 s` | mean and p99 latency of the toy queue (one server, 10 requests/s at most) at 2 requests/s, open loop; a simulation | Ch 7.1, `data/lab-7-1-serve/queue-sim.csv` |
| `2.021 s` / `8.433 s` | the same at 9.5 requests/s | Ch 7.1, `data/lab-7-1-serve/queue-sim.csv` |
| `155.4 s` | mean wait of the last `2,000` of `20,000` requests at 11 requests/s: no steady state | Ch 7.1 |
| `10.00 requests/s` | closed-loop throughput at `1`, `16` and `64` users, whatever the users | Ch 7.1, `data/lab-7-1-serve/queue-sim.csv` |
| `25.01` vs `18.65` requests/s | closed loop of `256` workers vs an open loop offered `25.0` on the real server | Ch 7.1, `data/lab-7-1-serve/closed-vs-open.csv` |
| `3,189.3 ms` | median TTFT of that open loop; the closed loop reported a p99 of `1,364.1 ms` | Ch 7.1, `data/lab-7-1-serve/closed-vs-open.csv` |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| "Tested 25.01 requests/s, p99 TTFT `1,364.1 ms`", yet the same rate open loop gives p99 `6,704.3 ms` | A closed loop of `C` workers reports what it achieved, not a load it offered | Test open loop at the expected arrival rate and report that rate |
| Latencies look healthy while the server is slow | The client limits connections (`httpx` allows `100` by default), so a slow server throttles the generator | Set `max_connections=None`; start latency at the scheduled arrival and record the lag |
| A p99 that is almost the maximum: `67.2 ms` against `67.9 ms` | Too few requests behind the percentile: `53` at 2 requests/s in `30` s | Run longer or at a higher rate, and print the request count |

## Related

- [The knee: latency against request rate](the-knee-latency-against-request-rate.html)
- [The serving API and streaming](the-serving-api-and-streaming.html)
- [Batching and continuous batching](batching-and-continuous-batching.html)
- [Ch 7.1 · Serving a Real Model](../vol-7/ch-7-1.html)
- [Lab 7.1](../vol-7/lab-7-1.html)
