# Alerts that matter

## What and why

An alert should fire on what the user feels, with a second one for what warns you earlier, and the thresholds come from your own measurements. The user-facing signal is **p95** TTFT (the value 95 % of requests stay under). The leading signal is `vllm:num_requests_waiting`: the engine stopped admitting, so a queue is forming. It leads on open traffic (Ch 7.1: `0` at 20 requests/s, `62` at 22). A closed-loop test of at most 64 users, like Lab 6.2's, never fills the batch, so it would read `0` throughout. **Prometheus**, a monitoring system, collects the server's `/metrics` text, and a p95 comes from a **histogram** (counts per latency bucket) with `histogram_quantile`. An **SLO** (service-level objective) is the target the alert guards, such as "first token within 1 s for 95 % of requests".

## Diagram

{{diagram ../../vol-7/diagrams/ch-7-3-08.jsx | Measured: time to first token (p95) and share of cache used against the number of users, with a 1 s threshold}}

## Minimal example

A starting set of rules from Ch 7.3, each to be tuned to your SLO:

```text
user-facing:  p95 of vllm:time_to_first_token_seconds over 5 min  > 1 s
leading:      vllm:num_requests_waiting                           > 0 for 2 min
memory:       vllm:kv_cache_usage_perc                            > 0.9 for 5 min
trouble:      vllm:num_preemptions_total per second               > 0
errors:       share of 5xx responses over 5 min                   > 1 %
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `993.4 ms` / `1,769.6 ms` | p95 TTFT at `32` and `64` users: the `1 s` alert is silent, then fires | Ch 7.3, `data/lab-7-3-evals/serving-alerts.csv` |
| `270.6 ms` | p95 TTFT at `8` users, already over `5 × 38.7 ms`: that alert fires from `8` users on | Ch 7.3, `data/lab-7-3-evals/serving-alerts.csv` |
| `20.8 %` | requests over `1 s` at 64 users | Ch 7.3, `data/lab-7-3-evals/serving-alerts.csv` |
| `17.2 %` | most cache used in the test (a fraction, `0.172`, in the CSV) | Ch 7.3, `data/lab-7-3-evals/serving-alerts.csv` |
| `11.62` | requests of `16,384` tokens that fit in the `190,464`-token cache | Ch 7.3 |
| `0` vs `62` | requests waiting at 20 and at 22 requests/s | Ch 7.1, `data/lab-7-1-serve/sweep-main.csv` |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Silent at `32` users while one request in twenty is as slow as the policy allows (`993.4 ms`) | The p95 threshold sits just above the measured value | Add the waiting-queue alert for open traffic (`0` at 20 requests/s, `62` at 22). Lab 6.2's closed loop never queues, so there only a tighter latency threshold would have fired earlier |
| The alert is on all day | "5 × idle" fires from `8` users on: it measures that load exists, not trouble | Tie the threshold to what the user feels, such as p95 above `1 s` |
| The memory alert never fires: cache at most `17.2 %` | Short prompts never fill the cache in this workload | Keep it for long prompts (`11.62` requests of `16,384` tokens fill the cache) |

## Related

- [The knee: latency against request rate](the-knee-latency-against-request-rate.html)
- [Health checks and graceful restarts](health-checks-and-graceful-restarts.html)
- [TTFT and TPOT](ttft-and-tpot.html)
- [Ch 7.3 · Observability and Model Evals](../vol-7/ch-7-3.html)
- [Lab 7.3](../vol-7/lab-7-3.html)
