# Capacity and cost per token

## What and why

The cost of a million tokens is the hourly price of the machine divided by the tokens it produces in an hour. The tokens per second come from a measurement: the capacity, which is the request rate a server sustains while meeting a latency target. The hourly price is either assumed (a card you own: its price spread over its life, plus electricity), or quoted from a cloud provider. A card costs the same every hour, so the cost per token depends on how much of the capacity your traffic actually fills.

## Diagram

{{diagram ../../vol-7/diagrams/ch-7-2-04.jsx | the cost formula: hourly price over tokens per second, each input labelled measured, assumed or quoted}}

## Minimal example

The owned RTX 3060 at its capacity for a p95 time to first token of 200 ms, with the chapter's assumed $300 card over 3 years and $0.10 per kWh:

```text
H    = 300 / (3 × 8,760 h) + 0.10 $/kWh × 0.1620 kW = 0.0114 + 0.0162 = $0.0276 per hour
T    = 2,239.6 output tokens per second (18 requests per second, measured)
cost = 0.0276 / (3,600 × 2,239.6) × 1,000,000 = $0.0034 per million tokens
```

Serve a tenth of that load and the same hour costs about 9 times more per token.

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| 18 requests/s (2,239.6 tokens/s) | capacity at p95 TTFT 200 ms | Ch 7.2, `data/lab-7-1-serve/sweep-main.csv` |
| 20.6 W / 162.0 W | board power with the model loaded and idle, and at that capacity | Ch 7.2, `data/lab-7-2-cost/` |
| $0.0034 → $0.0305 → $0.2214 | owned card per million tokens at 100 %, 10 % and 1 % utilisation | Ch 7.2, `data/lab-7-2-cost/cost-per-mtok.csv` |
| 0.0181 kWh | electricity per million output tokens at the sweep's top | Ch 7.2 |
| 0.124 ms / 0.262 ms / 0.439 ms | GPU time of an input token, and of an output token at a context of 192 and 1,088 tokens | Ch 7.2 |
| 10.58 ms | one output token for a user alone, with no batch to share the weight read | Ch 7.2 |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| The invoice is 2.8 times the planned cost ($0.0088 against $0.0031 per million) | the plan used the capacity as `T`; real traffic filled 31.5 % of it on average | price at the utilisation you expect, and count idle hours |
| A customer with long prompts gets 4.86 requests/s against a plan of 20.79 | the plan ignored prefill: 69 % of a 1,024 / 128 request's GPU time is the prompt | plan with the customer's real input and output lengths |
| Five of seven request shapes lose money under one price per request | requests of different shapes cost very different GPU time | price per token (input and output separately), or per request only within one shape |

## Related

- [The knee: latency against request rate](the-knee-latency-against-request-rate.html)
- [Prefill and decode](prefill-and-decode.html)
- [Batching and continuous batching](batching-and-continuous-batching.html)
- [Ch 7.2 · Capacity and Cost per Token](../vol-7/ch-7-2.html)
- [Lab 7.2](../vol-7/lab-7-2.html)
