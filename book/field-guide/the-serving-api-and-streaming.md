# The serving API and streaming

## What and why

A served model is one HTTP `POST` with a JSON body, and with `"stream": true` the answer comes back one token at a time. The server speaks the OpenAI API, so any client works after you change its base URL. Streaming uses **SSE** (server-sent events): plain text where each event is a line `data: {json}` followed by a blank line, ending with `data: [DONE]`. Timestamps on those events give three latencies. **TTFT** (time to first token) is the wait for the first event. **ITL** (inter-token latency) is the gap between two events. **TPOT** (time per output token) is one request's mean ITL.

## Diagram

{{diagram ../../vol-7/diagrams/ch-7-1-03.jsx | The stream in time: the request leaves at 0, the first event arrives after TTFT, every later event one ITL after the last, and the final event carries the finish reason}}

## Minimal example

Simplified from `stream_request` in `notebooks/src/lab-7-1-serve.py`:

```python
body = {"model": "qwen", "prompt": "The capital of France is",
        "max_tokens": 12, "temperature": 0, "stream": True}
# every event:  data: {"choices": [{"text": " Paris", ...}]}   then a blank line
# last line:    data: [DONE]
ttft_ms = (stamps[0] - t_sched) * 1e3
itl_ms = [(b - a) * 1e3 for a, b in zip(stamps, stamps[1:])]
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `27.0 ms` | TTFT of the 16-token completion stream | Ch 7.1, `data/lab-7-1-serve/sse-events.csv` |
| `10.4 ms` | mean ITL over the 15 gaps, `(183.5 − 27.0) ÷ 15` | Ch 7.1 |
| `34` lines | the whole stream: `16` events plus `[DONE]` | Ch 7.1, Lab 7.1 |
| `5` vs `34` | prompt tokens for the same words as a completion and as a chat message (the template adds `29`) | Ch 7.1, `data/lab-7-1-serve/api-tour.csv` |
| `4096` | `max_model_len` in the lab: the most a prompt plus its answer may use | Ch 7.1, `data/lab-7-1-serve/api-tour.csv` |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| A cut stream looks successful or hangs: `84` to `86` of `400` tokens after a `SIGTERM`; in the first run `[DONE]` arrives with `finish_reason: "abort"`, in all `3` repeats the stream stays open with no `[DONE]` | A server that closes an aborted stream still ends it with `data: [DONE]`; if the shutdown race hits instead, the stream hangs silently | Read `finish_reason` (`abort` against `length`), compare tokens received with tokens asked for, and set a read timeout |
| `400` "maximum context length is 4096 tokens" for a `5000`-token prompt | The prompt exceeds `--max-model-len`; the server refuses it before any GPU work | Shorten the prompt. Do not retry a `4xx`: it is the caller's mistake |
| Token counts disagree with the bill: `34` prompt tokens, not `5` | The chat template adds role markers and a default system message; events are not tokens in general | Count tokens from the `usage` record, and log it |

## Related

- [TTFT and TPOT](ttft-and-tpot.html)
- [Prefill and decode](prefill-and-decode.html)
- [Load testing: open and closed loops](load-testing-open-and-closed-loops.html)
- [Ch 7.1 · Serving a Real Model](../vol-7/ch-7-1.html)
- [Lab 7.1](../vol-7/lab-7-1.html)
