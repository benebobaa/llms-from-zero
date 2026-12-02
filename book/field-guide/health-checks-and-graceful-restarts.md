# Health checks and graceful restarts

## What and why

`/health` says the process answers, not that users are served, and a restart that does not drain cuts every stream in flight. A real health signal is a **service-level indicator**: p99 TTFT, the waiting queue or the error rate, compared with a threshold. Read them from `/metrics`, the server's own numbers in **Prometheus** text, a plain-text format a monitoring system collects. A restart starts with `SIGTERM`, the signal that asks a process to stop. By default (`--shutdown-timeout 0`) vLLM stops the tokens at once and the open streams either close with an abort or hang open until the client gives up; with `--shutdown-timeout` greater than 0 it waits for them to finish. With two or more replicas, take one out of rotation, `SIGTERM` it, wait for exit, start it, wait for `/health`, and put it back.

## Diagram

{{diagram ../../vol-7/diagrams/ch-7-1-06.jsx | A dashboard sketched from real numbers: running requests, waiting requests and KV cache usage against time for the default-cache server at 32 requests/s, and the same three for the small-cache server at 12 requests/s}}

## Minimal example

From `sigterm_test` in `notebooks/src/lab-7-1-serve.py`: start four 400-token streams, then stop the server.

```python
os.kill(srv.proc.pid, signal.SIGTERM)   # one second after the streams start
# default (--shutdown-timeout 0):    streams cut at 84-86 of 400; first run closed with
#                                    finish_reason "abort", 3 of 3 repeats hung open
# --shutdown-timeout 60:             streams finish, 400 of 400, finish_reason "length"
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `675` of `675` | `/health` polls that returned `200` during the sweep, even at 32 requests/s with `294` requests waiting | Ch 7.1, `data/lab-7-1-serve/health-during-load.csv` |
| `84` to `86` of `400` | tokens received before the default restart stopped tokens at `SIGTERM` (median `+0.001 s`, range `−0.001` to `+0.002 s`; first run closed with `finish_reason: "abort"`, while all 3 repeats hung open until the client disconnected, then exited in `0.30` to `0.32 s`) | Ch 7.1, `data/lab-7-1-serve/graceful-restart.csv`, `reruns/restart-repeat.csv` |
| `3.52 s` / `6.19 s` | median last stream ended (`3.51` to `3.52 s`) / process exited (`6.19` to `6.23 s`) after `SIGTERM` with `--shutdown-timeout 60` (3 repeats; first run `3.51 s` / `6.32 s`) | Ch 7.1, `data/lab-7-1-serve/reruns/restart-repeat.csv` |
| `500` | status of a new completion during the drain, while `/health` still said `200` | Ch 7.1, `data/lab-7-1-serve/graceful-restart.csv` |
| `33.6 s` | start-up until ready: about half a minute without service | Ch 7.1, `data/lab-7-1-serve/server-startup.csv` |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| The load balancer calls the server fine at p99 TTFT `15.5 s` | `/health` only answers "is the process alive" | Alert on p99 TTFT, the waiting queue and the error rate from `/metrics` |
| Streams stop at `84` to `86` of `400` tokens and the client reports success, or never ends | A server that closes an aborted stream still ends it with `data: [DONE]`; if the shutdown race hits instead, the stream hangs silently | Check `finish_reason` and the token count, set a read timeout, and set `--shutdown-timeout` above your longest answer |
| During a drain `/health` returns `200` but new requests get `500` | The server finishes old work and refuses new work, yet still answers `/health` | Take the replica out of rotation before `SIGTERM`; do not route on `/health` |

## Related

- [Alerts that matter](alerts-that-matter.html)
- [The knee: latency against request rate](the-knee-latency-against-request-rate.html)
- [The serving API and streaming](the-serving-api-and-streaming.html)
- [Ch 7.1 · Serving a Real Model](../vol-7/ch-7-1.html)
- [Lab 7.1](../vol-7/lab-7-1.html)
