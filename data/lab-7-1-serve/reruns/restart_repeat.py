"""GPU rerun of Lab 7.1 section 6e SIGTERM restart test: 3 repeats each for default and --shutdown-timeout 60.

Reuses start_server(), stop_server(), make_prompt(), run_async(), and the fixed concurrent-task
sigterm_test design from notebooks/src/lab-7-1-serve.py (watching streams, probes at +0.3 s and
+1.0 s, and process exit in separate tasks).

Adds live per-stream recording and a 25 s safety cutoff (90 s for --shutdown-timeout 60) because
under vLLM 0.34.0's default --shutdown-timeout 0, APIServer can SIGKILL EngineCore before
EngineCore emits abort outputs and cancel AsyncLLM.output_handler with CancelledError (which
output_handler's `except Exception:` does not catch), leaving open SSE streams silent and
uvicorn stuck at 'Waiting for connections to close.' until the client disconnects.

Writes restart-repeat.csv in LAB_OUT_DIR (or the script's directory by default).

Run on the ai VM with the Lab 6.2/7.1 vLLM venv:
    LAB_OUT_DIR=. /home/book/work/lfs62/vllm-venv/bin/python -u restart_repeat.py > restart_repeat-output.txt
"""
import asyncio
import csv
import importlib.metadata
import json
import os
import pathlib
import platform
import re
import signal
import statistics
import subprocess
import time

import httpx


def find_source():
    here = pathlib.Path(__file__).resolve()
    for cand in (
        here.parents[3] / "notebooks/src/lab-7-1-serve.py" if len(here.parents) > 3 else pathlib.Path("__none__"),
        here.parent / "lab-7-1-serve.py",
        pathlib.Path("notebooks/src/lab-7-1-serve.py"),
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError("lab-7-1-serve.py not found")


def load_lab_helpers(src_path):
    text = src_path.read_text(encoding="utf-8")
    cells = re.split(r"^# %%.*$", text, flags=re.M)
    ns = {"__file__": str(src_path)}
    for c in cells:
        if "MODEL_ID =" in c and "def save_csv" in c:
            exec(compile(c, str(src_path), "exec"), ns)
        elif "def start_server(" in c:
            exec(compile(c.split("\nstartup_rows = []")[0], str(src_path), "exec"), ns)
        elif "def make_prompt(" in c:
            exec(compile(c.split("\nif srv:")[0], str(src_path), "exec"), ns)
    return ns


SRC = find_source()
ns = load_lab_helpers(SRC)
assert ns["HAVE_VLLM"], "NVIDIA GPU and vLLM required"

BASE = ns["BASE"]
SERVED = ns["SERVED"]
make_prompt = ns["make_prompt"]
run_async = ns["run_async"]

out_base = pathlib.Path(os.environ.get("LAB_OUT_DIR", str(pathlib.Path(__file__).resolve().parent)))
out_base.mkdir(parents=True, exist_ok=True)


async def stream_tracked(client, prompt, n_out, t_sched, t0_run, rec):
    """Same request and SSE parsing as stream_request() in lab-7-1-serve.py, writing into `rec` live
    so partial state is preserved if a stream hangs and must be cancelled."""
    body = {"model": SERVED, "prompt": prompt, "max_tokens": n_out, "temperature": 0, "ignore_eos": True, "stream": True}
    stamps, last = [], ""
    try:
        async with client.stream("POST", f"{BASE}/v1/completions", json=body) as r:
            rec["status"] = r.status_code
            if r.status_code != 200:
                rec["error"] = (await r.aread()).decode(errors="replace")[:300]
            else:
                async for line in r.aiter_lines():
                    if line.startswith("data:"):
                        if "[DONE]" in line:
                            rec["complete"] = True
                            rec["done_marker_t"] = time.perf_counter()
                        else:
                            now = time.perf_counter()
                            stamps.append(now)
                            last = line
                            rec["chunks"] = len(stamps)
                            rec["last_token_t"] = now
    except asyncio.CancelledError:
        rec["hung"] = True
        raise
    except Exception as e:
        rec["error"] = repr(e)[:200]
    finally:
        rec["ended_t"] = time.perf_counter()
        if last:
            try:
                rec["finish_reason"] = json.loads(last[5:])["choices"][0].get("finish_reason") or ""
            except Exception:
                pass


async def sigterm_test_monitored(srv, n_streams=4, n_out=400, wait_before=1.0, cutoff_s=25.0):
    """Concurrent-task sigterm_test matching notebooks/src/lab-7-1-serve.py, with a safety cutoff
    if streams hang open after SIGTERM."""
    ev, t_exit_box = [], {}
    recs = [
        {"status": None, "error": "", "complete": False, "finish_reason": "", "chunks": 0,
         "last_token_t": None, "done_marker_t": None, "ended_t": None, "hung": False}
        for _ in range(n_streams)
    ]
    hung_streams = False
    hung_exit = False
    t_exit_after_close = None

    async with httpx.AsyncClient(timeout=None, limits=httpx.Limits(max_connections=None)) as client:
        t0 = time.perf_counter()
        streams = [
            asyncio.create_task(stream_tracked(client, make_prompt(5000 + i, 64), n_out, time.perf_counter(), t0, recs[i]))
            for i in range(n_streams)
        ]
        await asyncio.sleep(wait_before)
        t_term = time.perf_counter()
        os.kill(srv.proc.pid, signal.SIGTERM)
        ev.append(("SIGTERM sent", 0.0))

        async def watch_exit():
            while srv.proc.poll() is None and time.perf_counter() - t_term < cutoff_s:
                await asyncio.sleep(0.02)
            t_exit_box["t"] = time.perf_counter() - t_term
            t_exit_box["code"] = srv.proc.poll()

        async def probe():
            for delay in (0.3, 1.0):
                await asyncio.sleep(max(0.0, t_term + delay - time.perf_counter()))
                for what, fn in (
                    ("GET /health", lambda: client.get(f"{BASE}/health", timeout=3)),
                    ("new completion", lambda: client.post(f"{BASE}/v1/completions", timeout=5, json={
                        "model": SERVED, "prompt": "Hello", "max_tokens": 4})),
                ):
                    try:
                        r = await fn()
                        out = f"HTTP {r.status_code}"
                    except Exception as e:
                        out = type(e).__name__
                    ev.append((f"{what} at +{delay:.1f} s", out))

        exit_task = asyncio.create_task(watch_exit())
        probe_task = asyncio.create_task(probe())
        streams_task = asyncio.gather(*streams)

        try:
            await asyncio.wait_for(streams_task, timeout=cutoff_s)
        except asyncio.TimeoutError:
            hung_streams = True
            for s in streams:
                if not s.done():
                    s.cancel()
            await asyncio.gather(*streams, return_exceptions=True)

        await probe_task
        await exit_task

    # After httpx.AsyncClient closes all connections: if the server was waiting on client connections, see when it exits
    t_client_closed = time.perf_counter()
    if t_exit_box.get("code") is None:
        hung_exit = True
        while srv.proc.poll() is None and time.perf_counter() - t_client_closed < 15.0:
            await asyncio.sleep(0.02)
        if srv.proc.poll() is not None:
            t_exit_after_close = time.perf_counter() - t_client_closed

    last_tok_ts = [r["last_token_t"] for r in recs if r["last_token_t"] is not None]
    t_last_token = (max(last_tok_ts) - t_term) if last_tok_ts else float("nan")
    t_streams_closed = (max(r["ended_t"] for r in recs) - t_term) if not hung_streams else float("nan")
    t_exit = t_exit_box["t"] if not hung_exit else float("nan")
    code = srv.proc.poll()
    return {
        "recs": recs,
        "ev": ev,
        "t_last_token": t_last_token,
        "t_streams_closed": t_streams_closed,
        "t_exit": t_exit,
        "t_exit_after_close": t_exit_after_close,
        "hung_streams": hung_streams,
        "hung_exit": hung_exit,
        "exit_code": code,
        "cutoff_s": cutoff_s,
    }


driver = subprocess.run(
    ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
    capture_output=True, text=True, check=True,
).stdout.strip()
print(
    f"Python {platform.python_version()} | vLLM {ns['VLLM_VERSION']} | httpx {importlib.metadata.version('httpx')} "
    f"| GPU: {ns['MACHINE']} | driver {driver}",
    flush=True,
)

REPEATS = 3
CONFIGS = (
    ("default", [], 25.0),
    ("--shutdown-timeout 60", ["--shutdown-timeout", "60"], 90.0),
)

rows = []
for rep in range(1, REPEATS + 1):
    for label, extra, cutoff in CONFIGS:
        slug = "default" if not extra else "timeout60"
        print(f"\n=== repeat {rep}/{REPEATS} | server: {label} ===", flush=True)
        srv_r = None
        try:
            srv_r = ns["start_server"](f"restart-{slug}-r{rep}", extra=extra)
            out = run_async(sigterm_test_monitored(srv_r, cutoff_s=cutoff))
            ev_map = {w: o for w, o in out["ev"]}
            for what, val in out["ev"]:
                print(f"  {what:28s} {val}", flush=True)
            for i, r in enumerate(out["recs"]):
                print(
                    f"  stream {i}: {r['chunks']} of 400 tokens, [DONE] seen: {r['complete']}, "
                    f"finish_reason: {r['finish_reason'] or '-'}, hung: {r['hung']}, error: {r['error'] or '-'}",
                    flush=True,
                )
            sc_str = f"{out['t_streams_closed']:.3f} s" if not out["hung_streams"] else f"HUNG >{cutoff:.0f} s"
            if not out["hung_exit"]:
                pe_str = f"{out['t_exit']:.3f} s"
            elif out["t_exit_after_close"] is not None:
                pe_str = f"HUNG >{cutoff:.0f} s (exited {out['t_exit_after_close']:.3f} s after client closed)"
            else:
                pe_str = f"HUNG >{cutoff:.0f} s (still alive 15 s after client closed)"
            print(
                f"  last token event: {out['t_last_token']:+.3f} s relative to SIGTERM | "
                f"streams closed: {sc_str} | process exited: {pe_str} | exit code {out['exit_code']}",
                flush=True,
            )
            # Print shutdown lines from server log
            log_lines = [ln for ln in srv_r.log().splitlines() if any(k in ln for k in ("[shutdown]", "Waiting for connections", "Shutting down", "Application shutdown"))]
            print("  server log shutdown lines:", flush=True)
            for ln in log_lines:
                print("    " + ln, flush=True)

            tokens = [r["chunks"] for r in out["recs"]]
            rows.append({
                "server": label,
                "repeat": rep,
                "outcome": "hung_until_client_close" if (out["hung_streams"] or out["hung_exit"]) else "clean_exit",
                "tokens_min": min(tokens),
                "tokens_max": max(tokens),
                "tokens_each": "/".join(str(x) for x in tokens),
                "done_markers_seen": sum(1 for r in out["recs"] if r["complete"]),
                "finish_reasons": "/".join(sorted({r["finish_reason"] or "-" for r in out["recs"]})),
                "errors": "/".join(sorted({r["error"] for r in out["recs"] if r["error"]})) or "",
                "health_0_3s": ev_map.get("GET /health at +0.3 s", ""),
                "new_completion_0_3s": ev_map.get("new completion at +0.3 s", ""),
                "health_1_0s": ev_map.get("GET /health at +1.0 s", ""),
                "new_completion_1_0s": ev_map.get("new completion at +1.0 s", ""),
                "last_token_s": round(out["t_last_token"], 3),
                "streams_closed_s": "" if out["hung_streams"] else round(out["t_streams_closed"], 3),
                "process_exit_s": "" if out["hung_exit"] else round(out["t_exit"], 3),
                "exit_after_client_close_s": "" if out["t_exit_after_close"] is None else round(out["t_exit_after_close"], 3),
                "exit_code": out["exit_code"],
            })
        finally:
            if srv_r is not None:
                ns["stop_server"](srv_r)

rows.sort(key=lambda r: (0 if r["server"] == "default" else 1, r["repeat"]))
csv_path = out_base / "restart-repeat.csv"
with csv_path.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
print(f"\nsaved {csv_path} ({len(rows)} rows)", flush=True)

print("\n=== Summary across 3 repeats ===", flush=True)
for label, _, _ in CONFIGS:
    sub = [r for r in rows if r["server"] == label]
    lt = [r["last_token_s"] for r in sub]
    sc = [r["streams_closed_s"] for r in sub if r["streams_closed_s"] != ""]
    pe = [r["process_exit_s"] for r in sub if r["process_exit_s"] != ""]
    ac = [r["exit_after_client_close_s"] for r in sub if r["exit_after_client_close_s"] != ""]
    tok_lo = min(r["tokens_min"] for r in sub)
    tok_hi = max(r["tokens_max"] for r in sub)
    outcomes = [r["outcome"] for r in sub]
    print(
        f"  {label:22s} | outcomes: {outcomes} | tokens: {tok_lo}..{tok_hi} "
        f"| last_token_s: med {statistics.median(lt):+.3f} ({min(lt):+.3f}..{max(lt):+.3f})"
        + (f" | streams_closed_s: med {statistics.median(sc):.3f} ({min(sc):.3f}..{max(sc):.3f})" if sc else " | streams_closed_s: none closed cleanly")
        + (f" | process_exit_s: med {statistics.median(pe):.3f} ({min(pe):.3f}..{max(pe):.3f})" if pe else f" | process_exit_s: hung (exited {min(ac):.3f}..{max(ac):.3f} s after client closed)"),
        flush=True,
    )
print("vLLM servers still running:", [s.name for s in ns["RUNNING"]], flush=True)
