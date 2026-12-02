"""GPU rerun of Lab 7.1 section 4 (the API tour) against a fresh vLLM server.

Reuses the exact server startup and section 4 API-tour code from notebooks/src/lab-7-1-serve.py,
writing data/lab-7-1-serve/api-tour.csv (or ./api-tour.csv when LAB_OUT_DIR is set).

Run on the ai VM with the Lab 6.2/7.1 vLLM venv:
    LAB_OUT_DIR=. /home/book/work/lfs62/vllm-venv/bin/python api_tour.py > api_tour-output.txt
"""
import importlib.metadata
import json
import os
import pathlib
import platform
import re
import subprocess
import sys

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
    """Execute the setup and helper definitions of notebooks/src/lab-7-1-serve.py without running its cells."""
    text = src_path.read_text(encoding="utf-8")
    cells = re.split(r"^# %%.*$", text, flags=re.M)
    ns = {"__file__": str(src_path)}
    # Cell 1 (imports, constants, save_csv, out_dir, MACHINE)
    for c in cells:
        if "MODEL_ID =" in c and "def save_csv" in c:
            exec(compile(c, str(src_path), "exec"), ns)
        elif "def start_server(" in c:
            # Take definitions up to `startup_rows = []`
            exec(compile(c.split("\nstartup_rows = []")[0], str(src_path), "exec"), ns)
        elif "def errmsg(r):" in c:
            exec(compile(c.split("\nif srv:")[0], str(src_path), "exec"), ns)
            ns["_api_tour_body"] = "if srv:" + c.split("\nif srv:", 1)[1]
    return ns


SRC = find_source()
ns = load_lab_helpers(SRC)
assert ns["HAVE_VLLM"], "NVIDIA GPU and vLLM required"

driver = subprocess.run(
    ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
    capture_output=True, text=True, check=True,
).stdout.strip()
print(
    f"Python {platform.python_version()} | vLLM {ns['VLLM_VERSION']} | httpx {importlib.metadata.version('httpx')} "
    f"| GPU: {ns['MACHINE']} | driver {driver}"
)

srv = None
try:
    srv = ns["start_server"]("api-tour")
    ns["srv"] = srv
    facts = ns["startup_facts"](srv)
    print("\nstartup_facts:")
    for r in facts:
        print(f"  {r['key']:24s} {r['value']}")
    print("\n--- Section 4 API tour ---")
    exec(compile(ns["_api_tour_body"], str(SRC), "exec"), ns)
finally:
    if srv is not None:
        ns["stop_server"](srv)
    print("vLLM servers still running:", [s.name for s in ns["RUNNING"]])
