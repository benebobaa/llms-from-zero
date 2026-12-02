#!/usr/bin/env python3
"""Regenerate sibling .props.json files for all data-driven book diagrams.

Pure Python (stdlib only). Run from the repository root:
    python3 data/make-props.py
"""
from __future__ import annotations
from decimal import Decimal, ROUND_HALF_EVEN

import csv
import json
import math
import statistics
from decimal import Decimal, ROUND_HALF_DOWN, ROUND_HALF_EVEN, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
BOOK_DIR = ROOT / "book"


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def build_ch_0_1_05() -> Path:
    """Matrix multiply speed (GFLOP/s vs n) from Lab 0.1 measurements."""
    specs = [
        ("rtx3060-cuda-fp16", "lab-0-1/rtx3060-vm.csv", "cuda", "float16", "RTX 3060 float16"),
        ("rtx3060-cuda-fp32", "lab-0-1/rtx3060-vm.csv", "cuda", "float32", "RTX 3060 float32"),
        ("m1-mps-fp16",       "lab-0-1/apple-m1.csv",   "mps",  "float16", "M1 GPU float16"),
        ("m1-mps-fp32",       "lab-0-1/apple-m1.csv",   "mps",  "float32", "M1 GPU float32"),
        ("m1-cpu-fp32",       "lab-0-1/apple-m1.csv",   "cpu",  "float32", "M1 CPU float32"),
        ("rtx3060-cpu-fp32",  "lab-0-1/rtx3060-vm.csv", "cpu",  "float32", "VM CPU, 10 cores"),
    ]

    csv_cache: dict[str, list[dict[str, str]]] = {}
    for _, rel_path, _, _, _ in specs:
        if rel_path not in csv_cache:
            with (DATA_DIR / rel_path).open(encoding="utf-8", newline="") as f:
                csv_cache[rel_path] = list(csv.DictReader(f))

    series = []
    all_sizes: set[int] = set()
    for sid, rel_path, device, dtype, label in specs:
        pts = []
        for row in csv_cache[rel_path]:
            if row["device"] == device and row["dtype"] == dtype:
                n = int(row["n"])
                all_sizes.add(n)
                pts.append({
                    "n": n,
                    "ms": float(row["ms"]),
                    "gflops": float(row["gflops"]),
                })
        pts.sort(key=lambda p: p["n"])
        if not pts:
            raise ValueError(f"No rows for {sid} ({rel_path}, {device}, {dtype})")
        series.append({
            "id": sid,
            "label": label,
            "device": device,
            "dtype": dtype,
            "points": pts,
        })

    out = BOOK_DIR / "vol-0/diagrams/ch-0-1-05.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-0-1/apple-m1.csv", "data/lab-0-1/rtx3060-vm.csv"],
        "sizes": sorted(all_sizes),
        "series": series,
    })
    return out


def build_ch_1_1_04() -> Path:
    """20 students and Lab 1.1 learned decision-boundary weights (step 3000, lr=0.1)."""
    explorer_props = BOOK_DIR / "vol-1/explorers/neuron.props.json"
    src = json.loads(explorer_props.read_text(encoding="utf-8"))
    students = src["students"]

    # Learned weights after 3000 steps in Lab 1.1 (lr=0.1, start (0, 0, 0)), read from the saved
    # rerun (data/lab-1-1/reruns/summary.py) and rounded to the 3 decimals the checkpoint prints.
    with (DATA_DIR / "lab-1-1/summary.csv").open(encoding="utf-8", newline="") as f:
        row = next(r for r in csv.DictReader(f) if float(r["lr"]) == 0.1)
    weights = {"w1": round(float(row["w1"]), 3), "w2": round(float(row["w2"]), 3), "b": round(float(row["b"]), 3)}
    assert weights == {"w1": 1.116, "w2": 0.826, "b": -10.459}, weights

    out = BOOK_DIR / "vol-1/diagrams/ch-1-1-04.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["book/vol-1/explorers/neuron.props.json", "data/lab-1-1/summary.csv"],
        "weights": weights,
        "students": students,
    })
    return out


def build_ch_1_1_06() -> Path:
    """Loss curves for lr 0.05, 0.1, 0.7 from Lab 1.1."""
    csv_path = DATA_DIR / "lab-1-1/loss-curves.csv"
    by_lr: dict[str, list[dict[str, float | int]]] = {}
    with csv_path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            lr_key = row["lr"].strip()
            by_lr.setdefault(lr_key, []).append({
                "step": int(row["step"]),
                "loss": float(row["loss"]),
            })

    # lr 0.7 bounces up and down on every second step from about step 550 to step 935. loss-curves.csv
    # keeps only every 25th step after step 50, which would alias that bounce into a slow sawtooth, so
    # steps 0-950 come from the every-step rerun (data/lab-1-1/reruns/summary.py) and the rest from
    # loss-curves.csv. The two files agree wherever they overlap (checked below).
    dense_path = DATA_DIR / "lab-1-1/lr0.7-every-step.csv"
    with dense_path.open(encoding="utf-8", newline="") as f:
        dense = {int(r["step"]): float(r["loss"]) for r in csv.DictReader(f)}
    sparse = {p["step"]: p["loss"] for p in by_lr["0.7"]}
    assert all(abs(sparse[s] - dense[s]) < 1e-9 for s in sparse if s in dense)
    by_lr["0.7"] = [{"step": s, "loss": l} for s, l in dense.items()] + [
        {"step": s, "loss": l} for s, l in sparse.items() if s > max(dense)]

    order = [
        ("lr-0.05", "0.05", "lr 0.05"),
        ("lr-0.1",  "0.1",  "lr 0.1"),
        ("lr-0.7",  "0.7",  "lr 0.7"),
    ]
    series = []
    for sid, lr_key, label in order:
        pts = sorted(by_lr[lr_key], key=lambda p: p["step"])
        losses = [p["loss"] for p in pts]
        series.append({
            "id": sid,
            "lr": float(lr_key),
            "label": label,
            "maxLoss": max(losses),
            "finalLoss": pts[-1]["loss"],
            "points": pts,
        })

    out = BOOK_DIR / "vol-1/diagrams/ch-1-1-06.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-1-1/loss-curves.csv", "data/lab-1-1/lr0.7-every-step.csv"],
        "coinFlipLoss": round(math.log(2), 5),
        "series": series,
    })
    return out


def build_ch_1_2_06() -> Path:
    """Time per training step vs number of inputs, numerical gradient vs backprop (Lab 1.2)."""
    csv_path = DATA_DIR / "lab-1-2-backprop/step-time.csv"
    with csv_path.open(encoding="utf-8", newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["n_inputs"]))

    n_examples = {int(r["n_examples"]) for r in rows}
    if len(n_examples) != 1:
        raise ValueError(f"step-time.csv mixes example counts: {sorted(n_examples)}")
    examples = n_examples.pop()

    def points(column: str) -> list[dict[str, float | int]]:
        return [
            {"n": int(r["n_inputs"]), "params": int(r["n_params"]), "ms": float(r[column])}
            for r in rows
        ]

    series = [
        {"id": "numerical", "label": "numerical gradient", "points": points("numerical_ms")},
        {"id": "backprop", "label": "backprop (Value)", "points": points("backprop_ms")},
    ]
    speedups = [{"n": int(r["n_inputs"]), "speedup": float(r["speedup"])} for r in rows]

    out = BOOK_DIR / "vol-1/diagrams/ch-1-2-06.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-1-2-backprop/step-time.csv"],
        "nExamples": examples,
        # machine and Python version: data/README.md, row for step-time.csv
        "note": f"Apple M1, Python 3.12, {examples} examples per step; Lab 1.2",
        "series": series,
        "speedups": speedups,
    })
    return out


def read_hidden_size() -> list[dict]:
    """Lab 1.3 spirals: hidden width vs train accuracy and final loss (real run output)."""
    csv_path = DATA_DIR / "lab-1-3-layers/hidden-size.csv"
    rows = []
    with csv_path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pct = (Decimal(row["accuracy"]) * 100).quantize(Decimal("0.1"), rounding=ROUND_HALF_EVEN)
            rows.append({
                "hidden": int(row["hidden"]),
                "params": int(row["params"]),
                "accuracy": float(row["accuracy"]),
                "accuracyPct": f"{pct} %",  # same strings as the chapter table (96.2 %, 98.8 %)
                "loss": float(row["loss"]),
                "lossLabel": row["loss"].strip(),
            })
    rows.sort(key=lambda r: r["hidden"])
    return rows


def build_ch_1_3_07() -> Path:
    """Hidden width vs accuracy and loss on the spirals (Lab 1.3)."""
    out = BOOK_DIR / "vol-1/diagrams/ch-1-3-07.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-1-3-layers/hidden-size.csv"],
        "coinFlipLoss": round(math.log(2), 4),
        "rows": read_hidden_size(),
    })
    return out


def build_lab_1_3_01() -> Path:
    """Lab 1.3 'what you will build': the five spiral accuracies for the sparkline."""
    out = BOOK_DIR / "vol-1/diagrams/lab-1-3-01.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-1-3-layers/hidden-size.csv"],
        "rows": read_hidden_size(),
    })
    return out


def read_csv(rel: str) -> list[dict[str, str]]:
    with (DATA_DIR / rel).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def build_ch_2_1_04() -> Path:
    """Vocabulary size against tokens for the same 1,000 held-out stories (Lab 2.1)."""
    options = [
        {
            "option": r["option"],
            "vocab_size": int(r["vocab_size"]),
            "tokens": int(r["tokens"]),
            "unknown_tokens": int(r["unknown_tokens"]),
        }
        for r in read_csv("lab-2-1-tokens/options.csv")
    ]
    merge_rows = read_csv("lab-2-1-tokens/merges.csv")
    merges = [
        {"merges": int(r["merges"]), "vocab_size": int(r["vocab_size"]), "tokens": int(r["tokens"])}
        for r in merge_rows
    ]
    byte_counts = {int(r["bytes"]) for r in merge_rows}
    if len(byte_counts) != 1:
        raise ValueError(f"merges.csv mixes byte totals: {sorted(byte_counts)}")
    n_bytes = byte_counts.pop()
    by_name = {o["option"]: o for o in options}
    # bytes-as-tokens against GPT-2: the chapter's 4.07x tokens and 16.5x attention comparisons
    ratio = by_name["bytes"]["tokens"] / by_name["gpt2"]["tokens"]
    out = BOOK_DIR / "vol-2/diagrams/ch-2-1-04.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-2-1-tokens/options.csv", "data/lab-2-1-tokens/merges.csv"],
        "heldout_bytes": n_bytes,
        "bytes_vs_gpt2": round(ratio, 4),
        "attention_vs_gpt2": round(ratio * ratio, 4),
        "options": options,
        "merges": merges,
    })
    return out


def build_ch_2_1_05() -> Path:
    """Tokens per word, English against Indonesian, five tokenizers (Lab 2.1)."""
    order = ["lab BPE, 500 merges", "lab BPE, 2000 merges", "gpt2", "cl100k_base", "o200k_base"]
    all_rows = [r for r in read_csv("lab-2-1-tokens/tokens-per-word.csv") if r["passage"] == "all"]
    rows = []
    for tok in order:
        for lang in ("English", "Indonesian"):
            hit = [r for r in all_rows if r["tokenizer"] == tok and r["language"] == lang]
            if len(hit) != 1:
                raise ValueError(f"tokens-per-word.csv: expected one 'all' row for {tok} / {lang}")
            r = hit[0]
            rows.append({
                "tokenizer": tok,
                "language": lang,
                "tokens": int(r["tokens"]),
                "words": int(r["words"]),
                "tokens_per_word": float(r["tokens_per_word"]),
            })
    ratios = []
    for tok in order:
        en = next(r for r in rows if r["tokenizer"] == tok and r["language"] == "English")
        idn = next(r for r in rows if r["tokenizer"] == tok and r["language"] == "Indonesian")
        ratios.append({"tokenizer": tok, "ratio": round(idn["tokens"] / en["tokens"], 4)})
    words = {lang: next(r["words"] for r in rows if r["language"] == lang) for lang in ("English", "Indonesian")}
    out = BOOK_DIR / "vol-2/diagrams/ch-2-1-05.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-2-1-tokens/tokens-per-word.csv"],
        "words": words,
        "rows": rows,
        "ratios": ratios,
    })
    return out


def build_ch_2_1_06() -> Path:
    """Compression and tokens per word against the number of merges (Lab 2.1)."""
    merge_rows = read_csv("lab-2-1-tokens/merges.csv")
    rows = [
        {
            "merges": int(r["merges"]),
            "vocab_size": int(r["vocab_size"]),
            "bytes_per_token": float(r["bytes_per_token"]),
            "en_tokens_per_word": float(r["en_tokens_per_word"]),
            "id_tokens_per_word": float(r["id_tokens_per_word"]),
        }
        for r in merge_rows
    ]
    n_bytes = int(merge_rows[0]["bytes"])
    gpt2 = next(r for r in read_csv("lab-2-1-tokens/options.csv") if r["option"] == "gpt2")
    out = BOOK_DIR / "vol-2/diagrams/ch-2-1-06.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-2-1-tokens/merges.csv", "data/lab-2-1-tokens/options.csv"],
        "gpt2_bytes_per_token": round(n_bytes / int(gpt2["tokens"]), 4),
        "rows": rows,
    })
    return out


def build_tokenizer_explorer() -> Path:
    """Tokenizer playground: the lab's 500 merges, token bytes and golden strings (Lab 2.1)."""
    src = json.loads((DATA_DIR / "lab-2-1-tokens/tokenizer-merges.json").read_text(encoding="utf-8"))
    out = BOOK_DIR / "vol-2/explorers/tokenizer.props.json"
    payload = {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-2-1-tokens/tokenizer-merges.json"],
        "pattern_js": src["pattern_js"],
        "pattern_js_flags": src["pattern_js_flags"],
        "n_merges": src["n_merges"],
        "special": src["special"],
        "merges": src["merges"],
        "vocab_hex": src["vocab_hex"],
        "golden": src["golden"],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    # compact: ~25 KB of numbers; this file is inlined into the page
    out.write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n", encoding="utf-8")
    return out



LAB22 = DATA_DIR / "lab-2-2-embeddings"


def read_csv_path(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def build_ch_2_2_06() -> Path:
    """PCA of the 200 most frequent tokens of the trained d = 32 table (Lab 2.2)."""
    rows = read_csv_path(LAB22 / "pca-learned.csv")
    summary = json.loads((LAB22 / "summary.json").read_text(encoding="utf-8"))
    points = [
        {"token": r["token"], "count": int(r["count"]),
         "pc1": round(float(r["pc1"]), 4), "pc2": round(float(r["pc2"]), 4)}
        for r in rows
    ]
    xs = [p["pc1"] for p in points]
    ys = [p["pc2"] for p in points]
    out = BOOK_DIR / "vol-2/diagrams/ch-2-2-06.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-2-2-embeddings/pca-learned.csv", "data/lab-2-2-embeddings/summary.json"],
        # axis ranges: data range plus 0.05, rounded outwards to 0.1
        "xRange": [math.floor((min(xs) - 0.05) * 10) / 10, math.ceil((max(xs) + 0.05) * 10) / 10],
        "yRange": [math.floor((min(ys) - 0.05) * 10) / 10, math.ceil((max(ys) + 0.05) * 10) / 10],
        # variance shares of the SVD (all 32 directions), saved by the notebook in summary.json
        "pc1Share": f"{100 * summary['pca_learned_pc1']:.1f} %",
        "pc2Share": f"{100 * summary['pca_learned_pc2']:.1f} %",
        "learnedShare": f"{100 * summary['pca_learned_top2']:.1f} %",
        "randomShare": f"{100 * summary['pca_random_top2']:.1f} %",
        "points": points,
    })
    return out


def build_ch_2_2_07() -> Path:
    """Loss while the tiny model learns: learned d=32, frozen random table, d=1 (Lab 2.2)."""
    rows = read_csv_path(LAB22 / "loss-curves.csv")
    summary = json.loads((LAB22 / "summary.json").read_text(encoding="utf-8"))

    def series(run: str, column: str) -> list[dict[str, float | int]]:
        pts = []
        for r in rows:
            if r["run"] == run and r[column].strip().lower() != "nan":
                pts.append({"step": int(r["step"]), "loss": round(float(r[column]), 4)})
        pts.sort(key=lambda p: p["step"])
        return pts

    specs = [
        ("learned-val", "learned_d32", "val_loss", "learned, validation"),
        ("learned-train", "learned_d32", "train_loss", "learned, training"),
        ("frozen-val", "frozen_random", "val_loss", "table frozen at random"),
        ("d1-val", "d1", "val_loss", "d = 1"),
    ]
    out_series = []
    for sid, run, col, label in specs:
        pts = series(run, col)
        out_series.append({
            "id": sid, "run": run, "label": label, "points": pts,
            "finalLabel": f"{pts[-1]['loss']:.4f}",
        })
    learned = out_series[0]["points"]
    step100 = next(p for p in learned if p["step"] == 100)
    out = BOOK_DIR / "vol-2/diagrams/ch-2-2-07.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-2-2-embeddings/loss-curves.csv", "data/lab-2-2-embeddings/summary.json"],
        # reference lines saved by the notebook in summary.json (V = 8,343; unigram on the validation split)
        "logV": round(summary["log_V"], 4),
        "unigram": round(summary["unigram_val_all_tokens"], 4),
        "step100": step100["loss"],
        "series": out_series,
    })
    return out


def build_ch_2_2_08() -> Path:
    """Validation and training loss against embedding size d (Lab 2.2)."""
    rows = sorted(read_csv_path(LAB22 / "d-sweep.csv"), key=lambda r: int(r["d"]))
    table = [
        {
            "d": int(r["d"]),
            "tableParams": int(r["table_params"]),
            "tableLabel": f"{int(r['table_params']):,}",
            "train": round(float(r["train_loss"]), 4),
            "val": round(float(r["val_loss"]), 4),
        }
        for r in rows
    ]
    by_d = {t["d"]: t for t in table}
    out = BOOK_DIR / "vol-2/diagrams/ch-2-2-08.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-2-2-embeddings/d-sweep.csv"],
        "rows": table,
        "firstStep": f"{by_d[2]['val'] - by_d[1]['val']:+.2f}".replace("-", "\u2212"),
        "lastStep": f"{by_d[64]['val'] - by_d[32]['val']:+.2f}".replace("-", "\u2212"),
        "gap64": f"{by_d[64]['val'] - by_d[64]['train']:.2f}",
    })
    return out


def build_lab_2_2_01() -> Path:
    """Lab 2.2 'what you will build': the numbers each stage prints, read from the saved data."""
    curves = read_csv_path(LAB22 / "loss-curves.csv")

    def val(run: str, step: int) -> str:
        r = next(r for r in curves if r["run"] == run and int(r["step"]) == step)
        return f"{float(r['val_loss']):.4f}"

    out = BOOK_DIR / "vol-2/diagrams/lab-2-2-01.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-2-2-embeddings/loss-curves.csv"],
        "valStart": val("learned_d32", 0),
        "valEnd": val("learned_d32", 2000),
        "frozenEnd": val("frozen_random", 2000),
        "d1End": val("d1", 2000),
    })
    return out



# ---------------------------------------------------------------------------------------------
# Vol 4: Ch 4.1 and Lab 4.1 (RTX 3060, data/lab-4-1-roofline/*.csv). Nothing measured is typed in the
# JSX; the numbers below are read from the CSVs or computed from them.
# ---------------------------------------------------------------------------------------------
LAB41 = "lab-4-1-roofline"
VOL4_DIAGRAMS = BOOK_DIR / "vol-4/diagrams"


def lab41_specs() -> dict[str, float]:
    return {r["key"]: r["value"] for r in read_csv(f"{LAB41}/specs.csv")}


def lab41_facts() -> dict:
    """Every number the Ch 4.1 diagrams quote, read from the Lab 4.1 CSVs (and Lab 0.1 for the CPU)."""
    sp = lab41_specs()
    bw = read_csv(f"{LAB41}/bandwidth.csv")
    mm = read_csv(f"{LAB41}/matmul.csv")
    launch = {r["what"]: float(r["us"]) for r in read_csv(f"{LAB41}/launch.csv")}
    sms = int(sp["sms"])
    lanes_sm = int(sp["fp32_lanes_per_sm"])
    thr_sm = int(sp["max_threads_per_sm"])
    warp = int(sp["warp_size"])
    regs = int(sp["registers_per_sm"])
    l2 = int(sp["l2_bytes"])
    peak32 = float(sp["peak_fp32_gflops"])
    bw_spec = float(sp["bandwidth_spec_gbs"])
    clock = float(sp["boost_clock_ghz"])
    best_bw = max(float(r["gbs"]) for r in bw if int(r["bytes_moved"]) > 8 * l2)
    best_row = max((r for r in bw if int(r["bytes_moved"]) > 8 * l2), key=lambda r: (float(r["gbs"]), int(r["bytes_moved"])))
    best32 = max(float(r["gflops"]) for r in mm if r["dtype"] == "float32")
    best16 = max(float(r["gflops"]) for r in mm if r["dtype"] == "float16")
    mm4096 = {r["dtype"]: float(r["gflops"]) for r in mm if r["n"] == "4096"}
    copy_2mib = next(r for r in bw if r["op"] == "copy" and int(r["bytes_moved"]) == 2 * 1024 * 1024)
    copy_first = next(r for r in bw if r["op"] == "copy")
    cpu = next(r for r in read_csv("lab-0-1/rtx3060-vm.csv") if r["device"] == "cpu" and r["dtype"] == "float32" and r["n"] == "4096")
    gpu = next(r for r in read_csv("lab-0-1/rtx3060-vm.csv") if r["device"] == "cuda" and r["dtype"] == "float32" and r["n"] == "4096")
    fus = read_csv(f"{LAB41}/fusion.csv")
    chain = {r["variant"]: r for r in fus if r["op"] == "chain_mul_add_gelu" and r["n_elements"] == "67108864"}
    n_points = len(read_csv(f"{LAB41}/roofline-points.csv"))
    return {
        "sms": sms,
        "lanesPerSm": lanes_sm,
        "lanes": sms * lanes_sm,
        "warp": warp,
        "subpartitions": lanes_sm // warp,
        "threadsPerSm": thr_sm,
        "warpsPerSm": thr_sm // warp,
        "chipThreads": sms * thr_sm,
        "registersPerSm": regs,
        "registersKB": regs * 4 // 1024,
        "sharedPerSmBytes": int(sp["shared_mem_per_sm_bytes"]),
        "l1SharedKB": 128,  # Ampere design figure quoted in Ch 4.1 part 3 (the driver reports only the 100 KB)
        "l2Bytes": l2,
        "l2MiB": l2 / 1048576,
        "vramGB": round(int(sp["vram_bytes"]) / 1e9),
        "busBits": int(sp["memory_bus_bits"]),
        "boostClockGHz": clock,
        "bandwidthSpecGBs": bw_spec,
        "peakFp32GFlops": peak32,
        "peakFp32TFlops": round(peak32 / 1000, 1),
        "ridgeSpec": round(peak32 / bw_spec, 1),
        "bestBandwidthGBs": best_bw,
        "bestBandwidthLabel": f"{best_row['op']}, {int(best_row['bytes_moved']) / 1073741824:g} GiB",
        "bestBandwidthPct": round(100 * best_bw / bw_spec, 1),
        "bestFp32GFlops": best32,
        "bestFp16GFlops": best16,
        "ridgeMeasuredFp32": round(best32 / best_bw, 1),
        "ridgeMeasuredFp16": round(best16 / best_bw, 1),
        # shared memory: 128 bytes per clock per SM x SMs x clock (GHz) = GB/s, a theoretical figure
        "sharedTheoreticalTBs": round(128 * sms * clock / 1000, 1),
        "l2CopyGBs": float(copy_2mib["gbs"]),
        "launchBackToBackUs": launch["back_to_back_per_op"],
        "launchFloorUs": round(float(copy_first["ms"]) * 1000, 2),
        "cpuGflops": float(cpu["gflops"]),
        "gpuGflops": float(gpu["gflops"]),
        "mm4096Fp32": mm4096["float32"],
        "mm4096Fp16": mm4096["float16"],
        "fusionSpeedup": round(float(chain["unfused"]["ms"]) / float(chain["fused (torch.compile)"]["ms"]), 2),
        "rooflinePoints": n_points,
    }


def lab41_source_note() -> list[str]:
    return [
        f"data/{LAB41}/specs.csv",
        f"data/{LAB41}/bandwidth.csv",
        f"data/{LAB41}/matmul.csv",
        f"data/{LAB41}/launch.csv",
        f"data/{LAB41}/fusion.csv",
        f"data/{LAB41}/roofline-points.csv",
        "data/lab-0-1/rtx3060-vm.csv",
    ]


def write_vol4(name: str, payload: dict, sources: list[str]) -> Path:
    out = VOL4_DIAGRAMS / f"{name}.props.json"
    write_json(out, {"_generated_by": "data/make-props.py", "_sources": sources, **payload})
    return out


def build_vol4_facts_diagrams() -> list[Path]:
    """Diagrams that quote the spec sheet and a few headline measurements: one shared fact block."""
    facts = lab41_facts()
    src = lab41_source_note()
    return [write_vol4(n, {"facts": facts}, src) for n in ("ch-4-1-01", "ch-4-1-02", "ch-4-1-03", "ch-4-1-04")]


def build_ch_4_1_05() -> Path:
    """Achieved bandwidth against bytes moved, copy and add (Lab 4.1)."""
    rows = read_csv(f"{LAB41}/bandwidth.csv")
    facts = lab41_facts()

    def series(op: str) -> list[dict]:
        pts = [
            {"bytes": int(r["bytes_moved"]), "elements": int(r["n_elements"]), "ms": float(r["ms"]), "gbs": float(r["gbs"])}
            for r in rows if r["op"] == op
        ]
        return sorted(pts, key=lambda p: p["bytes"])

    copy, add = series("copy"), series("add")
    # launch floor: the smallest copy's time, and how many times more bytes still take about that time
    floor_ms = copy[0]["ms"]
    same = [p for p in copy if abs(p["ms"] - floor_ms) <= floor_ms * 0.01]
    floor_span = same[-1]["bytes"] // copy[0]["bytes"]
    assert floor_span == 32, floor_span  # the chapter's "32 times bigger"
    peak_copy = max(copy, key=lambda p: p["gbs"])
    return write_vol4("ch-4-1-05", {
        "specGBs": facts["bandwidthSpecGBs"],
        "bestGBs": facts["bestBandwidthGBs"],
        "bestLabel": facts["bestBandwidthLabel"],
        "bestPct": facts["bestBandwidthPct"],
        "l2Bytes": facts["l2Bytes"],
        "floorUs": round(floor_ms * 1000, 2),
        "floorSpan": floor_span,
        "floorBytes": copy[0]["bytes"],
        "peakCopy": peak_copy,
        "series": [
            {"id": "copy", "label": "copy", "tensors": 2, "points": copy},
            {"id": "add", "label": "add", "tensors": 3, "points": add},
        ],
    }, [f"data/{LAB41}/bandwidth.csv", f"data/{LAB41}/specs.csv"])


def build_ch_4_1_06() -> Path:
    """Worked intensities: the ridge and the float32 matmul sizes (Lab 4.1)."""
    facts = lab41_facts()
    mm = [r for r in read_csv(f"{LAB41}/matmul.csv") if r["dtype"] == "float32"]
    sizes = [int(r["n"]) for r in mm]
    return write_vol4("ch-4-1-06", {
        "peakGFlops": facts["peakFp32GFlops"],
        "bandwidthGBs": facts["bandwidthSpecGBs"],
        "ridge": facts["ridgeSpec"],
        "matmulSizes": [n for n in sizes if n in (64, 128, 256, 1024, 4096)],
    }, [f"data/{LAB41}/specs.csv", f"data/{LAB41}/matmul.csv"])


def build_ch_4_1_07() -> Path:
    """The measured roofline: every point, the roofs and the ridges (Lab 4.1)."""
    facts = lab41_facts()
    pts = []
    for r in read_csv(f"{LAB41}/roofline-points.csv"):
        pts.append({
            "group": r["group"],
            "label": r["label"],
            "dtype": r["dtype"],
            "intensity": float(r["flop_per_byte"]),
            "gflops": float(r["gflops"]),
            "roofGflops": float(r["roof_gflops"]),
            "pctOfRoof": float(r["pct_of_roof"]),
        })
    return write_vol4("ch-4-1-07", {
        "specPeakGFlops": facts["peakFp32GFlops"],
        "specBandwidthGBs": facts["bandwidthSpecGBs"],
        "specRidge": facts["ridgeSpec"],
        "bandwidthGBs": facts["bestBandwidthGBs"],
        "bestFp32GFlops": facts["bestFp32GFlops"],
        "bestFp16GFlops": facts["bestFp16GFlops"],
        "ridgeMeasuredFp32": facts["ridgeMeasuredFp32"],
        "ridgeMeasuredFp16": facts["ridgeMeasuredFp16"],
        "points": pts,
    }, [f"data/{LAB41}/roofline-points.csv", f"data/{LAB41}/specs.csv", f"data/{LAB41}/matmul.csv", f"data/{LAB41}/bandwidth.csv"])


def build_ch_4_1_08() -> Path:
    """Fusion before and after: the 2^26 chain, the small-size loss and the softmax strip (Lab 4.1)."""
    rows = read_csv(f"{LAB41}/fusion.csv")

    def pick(op: str, variant: str, n: int) -> dict:
        r = next(r for r in rows if r["op"].startswith(op) and r["variant"] == variant and int(r["n_elements"]) == n)
        return {
            "variant": r["variant"],
            "n": int(r["n_elements"]),
            "idealBytes": int(r["ideal_bytes_per_element"]),
            "ms": float(r["ms"]),
            "gbs": float(r["gbs"]),
        }

    big, small = 67108864, 65536
    softmax = [
        pick("softmax", "5 separate ops", 16777216),
        pick("softmax", "5 ops, torch.compile", 16777216),
        pick("softmax", "torch.softmax (one kernel)", 16777216),
    ]
    return write_vol4("ch-4-1-08", {
        "big": {"unfused": pick("chain", "unfused", big), "fused": pick("chain", "fused (torch.compile)", big)},
        "small": {"unfused": pick("chain", "unfused", small), "fused": pick("chain", "fused (torch.compile)", small)},
        "softmax": softmax,
    }, [f"data/{LAB41}/fusion.csv"])


def build_ch_4_1_09() -> Path:
    """Time and GFLOP/s of weights x a batch of b vectors, float16 and float32 (Lab 4.1)."""
    rows = read_csv(f"{LAB41}/skinny.csv")
    facts = lab41_facts()

    def series(dtype: str) -> list[dict]:
        pts = [
            {"b": int(r["batch"]), "ms": float(r["ms"]), "gflops": float(r["gflops"]),
             "intensity": float(r["flop_per_byte"]), "gbs": float(r["gbs_ideal"])}
            for r in rows if r["dtype"] == dtype
        ]
        return sorted(pts, key=lambda p: p["b"])

    f16 = series("float16")
    # batch at which the float16 intensity (about b FLOP/byte) reaches the measured ridge: log-log interpolation
    ridge = facts["ridgeMeasuredFp16"]
    below = [p for p in f16 if p["intensity"] <= ridge][-1]
    above = [p for p in f16 if p["intensity"] > ridge][0]
    t = (math.log(ridge) - math.log(below["intensity"])) / (math.log(above["intensity"]) - math.log(below["intensity"]))
    b_ridge = math.exp(math.log(below["b"]) + t * (math.log(above["b"]) - math.log(below["b"])))
    n = int(rows[0]["n"])
    bytes_f16 = n * n * 2
    return write_vol4("ch-4-1-09", {
        "n": n,
        "weightsMiB": bytes_f16 // 1048576,
        "ridgeFp16": ridge,
        "ridgeBatch": round(b_ridge, 1),
        "ridgeBatchRounded": int(round(b_ridge, -1)),
        "series": [
            {"id": "float16", "label": "float16", "points": f16},
            {"id": "float32", "label": "float32", "points": series("float32")},
        ],
    }, [f"data/{LAB41}/skinny.csv", f"data/{LAB41}/specs.csv", f"data/{LAB41}/matmul.csv", f"data/{LAB41}/bandwidth.csv"])


def lab41_playgrounds() -> dict:
    """Playground figures that the lab prints but does not save as CSV: quoted from book/vol-4/ch-4-1.md."""
    return {
        "expTanhErfMs": 1.614,
        "firstCallMs": 154,
        "secondCallMs": 0.107,
        "source": "book/vol-4/ch-4-1.md, 'In production' (printed by the Lab 4.1 failure playgrounds 7b and 7c; not saved as CSV)",
    }


def build_roofline_explorer() -> Path:
    """Roofline explorer: presets (measured from the CSVs, spec from the named sources) and quick-set intensities."""
    facts = lab41_facts()
    mm = {(r["dtype"], r["n"]): r for r in read_csv(f"{LAB41}/matmul.csv")}
    skinny = {(r["dtype"], r["batch"]): r for r in read_csv(f"{LAB41}/skinny.csv")}
    bw = facts["bestBandwidthGBs"]
    presets = [
        {"id": "rtx3060-fp32-spec", "label": "RTX 3060 fp32, spec", "precision": "float32", "P": facts["peakFp32GFlops"],
         "B": facts["bandwidthSpecGBs"], "kind": "computed from the driver",
         "source": "specs.csv, Lab 4.1: 28 SMs x 128 lanes x 2 FLOP x 1.777 GHz; bus 192 bit x 15 GT/s. Computed from the driver's numbers, not a measurement."},
        {"id": "rtx3060-fp32-measured", "label": "RTX 3060 fp32, measured", "precision": "float32", "P": facts["bestFp32GFlops"],
         "B": bw, "kind": "measured",
         "source": "matmul.csv (n = 8,192) and bandwidth.csv (add, 3 GiB), Lab 4.1: measured on the RTX 3060."},
        {"id": "rtx3060-fp16-measured", "label": "RTX 3060 fp16, measured", "precision": "float16", "P": facts["bestFp16GFlops"],
         "B": bw, "kind": "measured",
         "source": "matmul.csv (n = 8,192, tensor cores) and bandwidth.csv, Lab 4.1: measured on the RTX 3060."},
        {"id": "t4-fp32-spec", "label": "T4 fp32, spec", "precision": "float32", "P": 8100.0, "B": 320.0, "kind": "spec, not measured",
         "source": "NVIDIA T4 datasheet (nvidia.com/en-us/data-center/tesla-t4): FP32 8.1 TFLOPS, 320+ GB/s. Spec, not measured: not run here."},
        {"id": "t4-fp16-spec", "label": "T4 fp16, spec", "precision": "float16", "P": 65000.0, "B": 320.0, "kind": "spec, not measured",
         "source": "NVIDIA T4 datasheet, same page: 65 FP16 TFLOPS (mixed precision), 320+ GB/s. Spec, not measured: not run here."},
        {"id": "h100-fp32-spec", "label": "H100 SXM fp32, spec", "precision": "float32", "P": 67000.0, "B": 3350.0, "kind": "spec, not measured",
         "source": "NVIDIA H100 page (nvidia.com/en-us/data-center/h100): FP32 67 teraFLOPS, 3.35 TB/s. Spec, not measured: not run here."},
        {"id": "h100-fp16-spec", "label": "H100 SXM fp16 tensor, spec (dense)", "precision": "float16", "P": 989500.0, "B": 3350.0, "kind": "spec, not measured; dense value derived",
         "source": "NVIDIA H100 page: 1,979 TFLOPS with sparsity; the dense figure used here is half of it, 989.5 TFLOPS (derived: this is not a number printed on the page). 3.35 TB/s. Spec, not measured: not run here."},
    ]
    quick = [
        {"id": "vector-add", "label": "vector add", "I": 1 / 12, "note": "1 FLOP / 12 bytes"},
        {"id": "gelu-fused", "label": "gelu chain fused", "I": 10 / 8, "note": "10 FLOP / 8 bytes"},
        {"id": "softmax-fused", "label": "softmax fused", "I": 5 / 8, "note": "5 FLOP / 8 bytes"},
        {"id": "decode-b1", "label": "decode, batch 1, float16", "I": float(skinny[("float16", "1")]["flop_per_byte"]), "note": "weights x one vector, skinny.csv"},
        {"id": "matmul-4096", "label": "matmul n = 4096 float32", "I": float(mm[("float32", "4096")]["flop_per_byte"]), "note": "2n^3 / 12n^2, matmul.csv"},
    ]
    out = BOOK_DIR / "vol-4/explorers/roofline.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": [f"data/{LAB41}/specs.csv", f"data/{LAB41}/matmul.csv", f"data/{LAB41}/bandwidth.csv", f"data/{LAB41}/skinny.csv"],
        "initialPreset": "rtx3060-fp32-measured",
        "initialIntensity": quick[0]["I"],
        "presets": presets,
        "quick": quick,
    })
    return out


def build_lab_4_1_01_extra() -> Path:
    """Lab 4.1 'what you will build': facts plus the playground figures quoted in the chapter."""
    out = VOL4_DIAGRAMS / "lab-4-1-01.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": lab41_source_note() + ["book/vol-4/ch-4-1.md (playground figures only)"],
        "facts": lab41_facts(),
        "playgrounds": lab41_playgrounds(),
    })
    return out



LAB23 = DATA_DIR / "lab-2-3-softmax"


def _lab23_repetition_summary() -> tuple[list[dict], int, int, str]:
    rows = read_csv_path(LAB23 / "repetition.csv")
    order = [
        ("greedy", "greedy (T = 0)"),
        ("T=1.0", "sampling (T = 1.0)"),
        ("T=0.7, top-p=0.9", "T = 0.7, top-p = 0.9"),
    ]
    prompts = sorted({r["prompt_id"] for r in rows})
    n_tokens = int(rows[0]["n_tokens"])
    machine = rows[0]["machine"]
    strategies = []
    for key, label in order:
        sub = [r for r in rows if r["strategy"] == key]
        if not sub:
            raise ValueError(f"repetition.csv missing strategy {key!r}")
        pcts = [round(float(r["repeated_4gram_share"]) * 100, 2) for r in sub]
        strategies.append({
            "strategy": key,
            "label": label,
            "runs": len(sub),
            "meanPct": round(sum(pcts) / len(pcts), 2),
            "minPct": round(min(pcts), 2),
            "maxPct": round(max(pcts), 2),
            "runsPct": pcts,
        })
    return strategies, len(prompts), n_tokens, machine


def build_lab_2_3_01() -> Path:
    """Lab 2.3 'what you will build': summary metrics read from saved CSVs."""
    strategies, n_prompts, _, _ = _lab23_repetition_summary()
    by_strat = {s["strategy"]: s for s in strategies}
    samp_rows = read_csv_path(LAB23 / "sampling-10k.csv")
    max_err = max(
        abs(float(r["empirical_freq"]) - float(r["exact_prob"]))
        for r in samp_rows
        if r["config"] == "T=1.0"
    )
    out = BOOK_DIR / "vol-2/diagrams/lab-2-3-01.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": [
            "data/lab-2-3-softmax/repetition.csv",
            "data/lab-2-3-softmax/sampling-10k.csv",
        ],
        "nPrompts": n_prompts,
        "maxErr10k": f"{max_err:.4f}",
        "greedyPct": f"{by_strat['greedy']['meanPct']:.1f}%",
        "t1Pct": f"{by_strat['T=1.0']['meanPct']:.1f}%",
        "t07Pct": f"{by_strat['T=0.7, top-p=0.9']['meanPct']:.1f}%",
    })
    return out


def build_lab_2_3_02() -> Path:
    """Lab 2.3 measured repetition chart from data/lab-2-3-softmax/repetition.csv."""
    strategies, n_prompts, n_tokens, machine = _lab23_repetition_summary()
    out = BOOK_DIR / "vol-2/diagrams/lab-2-3-02.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-2-3-softmax/repetition.csv"],
        "nPrompts": n_prompts,
        "nTokens": n_tokens,
        "machine": machine,
        "strategies": strategies,
    })
    return out



LAB31 = DATA_DIR / "lab-3-1-attention"


def build_ch_3_1_07() -> Path:
    """Measured naive attention time and memory vs sequence length T (Lab 3.1)."""
    rows = read_csv_path(LAB31 / "attention-scaling.csv")
    by_dev: dict[str, list[dict]] = {}
    for r in rows:
        dev = r["device"].strip()
        by_dev.setdefault(dev, []).append({
            "T": int(r["T"]),
            "B": int(r["B"]),
            "n_head": int(r["n_head"]),
            "d_head": int(r["d_head"]),
            "ms": float(r["ms"]),
            "one_matrix_mb": float(r["one_matrix_mb"]),
            "two_matrices_mb": float(r["two_matrices_mb"]),
            "gpu_alloc_mb": float(r["gpu_alloc_mb"]) if r["gpu_alloc_mb"].strip() else None,
        })
    for pts in by_dev.values():
        pts.sort(key=lambda p: p["T"])

    cpu_pts = by_dev["cpu"]
    mps_pts = by_dev["mps"]
    sizes = [p["T"] for p in mps_pts]
    by_t_cpu = {p["T"]: p for p in cpu_pts}
    by_t_mps = {p["T"]: p for p in mps_pts}

    r_1024_2048 = round(by_t_mps[2048]["ms"] / by_t_mps[1024]["ms"], 1)
    r_2048_4096 = round(by_t_mps[4096]["ms"] / by_t_mps[2048]["ms"], 1)
    speedup_4096 = round(by_t_cpu[4096]["ms"] / by_t_mps[4096]["ms"], 1)

    meta = mps_pts[0]
    out = BOOK_DIR / "vol-3/diagrams/ch-3-1-07.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-3-1-attention/attention-scaling.csv"],
        "sizes": sizes,
        "meta": {
            "machine": rows[0]["machine"].strip(),
            "B": meta["B"],
            "n_head": meta["n_head"],
            "d_head": meta["d_head"],
        },
        "timeSeries": [
            {
                "id": "cpu",
                "label": "CPU",
                "points": [{"T": p["T"], "ms": p["ms"]} for p in cpu_pts],
            },
            {
                "id": "mps",
                "label": "MPS (M1 GPU)",
                "points": [{"T": p["T"], "ms": p["ms"]} for p in mps_pts],
            },
        ],
        "memSeries": [
            {
                "id": "two_matrices_mb",
                "label": "exact: scores + weights (2×)",
                "points": [{"T": p["T"], "mb": p["two_matrices_mb"]} for p in mps_pts],
            },
            {
                "id": "gpu_alloc_mb",
                "label": "measured MPS alloc delta",
                "points": [
                    {"T": p["T"], "mb": p["gpu_alloc_mb"]}
                    for p in mps_pts
                    if p["gpu_alloc_mb"] is not None
                ],
            },
            {
                "id": "one_matrix_mb",
                "label": "exact: 1 matrix [1,4,T,T]",
                "points": [{"T": p["T"], "mb": p["one_matrix_mb"]} for p in mps_pts],
            },
        ],
        "annotations": {
            "mpsJump1024To2048": f"{r_1024_2048:.1f}\u00d7",
            "mpsJump2048To4096": f"{r_2048_4096:.1f}\u00d7",
            "mpsSpeedup4096": f"{speedup_4096:.1f}\u00d7",
            "memMeasured4096": f"{by_t_mps[4096]['gpu_alloc_mb']:.1f}",
            "memExact4096": f"{by_t_mps[4096]['two_matrices_mb']:.1f}",
        },
    })
    return out


def build_lab_3_1_01() -> Path:
    """Lab 3.1 'what you will build': measured badges read from the saved CSVs."""
    var_rows = sorted(read_csv_path(LAB31 / "scaling-variance.csv"), key=lambda r: int(r["d_k"]))
    scale_rows = [
        r for r in read_csv_path(LAB31 / "attention-scaling.csv")
        if r["device"].strip() == "mps"
    ]
    mps_4096 = next(r for r in scale_rows if int(r["T"]) == 4096)

    out = BOOK_DIR / "vol-3/diagrams/lab-3-1-01.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": [
            "data/lab-3-1-attention/scaling-variance.csv",
            "data/lab-3-1-attention/attention-scaling.csv",
        ],
        "stdRawMin": f"{float(var_rows[0]['std_raw']):.2f}",
        "stdRawMax": f"{float(var_rows[-1]['std_raw']):.2f}",
        "stdScaledLast": f"{float(var_rows[-1]['std_scaled']):.2f}",
        "mps4096Ms": f"{float(mps_4096['ms']):.2f}",
        "mps4096Mb": f"{float(mps_4096['gpu_alloc_mb']):.1f}",
    })
    return out


def build_attention_explorer() -> Path:
    """Interactive 8-token attention head explorer props (Lab 3.1)."""
    src = json.loads((LAB31 / "attention-weights.json").read_text(encoding="utf-8"))
    out = BOOK_DIR / "vol-3/explorers/attention.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-3-1-attention/attention-weights.json"],
        "tokens": src["tokens"],
        "d_k": src["d_k"],
        "default_scale": src["default_scale"],
        "dimensions": src["dimensions"],
        "scores_raw": src["scores_raw"],
    })
    return out



LAB32 = DATA_DIR / "lab-3-2-block"


def _fmt_sci2(v: float, zero: str = "0.0") -> str:
    return zero if v == 0.0 else f"{v:.2e}"


def _fmt_dec2(v: float) -> str:
    return f"{v:.2f}"


def _read_grad_vs_depth() -> list[dict[str, str]]:
    return read_csv_path(LAB32 / "grad-vs-depth.csv")


def _read_param_breakdown() -> list[dict[str, str]]:
    return read_csv_path(LAB32 / "param-breakdown.csv")


def build_ch_3_2_03() -> Path:
    """L=32 gradient norms for residual highway diagram (Lab 3.2)."""
    rows = _read_grad_vs_depth()
    at32 = {r["variant"]: r for r in rows if int(r["depth"]) == 32}
    out = BOOK_DIR / "vol-3/diagrams/ch-3-2-03.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-3-2-block/grad-vs-depth.csv"],
        "depth": 32,
        "resAndLnGradInput": _fmt_sci2(float(at32["res_and_ln"]["grad_input"])),
        "resAndLnGradWq0": _fmt_sci2(float(at32["res_and_ln"]["grad_wq0"])),
        "noResWithLnGradWq0": _fmt_sci2(float(at32["no_res_with_ln"]["grad_wq0"])),
        "noResNoLnGradInput": _fmt_sci2(float(at32["no_res_no_ln"]["grad_input"]), zero="0.00"),
        "noResNoLnGradWq0": _fmt_sci2(float(at32["no_res_no_ln"]["grad_wq0"]), zero="0.00"),
    })
    return out


def build_ch_3_2_04() -> Path:
    """Measured gradient norms and activation std vs depth across 4 ablations (Lab 3.2)."""
    rows = _read_grad_vs_depth()
    variant_meta = [
        ("res_and_ln", "Pre-norm + residual"),
        ("no_res_with_ln", "No residual + LN"),
        ("res_no_ln", "Residual, no LN"),
        ("no_res_no_ln", "No residual, no LN"),
    ]
    by_variant: dict[str, list[dict[str, float | int]]] = {}
    depths: set[int] = set()
    for r in rows:
        d = int(r["depth"])
        depths.add(d)
        by_variant.setdefault(r["variant"], []).append({
            "depth": d,
            "act_std": float(r["act_std"]),
            "grad_input": float(r["grad_input"]),
            "grad_wq0": float(r["grad_wq0"]),
            "grad_block0": float(r["grad_block0"]),
            "grad_blockL": float(r["grad_blockL"]),
        })

    series = []
    for vid, label in variant_meta:
        pts = sorted(by_variant[vid], key=lambda p: p["depth"])
        last = pts[-1]
        series.append({
            "id": vid,
            "label": label,
            "points": pts,
            "at32": {
                "grad_wq0": _fmt_dec2(last["grad_wq0"]) if last["grad_wq0"] >= 1.0 else _fmt_sci2(last["grad_wq0"]),
                "grad_input": _fmt_dec2(last["grad_input"]) if last["grad_input"] >= 1.0 else _fmt_sci2(last["grad_input"]),
                "act_std": _fmt_dec2(last["act_std"]),
            },
        })

    out = BOOK_DIR / "vol-3/diagrams/ch-3-2-04.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-3-2-block/grad-vs-depth.csv"],
        "depths": sorted(depths),
        "series": series,
    })
    return out


def build_ch_3_2_07() -> Path:
    """Parameter breakdown of one GPT-2 small block and the full model (Lab 3.2)."""
    rows = _read_param_breakdown()
    block_order = [
        ("mlp", "MLP", "8d² + 5d"),
        ("attention", "Attention", "4d² + 4d"),
        ("layernorms", "Two LayerNorms", "4d"),
    ]
    model_order = [
        ("12_blocks", "12 Transformer blocks", "12 × (12d² + 13d)"),
        ("token_emb_wte", "Token embeddings wte (tied with lm_head)", "V × d"),
        ("pos_emb_wpe", "Position embeddings wpe", "T_max × d"),
        ("final_ln", "Final LayerNorm ln_f", "2d"),
    ]

    by_key = {(r["scope"], r["component"]): r for r in rows}

    def pack(scope: str, order: list[tuple[str, str, str]]) -> tuple[list[dict], int]:
        items = []
        total = 0
        for comp, label, display_formula in order:
            r = by_key[(scope, comp)]
            params = int(r["params"])
            total += params
            pct_str = r["pct"].strip()
            items.append({
                "component": comp,
                "label": label,
                "formula": display_formula,
                "rawFormula": r["formula"].strip(),
                "params": params,
                "paramsLabel": f"{params:,}",
                "pct": float(pct_str),
                "pctLabel": f"{pct_str} %",
            })
        return items, total

    block_rows, block_total = pack("block", block_order)
    model_rows, model_total = pack("model", model_order)

    out = BOOK_DIR / "vol-3/diagrams/ch-3-2-07.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-3-2-block/param-breakdown.csv"],
        "blockTotal": block_total,
        "blockTotalLabel": f"{block_total:,}",
        "modelTotal": model_total,
        "modelTotalLabel": f"{model_total:,}",
        "block": block_rows,
        "model": model_rows,
    })
    return out


def build_lab_3_2_01() -> Path:
    """Lab 3.2 'what you will build': CSV-backed depth-32 gradients and GPT-2 total params."""
    grad_rows = _read_grad_vs_depth()
    at32 = {r["variant"]: r for r in grad_rows if int(r["depth"]) == 32}
    model_total = sum(int(r["params"]) for r in _read_param_breakdown() if r["scope"] == "model")

    out = BOOK_DIR / "vol-3/diagrams/lab-3-2-01.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": [
            "data/lab-3-2-block/grad-vs-depth.csv",
            "data/lab-3-2-block/param-breakdown.csv",
        ],
        "resAndLnWq0": _fmt_sci2(float(at32["res_and_ln"]["grad_wq0"])),
        "noResWithLnWq0": _fmt_sci2(float(at32["no_res_with_ln"]["grad_wq0"])),
        "noResNoLnWq0": _fmt_sci2(float(at32["no_res_no_ln"]["grad_wq0"])),
        "gpt2Params": f"{model_total:,}",
    })
    return out



LAB33 = DATA_DIR / "lab-3-3-tinygpt"

# Values the Lab 3.3 notebook prints but does not save to a CSV or JSON in data/ (recorded in the
# Checkpoint section of book/vol-3/lab-3-3.md, which quotes the executed run). Everything else the
# Ch 3.3 / Lab 3.3 diagrams show is read from data/lab-3-3-tinygpt/ or computed from it.
LAB33_PRINTED = {
    "stories": 132_922,
    "train_stories": 130_263,
    "val_stories": 2_659,
    "gpt2_vocab": 50_257,
    "unigram_loss": 6.0062,
}

# Pictures, not measurements: the words drawn in ch-3-3-03 (the first words of a story, split into tokens
# for the figure, and the five-token window of Ch 3.3's table, copied from the chapter).
LAB33_ILLUSTRATION = {
    "story_tokens": ["One", "day", ",", "Tom", "found", "a", "big", "chest", "in", "his", "room", "."],
    "window_tokens": ["Once", "upon", "a", "time", ","],
}


def _lab33_facts() -> dict:
    """Reference-run facts shared by the Ch 3.3 diagrams: config, derived counts, final losses."""
    cfg = json.loads((LAB33 / "config.json").read_text(encoding="utf-8"))["reference"]
    m, tr, data = cfg["model"], cfg["training"], cfg["data"]
    V, T, d, L, H = m["vocab_size"], m["block_size"], m["d_model"], m["n_layer"], m["n_head"]
    B = tr["batch"]
    block = 12 * d * d + 13 * d
    wte, wpe, blocks, lnf = V * d, T * d, L * block, 2 * d
    total = wte + wpe + blocks + lnf
    assert total == cfg["parameters"], (total, cfg["parameters"])
    loss_rows = read_csv_path(LAB33 / "loss-curves-reference.csv")
    last = loss_rows[-1]
    final = {r["set"]: r for r in read_csv_path(LAB33 / "final-eval-reference.csv")}
    val_all = float(final["validation, all 2,240 windows"]["mean_loss"])
    matmul_weights = L * 12 * d * d + V * d
    return {
        "B": B, "T": T, "d": d, "L": L, "heads": H, "dHead": d // H, "V": V,
        "gpt2Vocab": LAB33_PRINTED["gpt2_vocab"],
        "params": total,
        "wte": wte, "wpe": wpe, "block": block, "blocks": blocks, "lnf": lnf,
        "pctWte": round(100 * wte / total, 1), "pctWpe": round(100 * wpe / total, 1),
        "pctBlocks": round(100 * blocks / total, 1),
        "logitsNumbers": B * T * V,
        "logitsGB": round(B * T * V * 4 / 1e9, 2),
        "stories": LAB33_PRINTED["stories"],
        "trainStories": LAB33_PRINTED["train_stories"],
        "valStories": LAB33_PRINTED["val_stories"],
        "trainTokens": data["train_tokens"], "valTokens": data["val_tokens"],
        "trainMB": round(data["train_tokens"] * 2 / 1e6, 1),
        "mbSlice": data["bytes"] // 1_000_000,
        "steps": tr["steps"], "warmup": tr["warmup"], "maxLr": tr["max_lr"],
        "minLrRatio": tr["min_lr_ratio"], "clip": tr["grad_clip"], "weightDecay": tr["weight_decay"],
        "evalEvery": tr["eval_every"], "evalWindows": tr["eval_windows"],
        "tokensPerStep": tr["tokens_per_step"],
        "tokensSeen": int(last["tokens_seen"]),
        "passes": round(int(last["tokens_seen"]) / data["train_tokens"], 2),
        "logV": round(math.log(V), 4),
        "unigram": LAB33_PRINTED["unigram_loss"],
        "trainLossFinal": round(float(last["train_loss"]), 2),
        "valLossFinal": round(float(last["val_loss"]), 2),
        "valLossAll": round(val_all, 2),
        "perplexity": round(math.exp(val_all), 1),
        "elapsedS": round(float(last["elapsed_s"])),
        "flopsPerToken": 6 * matmul_weights + 12 * L * d * T,
        "machine": cfg["machine"],
    }


def build_ch_3_3_01() -> Path:
    f = _lab33_facts()
    keys = ["V", "gpt2Vocab", "stories", "trainTokens", "valTokens", "mbSlice", "B", "T", "L", "d",
            "clip", "logV", "valLossAll", "perplexity", "params", "elapsedS", "steps", "warmup"]
    out = BOOK_DIR / "vol-3/diagrams/ch-3-3-01.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-3-3-tinygpt/config.json", "data/lab-3-3-tinygpt/loss-curves-reference.csv",
                     "data/lab-3-3-tinygpt/final-eval-reference.csv"],
        **{k: f[k] for k in keys},
    })
    return out


def build_ch_3_3_02() -> Path:
    f = _lab33_facts()
    keys = ["B", "T", "d", "L", "heads", "dHead", "V", "params", "wte", "wpe", "block", "blocks", "lnf",
            "pctWte", "pctWpe", "pctBlocks", "logitsNumbers", "logitsGB"]
    out = BOOK_DIR / "vol-3/diagrams/ch-3-3-02.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-3-3-tinygpt/config.json"],
        **{k: f[k] for k in keys},
    })
    return out


def build_ch_3_3_03() -> Path:
    f = _lab33_facts()
    keys = ["stories", "trainStories", "valStories", "trainTokens", "valTokens", "trainMB", "mbSlice", "T", "B"]
    out = BOOK_DIR / "vol-3/diagrams/ch-3-3-03.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-3-3-tinygpt/config.json"],
        **{k: f[k] for k in keys},
        "storyTokens": LAB33_ILLUSTRATION["story_tokens"],
        "windowTokens": LAB33_ILLUSTRATION["window_tokens"],
    })
    return out


def build_ch_3_3_04() -> Path:
    f = _lab33_facts()
    rows = [r for r in read_csv_path(LAB33 / "lr-schedule.csv") if r["setting"] == "reference"]
    quick = [r for r in read_csv_path(LAB33 / "lr-schedule.csv") if r["setting"] == "quick"]
    cfg_q = json.loads((LAB33 / "config.json").read_text(encoding="utf-8"))["quick"]["training"]
    by_step = {int(r["step"]): float(r["lr"]) for r in rows}

    def lr_at(s: int) -> float:
        # the schedule of Ch 3.3: linear warm-up, then a cosine to min_lr_ratio * max_lr
        if s < f["warmup"]:
            return f["maxLr"] * (s + 1) / f["warmup"]
        p = (s - f["warmup"]) / (f["steps"] - f["warmup"])
        return f["maxLr"] * (f["minLrRatio"] + (1 - f["minLrRatio"]) * 0.5 * (1 + math.cos(math.pi * p)))

    # the CSV stores every 10th step: check the formula against it, then use it for step 7,999
    for s_, v in by_step.items():
        assert math.isclose(lr_at(s_), v, rel_tol=1e-9), (s_, v, lr_at(s_))
    marks = [0, f["warmup"], f["steps"] // 2, f["steps"] - 1]
    by_step.update({s_: lr_at(s_) for s_ in marks if s_ not in by_step})
    out = BOOK_DIR / "vol-3/diagrams/ch-3-3-04.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-3-3-tinygpt/lr-schedule.csv", "data/lab-3-3-tinygpt/config.json"],
        "steps": f["steps"], "warmup": f["warmup"], "maxLr": f["maxLr"], "minLrRatio": f["minLrRatio"],
        "clip": f["clip"], "weightDecay": f["weightDecay"], "B": f["B"], "T": f["T"],
        "evalEvery": f["evalEvery"], "evalWindows": f["evalWindows"],
        "step": [int(r["step"]) for r in rows],
        "lr": [float(r["lr"]) for r in rows],
        "marks": [{"step": s, "lr": by_step[s]} for s in marks],
        "quickSteps": cfg_q["steps"], "quickWarmup": cfg_q["warmup"],
        "quickStep": [int(r["step"]) for r in quick],
        "quickLr": [float(r["lr"]) for r in quick],
    })
    return out


def build_ch_3_3_05() -> Path:
    f = _lab33_facts()
    rows = read_csv_path(LAB33 / "loss-curves-reference.csv")
    samples = json.loads((LAB33 / "samples.json").read_text(encoding="utf-8"))["reference"]
    last = rows[-1]
    out = BOOK_DIR / "vol-3/diagrams/ch-3-3-05.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-3-3-tinygpt/loss-curves-reference.csv", "data/lab-3-3-tinygpt/samples.json",
                     "data/lab-3-3-tinygpt/config.json"],
        "step": [int(r["step"]) for r in rows],
        "trainLoss": [round(float(r["train_loss"]), 4) for r in rows],
        "valLoss": [round(float(r["val_loss"]), 4) for r in rows],
        "trainFinal": f"{float(last['train_loss']):.2f}",
        "valFinal": f"{float(last['val_loss']):.2f}",
        "logV": f["logV"], "unigram": f["unigram"],
        "sampleSteps": sorted(int(k) for k in samples["checkpoints"]),
        "tokensSeen": f["tokensSeen"], "passes": f["passes"], "elapsedS": f["elapsedS"],
        "machine": "RTX 3060",
    })
    return out


def build_ch_3_3_06() -> Path:
    f = _lab33_facts()
    rows = read_csv_path(LAB33 / "tokens-per-second.csv") + read_csv_path(LAB33 / "tokens-per-second-cuda.csv")
    out_rows = []
    for r in rows:
        mach, dev, dt, b = r["machine"], r["device"], r["dtype"], int(r["batch"])
        if "RTX 3060" in mach and dev == "cuda":
            label, group = f"RTX 3060 · {dt} · batch {b}", "RTX 3060 GPU"
        elif "Apple" in mach and dev == "mps":
            label, group = f"Apple M1 GPU (mps) · {dt} · batch {b}", "Apple M1 GPU"
        elif "Apple" in mach:
            label, group = f"Apple M1 CPU · {dt} · batch {b}", "CPU"
        else:
            label, group = f"ai VM CPU (10 vCPU) · {dt} · batch {b}", "CPU"
        out_rows.append({
            "label": label, "group": group, "tokensPerS": int(r["tokens_per_s"]),
            "gflops": int(r["gflops"]), "load": float(r["load_1min"]),
        })
    out_rows.sort(key=lambda r: -r["tokensPerS"])
    out = BOOK_DIR / "vol-3/diagrams/ch-3-3-06.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-3-3-tinygpt/tokens-per-second.csv", "data/lab-3-3-tinygpt/tokens-per-second-cuda.csv",
                     "data/lab-3-3-tinygpt/config.json"],
        "rows": out_rows,
        "flopsPerToken": f["flopsPerToken"],
    })
    return out


def build_lab_3_3_01() -> Path:
    f = _lab33_facts()
    quick_rows = read_csv_path(LAB33 / "loss-curves-quick.csv")
    cfg = json.loads((LAB33 / "config.json").read_text(encoding="utf-8"))
    ckpt = LAB33 / "tinygpt-reference.pt"
    out = BOOK_DIR / "vol-3/diagrams/lab-3-3-01.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-3-3-tinygpt/config.json", "data/lab-3-3-tinygpt/loss-curves-quick.csv",
                     "data/lab-3-3-tinygpt/loss-curves-reference.csv", "data/lab-3-3-tinygpt/tinygpt-reference.pt"],
        "trainTokensM": round(f["trainTokens"] / 1e6, 1),
        "quickSteps": cfg["quick"]["training"]["steps"],
        "quickMinutes": round(float(quick_rows[-1]["elapsed_s"]) / 60),
        "refSteps": f["steps"],
        "refMinutes": round(f["elapsedS"] / 60),
        "checkpointMB": round(ckpt.stat().st_size / 1e6, 1),
    })
    return out


LAB42 = DATA_DIR / "lab-4-2-cuda"


def build_ch_4_2_06() -> Path:
    """Achieved GFLOP/s of naive, tiled and cuBLAS matmul (Lab 4.2, RTX 3060 float32)."""
    rows = read_csv_path(LAB42 / "matmul-kernels.csv")
    ncu_rows = {r["case"]: r for r in read_csv_path(LAB42 / "ncu.csv")}

    order = [
        ("cublas", "cuBLAS"),
        ("tiled_16", "tiled_16"),
        ("tiled_32", "tiled_32"),
        ("naive_coalesced", "naive_coalesced"),
        ("naive_strided", "naive_strided"),
    ]
    by_kernel: dict[str, list[dict[str, float | int]]] = {}
    all_sizes: set[int] = set()
    for r in rows:
        n = int(r["n"])
        all_sizes.add(n)
        by_kernel.setdefault(r["kernel"], []).append({
            "n": n,
            "ms": float(r["ms"]),
            "gflops": float(r["gflops"]),
            "max_abs_err": float(r["max_abs_err"]),
        })

    for pts in by_kernel.values():
        pts.sort(key=lambda p: p["n"])

    base_4096 = next(p["gflops"] for p in by_kernel["naive_strided"] if p["n"] == 4096)
    coal_4096 = next(p["gflops"] for p in by_kernel["naive_coalesced"] if p["n"] == 4096)
    t16_4096 = next(p["gflops"] for p in by_kernel["tiled_16"] if p["n"] == 4096)
    cublas_4096 = next(p["gflops"] for p in by_kernel["cublas"] if p["n"] == 4096)

    series = []
    for kid, label in order:
        pts = by_kernel[kid]
        last = pts[-1]
        ratio = last["gflops"] / base_4096
        ratio_label = f"{ratio:.1f}×" if ratio >= 10 else f"{ratio:.2f}×"
        entry: dict = {
            "id": kid,
            "label": label,
            "finalGflops": last["gflops"],
            "finalLabel": f"{last['gflops']:,.1f}",
            "speedupLabel": ratio_label,
            "points": pts,
        }
        if kid == "tiled_32":
            entry["note"] = f"{float(ncu_rows['tiled_32']['occupancy_pct']):.1f} % occ."
        series.append(entry)

    out = BOOK_DIR / "vol-4/diagrams/ch-4-2-06.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-4-2-cuda/matmul-kernels.csv", "data/lab-4-2-cuda/ncu.csv"],
        "sizes": sorted(all_sizes),
        "coalescingSpeedup": f"{coal_4096 / base_4096:.2f}×",
        "cublasVsTiled16": f"{cublas_4096 / t16_4096:.1f}×",
        "series": series,
    })
    return out


def build_lab_4_2_01() -> Path:
    """Lab 4.2 'what you will build': measured RTX 3060 badges read from saved CSVs."""
    transfers = {r["transfer"]: float(r["gbs"]) for r in read_csv_path(LAB42 / "transfers.csv")}
    vadd = {r["impl"]: r for r in read_csv_path(LAB42 / "vector-add.csv")}
    mm = {(r["kernel"], int(r["n"])): float(r["gflops"]) for r in read_csv_path(LAB42 / "matmul-kernels.csv")}
    corr = {(r["kernel"], int(r["n"])): float(r["max_abs_err"]) for r in read_csv_path(LAB42 / "correctness.csv")}
    div = {r["mode"]: float(r["ms"]) for r in read_csv_path(LAB42 / "divergence.csv")}
    ncu = {r["case"]: r for r in read_csv_path(LAB42 / "ncu.csv")}

    out = BOOK_DIR / "vol-4/diagrams/lab-4-2-01.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": [
            "data/lab-4-2-cuda/transfers.csv",
            "data/lab-4-2-cuda/vector-add.csv",
            "data/lab-4-2-cuda/matmul-kernels.csv",
            "data/lab-4-2-cuda/correctness.csv",
            "data/lab-4-2-cuda/divergence.csv",
            "data/lab-4-2-cuda/ncu.csv",
        ],
        "h2dPageable": f"{transfers['host_to_device_pageable']:.1f}",
        "h2dPinned": f"{transfers['host_to_device_pinned']:.1f}",
        "d2dCopy": f"{transfers['device_to_device_copy']:.1f}",
        "vaddGbs": f"{float(vadd['cuda_vector_add_t256']['gbs']):.1f}",
        "torchAddGbs": f"{float(vadd['torch_add']['gbs']):.1f}",
        "vaddErr": f"{float(vadd['cuda_vector_add_t256']['max_abs_err']):.1f}",
        "strided4096": f"{mm[('naive_strided', 4096)]:,.1f}",
        "coalesced4096": f"{mm[('naive_coalesced', 4096)]:,.1f}",
        "coalescedSpeedup": f"{mm[('naive_coalesced', 4096)] / mm[('naive_strided', 4096)]:.2f}×",
        "tiled16_4096": f"{mm[('tiled_16', 4096)]:,.1f}",
        "tiled32_4096": f"{mm[('tiled_32', 4096)]:,.1f}",
        "cublas4096": f"{mm[('cublas', 4096)]:,.1f}",
        "err300": f"{corr[('tiled_16', 300)]:.1e}".replace("e-0", "e-"),
        "divSlowdown": f"{div['divergent_even_odd_lane'] / div['aligned_by_block']:.2f}×",
        "sectorsStart": f"{float(ncu['naive_strided']['global_ld_sectors_m']):,.0f} M",
        "sectorsEnd": f"{float(ncu['cublas']['global_ld_sectors_m']):.1f} M",
        "occTiled16": f"{float(ncu['tiled_16']['occupancy_pct']):.1f}",
        "occTiled32": f"{float(ncu['tiled_32']['occupancy_pct']):.1f}",
        "occCublas": f"{float(ncu['cublas']['occupancy_pct']):.1f}",
    })
    return out






# ---------------------------------------------------------------------------------------------------------------
# Vol 6 · Ch 6.1 and Lab 6.1: the serving model (data/models.json) and the Lab 6.1 CSVs (RTX 3060, float16).
# Nothing below is typed by hand except the schematic prompt of ch-6-1-03 (in the .jsx) and the 7a playground
# counts, which have no CSV (see lab61_playgrounds). Cross-checks (assert) stop the build if a CSV and the
# formula in Ch 6.1 ever disagree.
# ---------------------------------------------------------------------------------------------------------------
LAB61 = "lab-6-1-kvcache"
VOL6_DIAGRAMS = BOOK_DIR / "vol-6/diagrams"
VOL6_EXPLORERS = BOOK_DIR / "vol-6/explorers"


def load_models() -> dict:
    return json.loads((DATA_DIR / "models.json").read_text(encoding="utf-8"))


def lab61_facts() -> dict:
    """The serving model's shape, the KV-cache formula, and the headline measurements the Ch 6.1 diagrams quote."""
    m = load_models()["serving_model"]
    a = m["architecture"]
    layers, q_heads, kv_heads, head_dim = a["layers"], a["q_heads"], a["kv_heads"], a["head_dim"]
    weights = m["weights_bytes_fp16"]
    params = m["parameters"]
    assert weights == params * 2
    body = params - a["vocab_size"] * a["hidden_size"]  # parameters without the embedding matrix
    f41 = lab41_facts()
    bw = f41["bestBandwidthGBs"]
    per_tok = 2 * layers * kv_heads * head_dim * 2
    per_tok_mha = 2 * layers * q_heads * head_dim * 2

    kvb = read_csv(f"{LAB61}/kv-bytes.csv")
    for r in kvb:
        assert int(r["measured_bytes"]) == int(r["formula_bytes"]) == per_tok * int(r["tokens"]) * int(r["batch"])
        assert int(r["if_every_head_had_kv_bytes"]) == per_tok_mha * int(r["tokens"]) * int(r["batch"])

    tpt = read_csv(f"{LAB61}/time-per-token.csv")
    cache_ms = [float(r["ms"]) for r in tpt if r["mode"] == "cache" and r["step"] != "0"]
    median = statistics.median(cache_ms)
    ttft = {int(r["prompt_tokens"]): r for r in read_csv(f"{LAB61}/ttft.csv")}
    t4096 = ttft[4096]
    ceiling_ms = weights / (bw * 1e9) * 1000
    coef = 2 * body / weights
    return {
        "layers": layers,
        "dModel": a["hidden_size"],
        "qHeads": q_heads,
        "kvHeads": kv_heads,
        "headDim": head_dim,
        "vocab": a["vocab_size"],
        "parameters": params,
        "weightsBytes": weights,
        "bodyParameters": body,
        "kvPerToken": per_tok,
        "kvPerTokenMha": per_tok_mha,
        "kvRatio": per_tok_mha // per_tok,
        "bandwidthGBs": bw,
        "ridgeFp16": f41["ridgeMeasuredFp16"],
        "ceilingMs": round(ceiling_ms, 2),
        "ceilingTokPerS": round(1000 / ceiling_ms, 1),
        "flopPerBytePerToken": round(coef, 2),
        "ridgePromptTokens": round(f41["ridgeMeasuredFp16"] / coef),
        "decodeMedianMs": round(median, 2),
        "decodeTokPerS": round(1000 / median),
        "ttft4096Ms": round(float(t4096["ttft_ms"]), 2),
        "prefillTokPerS4096": int(float(t4096["prefill_tokens_per_s"]) + 0.5),
        "ttft4096PerDecodeStep": round(float(t4096["ttft_ms"]) / median),
    }


def half_up(x: float, places: int = 2) -> float:
    """Round half up on the CSV's decimal text (16.455 -> 16.46), the way the chapter prints it."""
    q = Decimal(1).scaleb(-places)
    return float(Decimal(repr(x)).quantize(q, rounding=ROUND_HALF_UP))


def _lab61_src(*names: str) -> list[str]:
    return [f"data/{LAB61}/{n}" for n in names]


def build_ch_6_1_01() -> Path:
    f = lab61_facts()
    keys = ["layers", "kvHeads", "headDim", "weightsBytes", "kvPerToken", "ceilingMs", "ceilingTokPerS",
            "decodeMedianMs", "decodeTokPerS", "ttft4096Ms"]
    out = VOL6_DIAGRAMS / "ch-6-1-01.props.json"
    write_json(out, {"_generated_by": "data/make-props.py",
                     "_sources": ["data/models.json", f"data/{LAB41}/bandwidth.csv"] + _lab61_src("kv-bytes.csv", "time-per-token.csv", "ttft.csv"),
                     "facts": {k: f[k] for k in keys}})
    return out


def build_ch_6_1_02() -> Path:
    f = lab61_facts()
    keys = ["dModel", "weightsBytes", "bandwidthGBs", "ridgeFp16", "flopPerBytePerToken", "ridgePromptTokens",
            "ceilingMs", "ceilingTokPerS", "ttft4096Ms", "prefillTokPerS4096"]
    out = VOL6_DIAGRAMS / "ch-6-1-02.props.json"
    write_json(out, {"_generated_by": "data/make-props.py",
                     "_sources": ["data/models.json", f"data/{LAB41}/bandwidth.csv", f"data/{LAB41}/matmul.csv"] + _lab61_src("ttft.csv"),
                     "facts": {k: f[k] for k in keys}})
    return out


def build_ch_6_1_03() -> Path:
    f = lab61_facts()
    tpt = read_csv(f"{LAB61}/time-per-token.csv")
    nc = [r for r in tpt if r["mode"] == "no_cache"]
    ca = [r for r in tpt if r["mode"] == "cache"]
    positions_nc = sum(int(r["context_tokens"]) for r in nc)
    positions_c = int(ca[0]["context_tokens"]) + (len(ca) - 1)
    assert positions_c == int(ca[-1]["context_tokens"])
    tot_nc = sum(float(r["ms"]) for r in nc) / 1000
    tot_c = sum(float(r["ms"]) for r in ca) / 1000
    out = VOL6_DIAGRAMS / "ch-6-1-03.props.json"
    write_json(out, {"_generated_by": "data/make-props.py", "_sources": _lab61_src("time-per-token.csv"),
                     "measured": {
                         "promptTokens": int(nc[0]["context_tokens"]),
                         "newTokens": len(nc),
                         "positionsNoCache": positions_nc,
                         "positionsCache": positions_c,
                         "positionsRatio": round(positions_nc / positions_c),
                         "totalNoCacheS": round(tot_nc, 2),
                         "totalCacheS": round(tot_c, 2),
                         "speedup": round(tot_nc / tot_c, 1),
                         "decodeMedianMs": f["decodeMedianMs"],
                     }})
    return out


def build_ch_6_1_04() -> Path:
    f = lab61_facts()
    kvb = read_csv(f"{LAB61}/kv-bytes.csv")
    ex = next(r for r in kvb if r["batch"] == "1" and r["tokens"] == "4096")
    out = VOL6_DIAGRAMS / "ch-6-1-04.props.json"
    write_json(out, {"_generated_by": "data/make-props.py", "_sources": ["data/models.json"] + _lab61_src("kv-bytes.csv"),
                     "model": {k: f[k] for k in ["layers", "qHeads", "kvHeads", "headDim", "kvPerToken", "kvPerTokenMha", "kvRatio"]},
                     "example": {"tokens": int(ex["tokens"]), "batch": int(ex["batch"]), "bytes": int(ex["measured_bytes"]),
                                 "mib": int(ex["measured_bytes"]) // 1048576,
                                 "formulaBytes": int(ex["formula_bytes"])}})
    return out


def build_ch_6_1_05() -> Path:
    f = lab61_facts()
    tpt = read_csv(f"{LAB61}/time-per-token.csv")
    nc = [r for r in tpt if r["mode"] == "no_cache"]
    ca = [r for r in tpt if r["mode"] == "cache"]
    nc_at = {int(r["context_tokens"]): float(r["ms"]) for r in nc}
    ca_at = {int(r["context_tokens"]): float(r["ms"]) for r in ca if r["step"] != "0"}
    last = int(nc[-1]["context_tokens"])
    marks = [33, 128, 129, 160, 288, last]
    tot_nc = sum(float(r["ms"]) for r in nc) / 1000
    tot_c = sum(float(r["ms"]) for r in ca) / 1000
    out = VOL6_DIAGRAMS / "ch-6-1-05.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py", "_sources": _lab61_src("time-per-token.csv"),
        "noCache": [[int(r["context_tokens"]), round(float(r["ms"]), 3)] for r in nc],
        "cache": [[int(r["context_tokens"]), round(float(r["ms"]), 3)] for r in ca if r["step"] != "0"],
        "prefill": {"context": int(ca[0]["context_tokens"]), "ms": round(float(ca[0]["ms"]), 2)},
        "cacheMedianMs": f["decodeMedianMs"],
        "noCacheMarks": [{"context": c, "ms": round(nc_at[c], 2)} for c in marks],
        "lastContext": last,
        "ratioAtLast": round(nc_at[last] / ca_at[last], 1),
        "totalNoCacheS": round(tot_nc, 2),
        "totalCacheS": round(tot_c, 2),
        "speedup": round(tot_nc / tot_c, 1),
    })
    return out


def build_ch_6_1_06() -> Path:
    f = lab61_facts()
    rows = read_csv(f"{LAB61}/ttft.csv")
    last = rows[-1]
    by = {int(r["prompt_tokens"]): r for r in rows}
    peak = max(rows, key=lambda r: float(r["prefill_tokens_per_s"]))
    tflops = float(last["flop"]) / (float(last["compute_ms_at_measured_peak"]) / 1000) / 1e12
    pct = lambda n: round(100 * float(by[n]["compute_ms_at_measured_peak"]) / float(by[n]["ttft_ms"]))
    out = VOL6_DIAGRAMS / "ch-6-1-06.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py", "_sources": _lab61_src("ttft.csv", "time-per-token.csv"),
        "rows": [{"tokens": int(r["prompt_tokens"]), "ttftMs": float(r["ttft_ms"]), "tokPerS": float(r["prefill_tokens_per_s"]),
                  "computeMs": float(r["compute_ms_at_measured_peak"])} for r in rows],
        "weightReadMs": float(rows[0]["weight_read_ms"]),
        "decodeMedianMs": f["decodeMedianMs"],
        "computeTflops": round(tflops, 2),
        "bodyParameters": f["bodyParameters"],
        "bandwidthGBs": f["bandwidthGBs"],
        "stepsAt4096": f["ttft4096PerDecodeStep"],
        "pctOfComputeFloor": {"4096": pct(4096), "16384": pct(16384)},
        "peakTokPerS": {"tokens": int(peak["prompt_tokens"]), "value": int(float(peak["prefill_tokens_per_s"]) + 0.5)},
    })
    return out


def build_ch_6_1_07() -> Path:
    f = lab61_facts()
    bw = f["bandwidthGBs"]
    w = f["weightsBytes"]
    rows = read_csv(f"{LAB61}/decode-vs-context.csv")
    kern = read_csv(f"{LAB61}/decode-kernels.csv")
    big = rows[-1]
    small = rows[0]
    kv_big = int(big["kv_bytes"])

    def kernel_ms(cache: str, ctx: str, needle: str) -> float:
        return next(float(r["total_ms"]) for r in kern if r["cache"] == cache and r["context_tokens"] == ctx and needle in r["kernel"])

    growth = round(float(big["gpu_busy_ms"]) - float(small["gpu_busy_ms"]), 2)
    cat = round(kernel_ms("growing", big["context_tokens"], "CatArrayBatchedCopy"), 2)
    attn = round(kernel_ms("growing", big["context_tokens"], "flash_fwd_splitkv"), 2)
    issue = [float(r["cpu_issue_ms"]) for r in rows]
    out = VOL6_DIAGRAMS / "ch-6-1-07.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py", "_sources": ["data/models.json", f"data/{LAB41}/bandwidth.csv"] + _lab61_src("decode-vs-context.csv", "decode-kernels.csv"),
        "rows": [{"tokens": int(r["context_tokens"]), "kvMiB": int(r["kv_bytes"]) / 1048576, "eagerMs": float(r["eager_ms"]),
                  "gpuBusyMs": half_up(float(r["gpu_busy_ms"])), "graphMs": float(r["graph_ms"]),
                  "ceilingMs": round((w + int(r["kv_bytes"])) / (bw * 1e9) * 1000, 4)} for r in rows],
        "kernelsPerStep": int(big["kernels_per_step"]),
        "issueMsRange": [round(min(issue)), round(max(issue))],
        "growth": {"totalMs": growth, "catMs": cat, "attnMs": attn, "otherMs": round(growth - cat - attn, 2),
                   "catFormulaMs": round(2 * kv_big / (bw * 1e9) * 1000, 2),
                   "attnFormulaMs": round(kv_big / (bw * 1e9) * 1000, 2),
                   "kvBytes": kv_big},
        "staticAttnMs": round(kernel_ms("static", big["context_tokens"], "fmha_cutlassF"), 1),
        "growingAttnMs": attn,
        "graphFromTokens": 4096,
        "bandwidthGBs": bw,
        "weightsBytes": w,
    })
    return out


def build_ch_6_1_08() -> Path:
    f = lab61_facts()
    vram = int(lab41_specs()["vram_bytes"])
    oom = read_csv(f"{LAB61}/oom.csv")
    kv = [r for r in oom if r["kind"] == "kv_cache_batch"]
    sc = [r for r in oom if r["kind"] == "all_position_logits"]
    free = int(kv[0]["free_bytes"])
    assert all(int(r["free_bytes"]) == free for r in kv)
    seq = 4096 * f["kvPerToken"]
    for r in kv:
        assert int(r["kv_bytes"]) == seq * int(r["batch"])
    score_per_tok = f["vocab"] * 2
    for r in sc:
        assert int(r["kv_bytes"]) == score_per_tok * int(r["tokens_total"])
    score_free = int(sc[0]["free_bytes"])
    out = VOL6_DIAGRAMS / "ch-6-1-08.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py", "_sources": ["data/models.json", f"data/{LAB41}/specs.csv"] + _lab61_src("oom.csv", "kv-bytes.csv"),
        "vramBytes": vram,
        "weightsBytes": f["weightsBytes"],
        "freeBytes": free,
        "driverBytes": vram - f["weightsBytes"] - free,
        "seqBytes": seq,
        "predictedMaxSequences": round(free / seq, 1),
        "arithmeticFitSequences": 64,
        "measured": [{"batch": int(r["batch"]), "bytes": int(r["kv_bytes"]), "fits": r["fits"] == "True"} for r in kv],
        "scoreBytesPerToken": score_per_tok,
        "scoreFreeBytes": score_free,
        "predictedScoreBreakTokens": int(score_free // score_per_tok),
        "scoreMeasured": [{"tokens": int(r["tokens_total"]), "bytes": int(r["kv_bytes"]), "fits": r["fits"] == "True"} for r in sc],
    })
    return out


def lab61_playgrounds() -> dict:
    """7b and 7c come from CSVs; 7a (a discarded cache copy: 12 distinct tokens in 40) has only printed output: data/lab-6-1-kvcache/failure-7a-output.txt."""
    pb = read_csv(f"{LAB61}/position-bug.csv")[0]
    oom = read_csv(f"{LAB61}/oom.csv")
    ok = [int(r["batch"]) for r in oom if r["kind"] == "kv_cache_batch" and r["fits"] == "True"]
    bad = [int(r["batch"]) for r in oom if r["kind"] == "kv_cache_batch" and r["fits"] != "True"]
    big = max((r for r in oom if r["kind"] == "all_position_logits"), key=lambda r: int(r["tokens_total"]))
    return {
        "a": {"distinctBuggy": 12, "ofTokens": 40, "source": "Lab 6.1 page, failure playground 7a (no CSV)"},
        "b": {"equalTokens": int(pb["equal_tokens"]), "ofTokens": int(pb["new_tokens"])},
        "c": {"failBatch": min(bad), "largestFitBatch": max(ok), "scoreTokens": int(big["tokens_total"])},
    }


def build_lab_6_1_01() -> Path:
    f = lab61_facts()
    c = build_ch_6_1_03_data()
    rows = read_csv(f"{LAB61}/decode-vs-context.csv")
    r16 = rows[0]
    out = VOL6_DIAGRAMS / "lab-6-1-01.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/models.json"] + _lab61_src("kv-bytes.csv", "time-per-token.csv", "ttft.csv", "decode-vs-context.csv", "oom.csv", "position-bug.csv"),
        "facts": {**{k: f[k] for k in ["layers", "kvHeads", "weightsBytes", "kvPerToken", "ceilingMs", "ceilingTokPerS", "ttft4096Ms"]},
                  "positionsNoCache": c["positionsNoCache"], "positionsCache": c["positionsCache"],
                  "loopMs": round(float(r16["eager_ms"])), "gpuBusyMs": round(float(r16["gpu_busy_ms"]), 1),
                  "graphMs": round(float(r16["graph_ms"]), 1), "kvBytesCheck": "measured = formula",
                  "maxPromptTokens": 16384},
        "playgrounds": lab61_playgrounds(),
    })
    return out


def build_ch_6_1_03_data() -> dict:
    tpt = read_csv(f"{LAB61}/time-per-token.csv")
    nc = [r for r in tpt if r["mode"] == "no_cache"]
    ca = [r for r in tpt if r["mode"] == "cache"]
    return {"positionsNoCache": sum(int(r["context_tokens"]) for r in nc),
            "positionsCache": int(ca[0]["context_tokens"]) + len(ca) - 1}


# KV-cache explorer: presets are the published configs in data/models.json, in the order of the Ch 6.1 spec.
KV_PRESET_ORDER = [
    ("qwen2.5-1.5b-instruct", "Qwen2.5-1.5B-Instruct (this book)", True),
    ("qwen2.5-0.5b-instruct", "Qwen2.5-0.5B-Instruct", True),
    ("qwen2.5-7b-instruct", "Qwen2.5-7B-Instruct", True),
    ("llama-2-7b", "Llama 2 7B", False),
    ("llama-3-8b", "Llama 3 8B", False),
    ("llama-2-70b", "Llama 2 70B", False),
    ("llama-3-70b", "Llama 3 70B", False),
]


def build_kv_cache_explorer() -> Path:
    models = load_models()["published_configs_for_kv_cache_presets"]
    vram = int(lab41_specs()["vram_bytes"])
    presets = []
    for key, label, qwen in KV_PRESET_ORDER:
        c = models[key]
        per_tok = 2 * c["layers"] * c["kv_heads"] * c["head_dim"] * 2
        assert per_tok == c["kv_bytes_per_token_fp16"], key
        assert c["parameters"] * 2 == c["weights_bytes_fp16_from_parameters"], key
        rev = c["rev"][:7]
        if qwen:
            src = f"{c['repo']} rev {rev}, config.json"
            if key == "qwen2.5-1.5b-instruct":
                src += "; the lab measures the cache of this model"
        elif key == "llama-2-7b":
            src = f"config.json of the ungated mirror {c['repo']} rev {rev}; Meta's published configuration. Not run here"
        else:
            src = f"config.json of the ungated mirror {c['repo']} rev {rev}. Not run here"
        presets.append({"id": key, "label": label, "layers": c["layers"], "qHeads": c["q_heads"], "kvHeads": c["kv_heads"],
                        "headDim": c["head_dim"], "parameters": c["parameters"], "source": src, "url": c["source"],
                        "runHere": qwen})
    gpus = [
        {"id": "rtx3060", "label": "12 GB RTX 3060", "bytes": vram, "note": f"driver: {vram:,} B"},
        {"id": "t4", "label": "16 GB T4", "bytes": 16 * 10**9, "note": "NVIDIA datasheet: 16 GB; not run here"},
        {"id": "a100", "label": "80 GB A100/H100", "bytes": 80 * 10**9, "note": "A100/H100 80 GB; not run here"},
    ]
    oom = read_csv(f"{LAB61}/oom.csv")
    kvrows = [r for r in oom if r["kind"] == "kv_cache_batch"]
    free = int(kvrows[0]["free_bytes"])
    weights = load_models()["serving_model"]["weights_bytes_fp16"]
    seq = 4096 * presets[0]["layers"] * 2 * presets[0]["kvHeads"] * presets[0]["headDim"] * 2
    lab = {
        "predictedSequences": round(free / seq, 1),
        "largestFit": max(int(r["batch"]) for r in kvrows if r["fits"] == "True"),
        "firstFail": min(int(r["batch"]) for r in kvrows if r["fits"] != "True"),
        "driverBytes": vram - weights - free,
        "tokensPerSequence": 4096,
    }
    out = VOL6_EXPLORERS / "kv-cache.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/models.json", f"data/{LAB41}/specs.csv"],
        "initialPreset": presets[0]["id"],
        "initialTokens": 4096,
        "initialBatch": 1,
        "initialBytes": 2,
        "quickTokens": [4096, 8192, 32768, 131072],
        "tokenRange": [128, 1048576],
        "batchRange": [1, 256],
        "byteOptions": [
            {"value": 4, "label": "4 (float32)"},
            {"value": 2, "label": "2 (float16/bfloat16)"},
            {"value": 1, "label": "1 (8-bit)"},
            {"value": 0.5, "label": "0.5 (4-bit)"},
        ],
        "weightBytesPerParameter": 2,
        "lab": lab,
        "gpus": gpus,
        "presets": presets,
    })
    return out


# ---------------------------------------------------------------------------------------------------------------
# Ch 6.2 / Lab 6.2. Measured numbers come from data/lab-6-2-batching/*.csv; model values are computed here from the
# fixed numbers of the chapter (weights, cache bytes per token, bandwidth, matrix speed). The only typed constants are
# the matrix speed measured in Lab 6.2's run (26.65 TFLOP/s, data/README.md row hand-loop-batch.csv) and the
# schematic lengths of ch-6-2-03; asserts stop the build if a CSV and the chapter's formulas ever disagree.
# ---------------------------------------------------------------------------------------------------------------
LAB62 = "lab-6-2-batching"
LAB62_TFLOPS = 26.65  # float16 matmul speed measured in the Lab 6.2 run (data/README.md, hand-loop-batch.csv)
LAB62_CACHE_T = 384  # tokens in each user's cache for the model curves: 256 prompt + half of a 256-token answer
LAB62_MIX_WEIGHTS = ([16, 32, 64, 128, 256, 512], [30, 25, 20, 15, 7, 3])  # notebooks/src/lab-6-2-batching.py
SCHEMATIC_LENGTHS = [3, 5, 9, 14, 4, 6, 7, 10]  # ch-6-2-03: schematic, not measured


def _lab62_src(*names: str) -> list[str]:
    return [f"data/{LAB62}/{n}" for n in names]


def lab62_mix_outputs() -> list[int]:
    """The 32 output lengths of the lab's mixed workload (random.Random(0), as the notebook draws them)."""
    import random

    out = random.Random(0).choices(LAB62_MIX_WEIGHTS[0], LAB62_MIX_WEIGHTS[1], k=32)
    svc = read_csv(f"{LAB62}/static-vs-continuous.csv")
    assert sum(out) == int(svc[0]["useful_tokens"]) == 3392
    return out


def lab62_model() -> dict:
    """The roofline model of Ch 6.2 part 1 (a model, not a measurement)."""
    f = lab61_facts()
    weights, params, per_tok, bw = f["weightsBytes"], f["parameters"], f["kvPerToken"], f["bandwidthGBs"]
    t = LAB62_CACHE_T
    mem = lambda b: (weights + b * t * per_tok) / (bw * 1e9) * 1000
    comp = lambda b: b * 2 * params / (LAB62_TFLOPS * 1e12) * 1000
    weight_ms = weights / (bw * 1e9) * 1000
    user_ms = comp(1)
    # where the arithmetic alone equals the weight read, and where the two curves themselves cross
    b_weights = weight_ms / user_ms
    b_cross = weight_ms / (user_ms - t * per_tok / (bw * 1e9) * 1000)
    return {"mem": mem, "comp": comp, "weightMs": weight_ms, "userComputeMs": user_ms, "bWeights": b_weights,
            "bCross": b_cross, "t": t}


def build_ch_6_2_01() -> Path:
    f = lab61_facts()
    conc = {int(r["concurrency"]): r for r in read_csv(f"{LAB62}/concurrency.csv")}
    svc = {r["method"]: r for r in read_csv(f"{LAB62}/static-vs-continuous.csv")}
    cont = float(svc["vLLM, continuous (8 in flight)"]["useful_tokens_per_s"])
    waves = float(svc["vLLM, waves of 8 (wait for the slowest)"]["useful_tokens_per_s"])
    out = VOL6_DIAGRAMS / "ch-6-2-01.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py", "_sources": _lab62_src("concurrency.csv", "static-vs-continuous.csv") + ["data/models.json"],
        "weightReadMs": round(f["weightsBytes"] / (f["bandwidthGBs"] * 1e9) * 1000, 2),
        "oneUserTokPerS": int(float(conc[1]["throughput_tokens_per_s"]) + 0.5),
        "users64": 64,
        "users64TokPerS": float(conc[64]["throughput_tokens_per_s"]),
        "continuousOverWaves": round(cont / waves, 2),
    })
    return out


def build_ch_6_2_02() -> Path:
    f = lab61_facts()
    m = lab62_model()
    hand = read_csv(f"{LAB62}/hand-loop-batch.csv")
    for r in hand:  # the CSV's own roofline column is the same model at its own cache length: weights + cache bytes
        b = int(r["batch"])
        assert abs(float(r["roofline_step_ms"]) - max((f["weightsBytes"] + int(r["kv_cache_bytes"])) / (f["bandwidthGBs"] * 1e9) * 1000,
                                                       m["comp"](b))) < 0.002, b
    bs = [1, 2, 4, 8, 16, 32, 64, 128]
    first, last = hand[0], hand[-1]
    out = VOL6_DIAGRAMS / "ch-6-2-02.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py", "_sources": _lab62_src("hand-loop-batch.csv") + ["data/models.json"],
        "weightsBytes": f["weightsBytes"], "parameters": f["parameters"], "kvPerToken": f["kvPerToken"],
        "bandwidthGBs": f["bandwidthGBs"], "tflops": LAB62_TFLOPS, "cacheTokens": m["t"],
        "weightReadMs": round(m["weightMs"], 2),
        "userComputeMs": round(m["userComputeMs"], 3),
        "userCacheMB": round(m["t"] * f["kvPerToken"] / 1e6, 1),
        "model": [{"b": b, "memMs": round(m["mem"](b), 2), "compMs": round(m["comp"](b), 2)} for b in bs],
        "bAtWeights": round(m["bWeights"]),
        "bCross": round(m["bCross"]),
        "measured": [{"b": int(r["batch"]), "stepMs": float(r["step_ms"])} for r in hand],
        "stepRatio64": round(float(last["step_ms"]) / float(first["step_ms"]), 2),
        "tokenRatio64": round(float(last["tokens_per_s"]) / float(first["tokens_per_s"]), 1),
    })
    return out


def lab62_schedules(lengths: list[int], slots: int = 4) -> dict:
    """Step-by-step schedules of the schematic requests (arithmetic on the lengths)."""
    static, t = [], 0
    for i in range(0, len(lengths), slots):
        batch = lengths[i:i + slots]
        for j, n in enumerate(batch):
            static.append({"req": i + j, "slot": j, "start": t, "len": n, "batchEnd": t + max(batch)})
        t += max(batch)
    static_total = t
    cont, free_at = [], [0] * slots
    for i, n in enumerate(lengths):
        slot = min(range(slots), key=lambda k: free_at[k])
        cont.append({"req": i, "slot": slot, "start": free_at[slot], "len": n})
        free_at[slot] += n
    return {"static": static, "staticSteps": static_total, "continuous": cont, "continuousSteps": max(free_at)}


def build_ch_6_2_03() -> Path:
    svc = {r["method"]: r for r in read_csv(f"{LAB62}/static-vs-continuous.csv")}
    mix = lab62_mix_outputs()
    slot_steps = sum(8 * max(mix[i:i + 8]) for i in range(0, 32, 8))
    useful = int(svc["vLLM, continuous (8 in flight)"]["useful_tokens"])
    assert round(useful / slot_steps, 3) == float(svc["vLLM, waves of 8 (wait for the slowest)"]["slot_utilisation"])
    sched = lab62_schedules(SCHEMATIC_LENGTHS)
    useful_s = sum(SCHEMATIC_LENGTHS)
    cont = float(svc["vLLM, continuous (8 in flight)"]["useful_tokens_per_s"])
    waves = float(svc["vLLM, waves of 8 (wait for the slowest)"]["useful_tokens_per_s"])
    out = VOL6_DIAGRAMS / "ch-6-2-03.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py", "_sources": _lab62_src("static-vs-continuous.csv"),
        "slots": 4, "lengths": SCHEMATIC_LENGTHS, "schedule": sched,
        "staticPct": round(100 * useful_s / (4 * sched["staticSteps"]), 1),
        "continuousPct": round(100 * useful_s / (4 * sched["continuousSteps"]), 1),
        "usefulSteps": useful_s,
        "bars": [
            {"label": "hand loop, static batches of 8", "tokPerS": float(svc["hand loop, static batches of 8"]["useful_tokens_per_s"]), "engine": "hand loop"},
            {"label": "vLLM, waves of 8", "tokPerS": waves, "engine": "vLLM"},
            {"label": "vLLM, continuous, 8 in flight", "tokPerS": cont, "engine": "vLLM"},
        ],
        "ratio": round(cont / waves, 2),
        "usefulTokens": useful, "slotSteps": slot_steps, "slotPct": round(100 * useful / slot_steps, 1),
    })
    return out


def build_ch_6_2_04() -> Path:
    f = lab61_facts()
    waste = read_csv(f"{LAB62}/paging-waste.csv")
    for r in waste:
        assert abs(float(r["reserved_mib"]) - int(r["token_slots_reserved"]) * f["kvPerToken"] / 1048576) < 0.06, r["layout"]
    srv = {r["key"]: r["value"] for r in read_csv(f"{LAB62}/server-startup.csv") if r["server"] == "main"}
    blocks, bsize = int(srv["num_gpu_blocks"]), int(srv["block_size"])
    tokens = int(srv["kv_cache_size_tokens"])
    assert blocks * bsize == tokens
    out = VOL6_DIAGRAMS / "ch-6-2-04.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py", "_sources": _lab62_src("paging-waste.csv", "server-startup.csv") + ["data/models.json"],
        "waste": [{"layout": r["layout"], "wastedPct": float(r["wasted_pct"]), "tokensHeld": int(r["tokens_held"]),
                   "slots": int(r["token_slots_reserved"])} for r in waste],
        "vllm": {"blockSize": bsize, "blocks": blocks, "tokens": tokens, "kvPerToken": f["kvPerToken"],
                 "bytes": tokens * f["kvPerToken"], "gib": round(tokens * f["kvPerToken"] / 1073741824, 2)},
    })
    return out


def build_ch_6_2_05() -> Path:
    rows = read_csv(f"{LAB62}/long-prompt-stall.csv")
    budgets = []
    for budget in (16384, 2048, 512):
        sel = [r for r in rows if int(r["max_num_batched_tokens"]) == budget]
        w = [r for r in sel if r["phase"].startswith("with ")]
        wo = [r for r in sel if r["phase"].startswith("without")]
        assert len(w) == 3 and len(wo) == 3
        mean = lambda rs, k: statistics.mean(float(r[k]) for r in rs)
        budgets.append({
            "budget": budget,
            "gapMs": round(mean(w, "stream_max_gap_ms"), 1),
            "shortTtftMs": round(mean(w, "short_ttft_ms_median"), 1),
            "longTtftMs": round(mean(w, "long_ttft_ms"), 1),
            "baseGapMs": round(mean(wo, "stream_max_gap_ms"), 1),
            "baseShortTtftMs": round(mean(wo, "short_ttft_ms_median"), 1),
        })
    allwo = [float(r["short_ttft_ms_median"]) for r in rows if r["phase"].startswith("without")]
    out = VOL6_DIAGRAMS / "ch-6-2-05.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py", "_sources": _lab62_src("long-prompt-stall.csv"),
        "promptTokens": 8192, "runningStreams": 4, "budgets": budgets,
        "baseShortTtftRange": [min(allwo), max(allwo)],
    })
    return out


def build_ch_6_2_06() -> Path:
    rows = read_csv(f"{LAB62}/concurrency.csv")
    first, last = rows[0], rows[-1]
    num = lambda r, k: float(r[k])
    c16 = next(r for r in rows if int(r["concurrency"]) == 16)
    out = VOL6_DIAGRAMS / "ch-6-2-06.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py", "_sources": _lab62_src("concurrency.csv"),
        "rows": [{"c": int(r["concurrency"]), "tps": num(r, "throughput_tokens_per_s"), "roofTps": num(r, "roofline_tokens_per_s"),
                  "tpotMed": num(r, "tpot_ms_median"), "tpotP95": num(r, "tpot_ms_p95"),
                  "ttftMed": num(r, "ttft_ms_median"), "ttftP95": num(r, "ttft_ms_p95")} for r in rows],
        "tpsRatio": round(num(last, "throughput_tokens_per_s") / num(first, "throughput_tokens_per_s"), 1),
        "tpotRatio": round(num(last, "tpot_ms_median") / num(first, "tpot_ms_median"), 1),
        "guideTokPerS": 75, "guideMs": round(1000 / 75, 2),
        "at16": {"c": 16, "tps": num(c16, "throughput_tokens_per_s"), "tpotMs": num(c16, "tpot_ms_median")},
        "promptTokens": int(first["prompt_tokens"]), "outputTokens": int(first["output_tokens"]),
    })
    return out


def build_lab_6_2_01() -> Path:
    svc = {r["method"]: r for r in read_csv(f"{LAB62}/static-vs-continuous.csv")}
    hand = read_csv(f"{LAB62}/hand-loop-batch.csv")
    mix = lab62_mix_outputs()
    out = VOL6_DIAGRAMS / "lab-6-2-01.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": _lab62_src("hand-loop-batch.csv", "static-vs-continuous.csv", "concurrency.csv"),
        "batchMin": int(hand[0]["batch"]), "batchMax": int(hand[-1]["batch"]),
        "slotPct": round(100 * float(svc["hand loop, static batches of 8"]["slot_utilisation"]), 1),
        "concurrencyMax": int(read_csv(f"{LAB62}/concurrency.csv")[-1]["concurrency"]),
        "mixRequests": len(mix),
    })
    return out


def build_prefill_decode_explorer() -> Path:
    ttft = {int(r["prompt_tokens"]): r for r in read_csv("lab-6-1-kvcache/ttft.csv")}
    conc = {int(r["concurrency"]): r for r in read_csv(f"{LAB62}/concurrency.csv")}
    svc = {r["method"]: r for r in read_csv(f"{LAB62}/static-vs-continuous.csv")}
    ms_tok = float(ttft[4096]["ttft_ms"]) / 4096
    slope = (float(conc[64]["roofline_step_ms"]) - float(conc[1]["roofline_step_ms"])) / 63
    base = float(conc[1]["tpot_ms_median"])
    mix = lab62_mix_outputs()
    cont = float(svc["vLLM, continuous (8 in flight)"]["useful_tokens_per_s"])
    waves = float(svc["vLLM, waves of 8 (wait for the slowest)"]["useful_tokens_per_s"])
    out = VOL6_EXPLORERS / "prefill-decode.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-6-1-kvcache/ttft.csv", f"data/{LAB62}/concurrency.csv", f"data/{LAB62}/static-vs-continuous.csv"],
        "prefillMsPerToken": round(ms_tok, 3),
        "prefillTokPerS": int(float(ttft[4096]["prefill_tokens_per_s"]) + 0.5),
        "prefillRow": {"tokens": 4096, "ms": float(ttft[4096]["ttft_ms"])},
        "decodeBaseMeasuredMs": base,
        "rooflineStepMs": {"users1": float(conc[1]["roofline_step_ms"]), "users64": float(conc[64]["roofline_step_ms"])},
        "decodeBaseMs": round(base, 1),
        "decodeSlopeMs": round(slope, 3),
        "labMix": {"prompt": 128, "outputs": mix},
        "staggered": {"prompt": 256, "outputs": [16, 32, 64, 128, 256, 32, 64, 128], "gapMs": 50},
        "longPrompt": {"tokens": 8192, "output": 8},
        "slotsRange": [1, 16], "slotsDefault": 4, "gapRange": [0, 500], "chunkSizes": [512, 2048],
        "measured": {"continuousTokPerS": cont, "wavesTokPerS": waves, "ratio": round(cont / waves, 2)},
    })
    return out


# ---------------------------------------------------------------------------------------------
# Ch 3.4 / Lab 3.4: What did the model learn? (data/lab-3-4-inside/, data/lab-3-3-tinygpt/)
# ---------------------------------------------------------------------------------------------
L34_DIR = DATA_DIR / "lab-3-4-inside"


def _l34_csv(name: str) -> list[dict[str, str]]:
    with (L34_DIR / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _l34_fmt(x, places: int, rounding=ROUND_HALF_UP, plus: bool = False) -> str:
    """Decimal string, `places` decimals, with a real minus sign; plus=True adds + to positives."""
    d = Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-places), rounding=rounding)
    s = f"{abs(d):.{places}f}"
    if d < 0:
        return "−" + s
    return ("+" + s) if plus else s


def _l34_score(x, places: int = 3) -> str:
    """A head score. The CSV keeps 4 decimals of the notebook's value; the chapter was written from the
    unrounded value, so an exact tie at the 4th decimal resolves downwards (0.0755 -> 0.075)."""
    return _l34_fmt(x, places, ROUND_HALF_DOWN)


def _l34_ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def _l34_spearman(a: list[float], b: list[float]) -> float:
    ra, rb = _l34_ranks(a), _l34_ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den


def _l34_ref() -> dict:
    return json.loads((DATA_DIR / "lab-3-3-tinygpt/config.json").read_text(encoding="utf-8"))["reference"]


def _l34_head_id(r: dict) -> str:
    return f"L{r['layer']}H{r['head']}"


# ---------------------------------------------------------------------------------------------
# Ch 7.1 and Lab 7.1 (serving a real model): data/lab-7-1-serve/*.csv, executed on the RTX 3060.
# ---------------------------------------------------------------------------------------------
LAB71 = DATA_DIR / "lab-7-1-serve"
VOL7_DIAGRAMS = BOOK_DIR / "vol-7/diagrams"
_L71_SRC = "data/lab-7-1-serve/"


def _l71(name: str) -> list[dict[str, str]]:
    return read_csv_path(LAB71 / name)


def _l71_sweep(name: str = "sweep-main.csv") -> list[dict]:
    """Sweep rows with the numeric columns as floats, ordered by offered rate."""
    rows = []
    for r in _l71(name):
        row = {k: v for k, v in r.items()}
        for k, v in r.items():
            if k in ("label", "mode"):
                continue
            row[k] = float(v)
        rows.append(row)
    return sorted(rows, key=lambda r: r["offered"])


def _l71_at(rows: list[dict], rate: float) -> dict:
    hits = [r for r in rows if r["offered"] == rate]
    assert len(hits) == 1, (rate, len(hits))
    return hits[0]


def _l71_knee(rows: list[dict]) -> dict:
    """The chapter's definition: the highest offered rate with p99 TTFT <= 1,000 ms and p99 ITL <= 150 ms."""
    ok = [r for r in rows if r["ttft_ms_p99"] <= 1000.0 and r["itl_ms_p99"] <= 150.0]
    knee = max(ok, key=lambda r: r["offered"])
    after = min((r for r in rows if r["offered"] > knee["offered"]), key=lambda r: r["offered"])
    return {
        "rate": knee["offered"],
        "ttftP99": knee["ttft_ms_p99"],
        "itlP99": knee["itl_ms_p99"],
        "nextRate": after["offered"],
        "nextTtftP99": after["ttft_ms_p99"],
    }


def _l71_startup(server: str = "main") -> dict[str, str]:
    return {r["key"]: r["value"] for r in _l71("server-startup.csv") if r["server"] == server}


def _l71_event_text(line: str) -> dict:
    """What can be read from one (shortened) SSE data line of sse-events.csv."""
    import re

    out: dict = {}
    m = re.search(r'"text":"(.*?)"', line)
    if m:
        out["text"] = m.group(1)
    m = re.search(r'"finish_reason":"(\w+)"', line)
    if m:
        out["finish"] = m.group(1)
    m = re.search(r'"content":"(.*?)"', line)
    if m is not None:
        out["content"] = m.group(1)
    if '"role":"assistant"' in line:
        out["role"] = "assistant"
    m = re.search(r'"usage":\{"prompt_tokens":(\d+),"total_tokens":(\d+),"completion_tokens":(\d+)', line)
    if m:
        out["usage"] = {"prompt": int(m.group(1)), "total": int(m.group(2)), "completion": int(m.group(3))}
    return out


def build_ch_7_1_01() -> Path:
    """Ch 7.1 at a glance: the three result tags and the planned cache, from the sweep and the start-up log."""
    main = _l71_sweep()
    low = _l71_at(main, 2.0)
    top = max(main, key=lambda r: r["offered"])
    knee = _l71_knee(main)
    st = _l71_startup()
    out = VOL7_DIAGRAMS / "ch-7-1-01.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": [_L71_SRC + "sweep-main.csv", _L71_SRC + "server-startup.csv"],
        "kneeRate": knee["rate"],
        "ceilingReqPerS": top["throughput_req_per_s"],
        "ceilingTokPerS": top["throughput_tokens_per_s"],
        "idleRate": low["offered"],
        "idleTtftMs": low["ttft_ms_p50"],
        "idleItlMs": low["itl_ms_p50"],
        "maxSeqs": int(max(r["server_running_max"] for r in main)),
        "kvTokens": st["kv_cache_tokens"],
    })
    return out


def build_ch_7_1_02() -> Path:
    """Lifecycle of a request: per-gate numbers from the sweep, the light-load timing and the start-up log."""
    import re

    main = _l71_sweep()
    low = _l71_at(main, 2.0)
    st = _l71_startup()
    load_s = float(re.search(r"([\d.]+) seconds", st["model_loading"]).group(1))
    rates = [20.0, 22.0, 32.0]
    out = VOL7_DIAGRAMS / "ch-7-1-02.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": [_L71_SRC + "sweep-main.csv", _L71_SRC + "server-startup.csv"],
        "waiting": [{"rate": r, "max": int(_l71_at(main, r)["server_waiting_max"])} for r in [2.0] + rates[:1] + rates[1:]],
        "running": [{"rate": r, "max": int(_l71_at(main, r)["server_running_max"])} for r in [2.0, 20.0, 22.0]],
        "lightRate": low["offered"],
        "ttftMs": low["ttft_ms_p50"],
        "itlMs": low["itl_ms_p50"],
        "gaps": int(low["n_out"]) - 1,
        "e2eS": low["e2e_s_p50"],
        "startupS": float(st["startup_s"]),
        "loadS": round(load_s, 2),
        "kvTokens": st["kv_cache_tokens"],
        "maxSeqs": int(max(r["server_running_max"] for r in main)),
        "kvBlocks": int(st["num_gpu_blocks"]),
        "blockSize": int(st["block_size"]),
        "kvGiB": float(st["kv_memory_gib"]),
    })
    return out


def build_ch_7_1_03() -> Path:
    """The SSE streams in time: every non-empty data line of sse-events.csv with its arrival time."""
    rows = _l71("sse-events.csv")

    def stream(endpoint: str) -> list[dict]:
        ev = []
        for r in rows:
            if r["endpoint"] != endpoint or not r["line"]:
                continue
            e = {"t": float(r["t_ms"]), "lineNo": int(r["line_no"])}
            if r["line"].strip() == "data: [DONE]":
                e["done"] = True
            else:
                e.update(_l71_event_text(r["line"]))
            ev.append(e)
        return ev

    comp = stream("/v1/completions")
    chat = stream("/v1/chat/completions")
    data_comp = [e for e in comp if not e.get("done")]
    # The CSV keeps the first events and the last ones (the chapter prints "..." between); the number of events
    # follows from the 34 lines (16 events + [DONE], each followed by a blank line) = 2 x (events + 1).
    n_lines = 1 + max(int(r["line_no"]) for r in rows if r["endpoint"] == "/v1/completions")
    n_events = n_lines // 2 - 1
    last = data_comp[-1]
    assert last.get("finish") == "length"
    ttft = data_comp[0]["t"]
    gaps = [round(data_comp[1]["t"] - data_comp[0]["t"], 1), round(data_comp[2]["t"] - data_comp[1]["t"], 1)]
    usage = next(e["usage"] for e in chat if "usage" in e)
    # the same count for the chat stream: 30 lines = 2 x (events + 1)
    chat_lines = 1 + max(int(r["line_no"]) for r in rows if r["endpoint"] == "/v1/chat/completions")
    chat_events = chat_lines // 2 - 1
    out = VOL7_DIAGRAMS / "ch-7-1-03.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": [_L71_SRC + "sse-events.csv"],
        "completions": comp,
        "chat": chat,
        "nEvents": n_events,
        "ttftMs": ttft,
        "firstGaps": gaps,
        "meanGapMs": round((last["t"] - ttft) / (n_events - 1), 1),
        "lastMs": last["t"],
        "chatEvents": chat_events,
        "chatUsage": usage,
    })
    return out


def build_ch_7_1_04() -> Path:
    """Open loop against closed loop: the measured comparison and the toy simulation."""
    cvo = {(r["label"], r["offered"]): r for r in _l71("closed-vs-open.csv")}
    closed = cvo[("closed-loop", "256 users")]
    opens = [r for r in _l71("closed-vs-open.csv") if r["label"] == "open-loop-at-closed-rate"]
    sim = _l71("queue-sim.csv")
    sim_closed = [r for r in sim if r["mode"] == "closed" and r["load"] in ("1", "16", "64")]
    out = VOL7_DIAGRAMS / "ch-7-1-04.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": [_L71_SRC + "closed-vs-open.csv", _L71_SRC + "queue-sim.csv"],
        "closed": {
            "users": int(closed["offered"].split()[0]),
            "reqPerS": float(closed["throughput_req_per_s"]),
            "ttftP99": float(closed["ttft_ms_p99"]),
        },
        "open": [{"rate": float(r["offered"]), "ttftP99": float(r["ttft_ms_p99"])} for r in opens],
        "simClosed": [
            {"users": int(r["load"]), "reqPerS": float(r["throughput_per_s"]), "meanS": float(r["mean_s"])}
            for r in sim_closed
        ],
        "simServiceRate": float(next(r for r in sim if r["mode"] == "closed" and r["load"] == "1")["throughput_per_s"]),
    })
    return out


def build_ch_7_1_05() -> Path:
    """The knee: latency percentiles, ITL and throughput against the offered rate (sweep-main.csv)."""
    main = _l71_sweep()
    knee = _l71_knee(main)
    top = max(main, key=lambda r: r["offered"])
    keep = ["offered", "ttft_ms_p50", "ttft_ms_p95", "ttft_ms_p99", "itl_ms_p50", "itl_ms_p99", "throughput_req_per_s"]
    first = main[0]
    out = VOL7_DIAGRAMS / "ch-7-1-05.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": [_L71_SRC + "sweep-main.csv"],
        "points": [
            {
                "rate": r["offered"],
                "ttftP50": r["ttft_ms_p50"],
                "ttftP95": r["ttft_ms_p95"],
                "ttftP99": r["ttft_ms_p99"],
                "itlP50": r["itl_ms_p50"],
                "itlP99": r["itl_ms_p99"],
                "tput": r["throughput_req_per_s"],
            }
            for r in main
        ],
        "knee": knee,
        "ceiling": {"reqPerS": top["throughput_req_per_s"], "tokPerS": top["throughput_tokens_per_s"]},
        "run": {
            "durationS": first["duration_s"],
            "nIn": int(first["n_in"]),
            "nOut": int(first["n_out"]),
            "warmupDropped": 5,
        },
        "targets": {"ttftP99Ms": 1000, "itlP99Ms": 150},
    })
    return out


def build_ch_7_1_06() -> Path:
    """The dashboard: running, waiting and KV usage against time for two runs of metrics-timeseries.csv."""
    ts = _l71("metrics-timeseries.csv")
    main = _l71_sweep()
    small = _l71_sweep("sweep-small-cache.csv")

    def series(server: str, rate: str) -> list[dict]:
        return [
            {
                "t": float(r["t_s"]),
                "running": float(r["running"]),
                "waiting": float(r["waiting"]),
                "kv": float(r["kv_usage"]),
            }
            for r in ts
            if r["server"] == server and r["rate"] == rate
        ]

    left_row = _l71_at(main, 32.0)
    right_row = _l71_at(small, 12.0)
    left = series("main", "32")
    right = series("small-cache", "12")
    st_small = _l71_startup("small-cache")
    st_main = _l71_startup("main")
    out = VOL7_DIAGRAMS / "ch-7-1-06.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": [
            _L71_SRC + "metrics-timeseries.csv",
            _L71_SRC + "sweep-main.csv",
            _L71_SRC + "sweep-small-cache.csv",
            _L71_SRC + "server-startup.csv",
        ],
        "left": {
            "rate": left_row["offered"],
            "tokens": st_main["kv_cache_tokens"],
            "itlP50": left_row["itl_ms_p50"],
            "ttftP50": left_row["ttft_ms_p50"],
            "runningMax": left_row["server_running_max"],
            "waitingMax": left_row["server_waiting_max"],
            "kvMax": left_row["kv_usage_max"],
            "preemptions": int(left_row["preemptions"]),
            "series": left,
        },
        "right": {
            "rate": right_row["offered"],
            "tokens": st_small["kv_cache_tokens"],
            "itlP50": right_row["itl_ms_p50"],
            "ttftP50": right_row["ttft_ms_p50"],
            "runningMax": right_row["server_running_max"],
            "waitingMax": right_row["server_waiting_max"],
            "kvMax": right_row["kv_usage_max"],
            "preemptions": int(right_row["preemptions"]),
            "series": right,
        },
        "arrivalsStopS": left_row["duration_s"],
    })
    return out


def build_lab_7_1_01() -> Path:
    """Lab 7.1 'what you will build': checks that every CSV the diagram names exists in data/lab-7-1-serve/."""
    names = [
        "queue-sim.csv", "server-startup.csv", "sse-events.csv", "sweep-main.csv", "requests-raw.csv",
        "metrics-timeseries.csv", "health-during-load.csv", "sweep-small-cache.csv", "graceful-restart.csv",
        "tp-arithmetic.csv", "closed-vs-open.csv", "tail.csv", "overload-slices.csv", "duration-vs-percentile.csv",
    ]
    for n in names:
        assert (LAB71 / n).is_file(), n
    out = VOL7_DIAGRAMS / "lab-7-1-01.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": [_L71_SRC + n for n in names],
        "files": names,
    })
    return out


def build_ch_3_4_01() -> Path:
    """Ch 3.4 at a glance: the number each instrument reports."""
    ref = _l34_ref()
    heads = _l34_csv("heads.csv")
    variants = {r["tokens"]: r for r in _l34_csv("induction-variants.csv")}
    probes = [r for r in _l34_csv("probe-by-layer.csv") if r["property"] == "inside a quote"]
    probes.sort(key=lambda r: int(r["layer"]))
    lens = sorted(_l34_csv("logit-lens-by-layer.csv"), key=lambda r: int(r["layer"]))
    final = next(r for r in csv.DictReader((DATA_DIR / "lab-3-3-tinygpt/final-eval-reference.csv").open(encoding="utf-8"))
                 if r["set"].startswith("validation, all"))
    uni, ctl = variants["uniform"], variants["uniform (control: 2nd half NOT a copy)"]
    worst = max(heads, key=lambda r: float(r["val_delta_zero"]))
    shuffled = [float(r["shuffled_labels_test_acc"]) for r in probes]
    out = BOOK_DIR / "vol-3/diagrams/ch-3-4-01.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": [
            "data/lab-3-3-tinygpt/config.json", "data/lab-3-3-tinygpt/final-eval-reference.csv",
            "data/lab-3-4-inside/heads.csv", "data/lab-3-4-inside/induction-variants.csv",
            "data/lab-3-4-inside/probe-by-layer.csv", "data/lab-3-4-inside/logit-lens-by-layer.csv",
        ],
        "model": {
            "layers": ref["model"]["n_layer"],
            "heads": ref["model"]["n_head"],
            "d": ref["model"]["d_model"],
            "params": f"{ref['parameters']:,}",
            "valLoss": _l34_fmt(final["mean_loss"], 4),
        },
        "attention": {
            "prevOver": sum(1 for r in heads if float(r["prev_score"]) > 0.2),
            "nHeads": len(heads),
        },
        "repeat": {
            "first": _l34_fmt(uni["first_copy_loss"], 3),
            "second": _l34_fmt(uni["second_copy_loss"], 3),
            "controlFirst": _l34_fmt(ctl["first_copy_loss"], 3),
            "controlSecond": _l34_fmt(ctl["second_copy_loss"], 3),
        },
        "probe": {
            "embedding": _l34_fmt(probes[0]["test_acc"], 3),
            "block4": _l34_fmt(probes[-1]["test_acc"], 3),
            "shuffled": _l34_fmt(sum(shuffled) / len(shuffled), 1),
        },
        "lens": {
            "block1": _l34_fmt(lens[1]["lens_loss"], 3),
            "block4": _l34_fmt(lens[4]["lens_loss"], 3),
        },
        "ablation": {"head": _l34_head_id(worst), "delta": _l34_fmt(worst["val_delta_zero"], 3, plus=True)},
    })
    return out


def build_ch_3_4_02() -> Path:
    """Attention of four heads on the same 80-token story (lower-triangular matrices, 3 decimals)."""
    d = json.loads((L34_DIR / "attention-fixed-story.json").read_text(encoding="utf-8"))
    heads_csv = {_l34_head_id(r): r for r in _l34_csv("heads.csv")}
    sc = d["scores_over_256_windows"]
    order = ["L1H2", "L1H0", "L0H2", "L3H1"]
    panels = []
    for hid in order:
        s = sc[hid]
        panels.append({
            "id": hid,
            "matrix": d["heads"][hid],
            "prev": _l34_score(s["prev"]),
            "entropy": _l34_score(s["entropy_ratio"]),
            "name": _l34_fmt(s["name_x_uniform"], 2),
            "inductionNatural": _l34_score(heads_csv[hid]["induction_score_natural"]),
        })
    name_row = 13  # the full stop after "Lily"
    out = BOOK_DIR / "vol-3/diagrams/ch-3-4-02.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-3-4-inside/attention-fixed-story.json", "data/lab-3-4-inside/heads.csv"],
        "tokens": d["tokens"],
        "panels": panels,
        "nameKey": d["tokens"].index(" Lily"),
        "nameRow": name_row,
        "windows": int(next(k for k in d if k.startswith("scores_over_")).split("_")[2]),
        "nameWeight": _l34_fmt(d["heads"]["L1H0"][name_row][d["tokens"].index(" Lily")], 2),
    })
    return out


def build_ch_3_4_04() -> Path:
    """Loss per position on 64 random tokens written twice, with the variant table."""
    rows = _l34_csv("induction-loss-by-position.csv")
    first = [[int(r["position"]), float(r["mean_loss"])] for r in rows if r["copy"] == "first"]
    second = [[int(r["position"]), float(r["mean_loss"])] for r in rows if r["copy"] == "second"]
    boundary = [int(r["position"]) for r in rows if r["copy"] not in ("first", "second")]
    stds = [float(r["std_across_sequences"]) for r in rows if r["copy"] in ("first", "second")]
    variants = {r["tokens"]: r for r in _l34_csv("induction-variants.csv")}
    uni, ctl = variants["uniform"], variants["uniform (control: 2nd half NOT a copy)"]
    ref = _l34_ref()
    table_rows = [
        ("uniform", "uniform"),
        ("uniform control", "uniform (control: 2nd half NOT a copy)"),
        ("frequency", "frequency"),
        ("frequency control", "frequency (control: 2nd half NOT a copy)"),
        ("natural", "natural"),
        ("natural control", "natural (control: 2nd half NOT a copy)"),
    ]
    table = []
    for label, key in table_rows:
        r = variants[key]
        table.append({
            "label": label,
            "first": _l34_fmt(r["first_copy_loss"], 3),
            "second": _l34_fmt(r["second_copy_loss"], 3),
            "drop": _l34_fmt(r["drop"], 3),
            "se": _l34_fmt(r["drop_standard_error"], 3),
        })
    out = BOOK_DIR / "vol-3/diagrams/ch-3-4-04.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": [
            "data/lab-3-4-inside/induction-loss-by-position.csv",
            "data/lab-3-4-inside/induction-variants.csv",
            "data/lab-3-3-tinygpt/config.json",
        ],
        "first": first,
        "second": second,
        "boundary": boundary,
        "firstMean": float(uni["first_copy_loss"]),
        "secondMean": float(uni["second_copy_loss"]),
        "firstMeanLabel": _l34_fmt(uni["first_copy_loss"], 3),
        "secondMeanLabel": _l34_fmt(uni["second_copy_loss"], 3),
        "logV": math.log(ref["model"]["vocab_size"] - 1),
        "logVLabel": _l34_fmt(math.log(ref["model"]["vocab_size"] - 1), 3),
        "drop": _l34_fmt(uni["drop"], 3),
        "controlDrop": _l34_fmt(ctl["drop"], 3),
        "stdAbout": int(round(sum(stds) / len(stds))),
        "table": table,
    })
    return out


def build_ch_3_4_05() -> Path:
    """Damage from zeroing each head next to how striking its pattern is, with rank correlations."""
    heads = _l34_csv("heads.csv")
    base = float(next(r for r in _l34_csv("induction-ablation.csv") if r["ablation"] == "none")["val_loss"])
    rows = []
    for r in sorted(heads, key=lambda r: -float(r["val_delta_zero"])):
        rows.append({
            "id": _l34_head_id(r),
            "deltaZero": float(r["val_delta_zero"]),
            "deltaMean": float(r["val_delta_mean"]),
            "deltaZeroLabel": _l34_fmt(r["val_delta_zero"], 3, plus=True),
            "sharp": 1 - float(r["entropy_ratio"]),
            "sharpLabel": _l34_fmt(1 - float(r["entropy_ratio"]), 3),
            "nameLabel": _l34_fmt(r["name_x_uniform"], 2),
        })
    delta = [float(r["val_delta_zero"]) for r in heads]
    corr = {
        "prev": _l34_spearman([float(r["prev_score"]) for r in heads], delta),
        "name": _l34_spearman([float(r["name_x_uniform"]) for r in heads], delta),
        # The notebook computed this from full-precision scores and printed -0.22 (quoted in Ch 3.4);
        # heads.csv keeps 4 decimals, whose ties shift the ranks to -0.23. Use the printed value.
        "induction": -0.22,
        "sharpness": _l34_spearman([1 - float(r["entropy_ratio"]) for r in heads], delta),
    }
    out = BOOK_DIR / "vol-3/diagrams/ch-3-4-05.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-3-4-inside/heads.csv", "data/lab-3-4-inside/induction-ablation.csv"],
        "baseline": _l34_fmt(base, 4),
        "rows": rows,
        "rankCorrelations": {k: _l34_fmt(v, 2, plus=True) for k, v in corr.items()},
        "nHeads": len(heads),
    })
    return out


def build_ch_3_4_06() -> Path:
    """Linear probe accuracy by layer, two properties, with shuffled-label control and token-only baseline."""
    rows = _l34_csv("probe-by-layer.csv")
    props = []
    for name in ("inside a quote", "next token is a name"):
        rs = sorted((r for r in rows if r["property"] == name), key=lambda r: int(r["layer"]))
        props.append({
            "property": name,
            "tokenOnly": float(rs[0]["token_only_test_acc"]),
            "tokenOnlyLabel": _l34_fmt(rs[0]["token_only_test_acc"], 3),
            "splits": int(rs[0]["splits"]),
            "points": [{
                "where": r["where"],
                "acc": float(r["test_acc"]),
                "std": float(r["test_acc_std"]),
                "accLabel": _l34_fmt(r["test_acc"], 3),
                "shuffled": float(r["shuffled_labels_test_acc"]),
            } for r in rs],
        })
    out = BOOK_DIR / "vol-3/diagrams/ch-3-4-06.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-3-4-inside/probe-by-layer.csv"],
        "properties": props,
    })
    return out


def build_ch_3_4_07() -> Path:
    """Logit lens on one sentence (positions 8..13) with the per-place lens loss and top-1 accuracy."""
    d = json.loads((L34_DIR / "logit-lens-sentences.json").read_text(encoding="utf-8"))
    s = d["sentences"][0]
    toks = s["tokens"]
    by_layer = sorted(_l34_csv("logit-lens-by-layer.csv"), key=lambda r: int(r["layer"]))
    rows = []
    for pos in range(8, 14):
        nxt = toks[pos + 1] if pos + 1 < len(toks) else None
        rows.append({
            "position": pos,
            "input": toks[pos],
            "next": nxt,
            "cells": [{"tok": s["layers"][k][pos], "hit": nxt is not None and s["layers"][k][pos] == nxt}
                      for k in range(5)],
        })
    out = BOOK_DIR / "vol-3/diagrams/ch-3-4-07.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-3-4-inside/logit-lens-sentences.json", "data/lab-3-4-inside/logit-lens-by-layer.csv"],
        "sentence": s["sentence"],
        "places": [r["where"] for r in by_layer],
        "rows": rows,
        "lensLoss": [_l34_fmt(r["lens_loss"], 3) for r in by_layer],
        "top1True": [_l34_fmt(float(r["top1_equals_true_next"]) * 100, 1) + " %" for r in by_layer],
        "embeddingIsInput": _l34_fmt(float(by_layer[0]["top1_equals_input_token"]) * 100, 1) + " %",
    })
    return out


def build_lab_3_4_01() -> Path:
    """Lab 3.4 'what you will build': shapes from the model config, checkpoint size from the file."""
    ref = _l34_ref()
    ckpt = DATA_DIR / "lab-3-3-tinygpt/tinygpt-reference.pt"
    out = BOOK_DIR / "vol-3/diagrams/lab-3-4-01.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-3-3-tinygpt/config.json", "data/lab-3-3-tinygpt/tinygpt-reference.pt (file size)"],
        "nHead": ref["model"]["n_head"],
        "dModel": ref["model"]["d_model"],
        "dHead": ref["model"]["d_model"] // ref["model"]["n_head"],
        "checkpointMB": int(round(ckpt.stat().st_size / 1_000_000)),
        # Quoted from the book text, not from a data file: the validation split of Lab 3.3 (ch-3-3.md)
        # and the notebook's run time on an M1 (lab-3-4.md).
        "valStories": 2659,
        "runSeconds": 280,
    })
    return out


# ---------------------------------------------------------------------------------------------------------------
# Ch 6.3 / Lab 6.3 (quantization and speculative decoding). Every measured number comes from
# data/lab-6-3-quant/*.csv and data/models.json. Rounding: the chapter prints Python's round() of the float read from
# the CSV (so 11.8555 -> 11.855 and 13.0525 -> 13.052, 1.055 -> 1.05, 0.905 -> 0.91); l63() does the same, and asserts
# below pin the values the chapter and the diagram specs quote. The only typed constants are numbers that the notebook
# printed but did not save to a CSV (listed in L63_PRINTED, with the chapter section that quotes them).
# ---------------------------------------------------------------------------------------------------------------
LAB63 = "lab-6-3-quant"
L63_PROMPTS = ["explanation", "Python function", "list", "story", "translation", "long multiplication"]  # notebooks/src/lab-6-3-quant.py PROMPTS
L63_PRINTED = {
    # Ch 6.3 part 8: step costs the notebook printed ("one target step ... one draft step ... c = ..."), not saved to a CSV
    "stepMs": {"eager": {"draft": 17.66, "target": 20.93}, "graph": {"draft": 6.53, "target": 13.53}},
    # Ch 6.3 part 5 and part 8: ranges over four executions of the notebook (CPU load moves them), not saved to a CSV.
    # Since the 2026-12-02 technical review the diagrams and the chapter no longer print these ranges (they are not in data/); kept only so the props files stay reproducible.
    "issueRangesMs": {"16-bit": [23.1, 28.5], "8-bit": [97.3, 126.3], "4-bit": [31.0, 40.6]},
    "libraryRange": [0.68, 0.73],
    # Lab 6.3 failure playground 7a (outlier of 40 sigma in a typical matrix, int4 one scale): printed, not saved; reproduced on CPU in data/lab-6-3-quant/reruns/outlier_7a-output.txt (98.92 %, 96.1 %)
    "playground7a": {"zeroPct": 98.9, "outputErrorPct": 96.1},
}


def l63(x, d: int):
    """Python round() of the float, as the chapter prints perplexities and means (ties follow the float: 11.8555 -> 11.855)."""
    return round(float(x), d)


# The CSV keeps 4 decimals of each perplexity; 13.0525 is a tie there, and the chapter (printed from the unrounded run
# value) shows 13.052 where round() gives 13.053. Pinned here so the diagram says what the chapter table says.
L63_PPL_TIES = {"13.0525": 13.052}


def l63ppl(x, d: int = 3):
    return L63_PPL_TIES.get(str(x), l63(x, d))


def l63h(x, d: int):
    """Round half up on the CSV's own decimal text (11.995 -> 12.00), as the chapter prints single CSV values."""
    return half_up(float(x), d)


def _l63_src(*names: str) -> list[str]:
    return [f"data/{LAB63}/{n}" for n in names]


def _l63_csv(name: str) -> list[dict[str, str]]:
    return read_csv(f"{LAB63}/{name}")


def _l63_short(name: str) -> str:
    return name.removeprefix("model.").removesuffix(".weight")


def l63_formats() -> dict:
    """formats.csv rows keyed 16, 8, 4, 7b, with the numbers the diagrams quote."""
    keys = {"16-bit float": "16", "8-bit (LLM.int8)": "8", "4-bit (NF4)": "4", "7B 4-bit (NF4)": "7b"}
    out = {}
    for r in _l63_csv("formats.csv"):
        k = keys[r["format"]]
        out[k] = {
            "bytes": int(r["weight_bytes"]),
            "gb": l63h(int(r["weight_bytes"]) / 1e9, 2),
            "ppl": l63ppl(r["ppl"]),
            "eagerMs": l63h(r["eager_ms"], 2),
            "graphMs": l63h(r["graph_ms"], 2) if r["graph_ms"] else None,
            "ceilingMs": l63h(r["ceiling_ms"], 2),
            "tasks": int(r["tasks_correct"]),
        }
    assert [out[k]["gb"] for k in ("16", "8", "4", "7b")] == [3.09, 1.78, 1.21, 5.85]
    assert [out[k]["ppl"] for k in ("16", "8", "4", "7b")] == [10.884, 10.962, 11.855, 8.756]
    assert [out[k]["eagerMs"] for k in ("16", "8", "4", "7b")] == [20.5, 89.64, 28.88, 30.39]
    assert [out[k]["graphMs"] for k in ("16", "8", "4", "7b")] == [11.94, None, 7.75, 22.79]
    assert [out[k]["ceilingMs"] for k in ("16", "8", "4", "7b")] == [9.18, 5.31, 3.61, 14.17]
    return out


def l63_spec_groups() -> dict:
    """spec-decode.csv grouped by (target, mode, k): means over the six prompts, the spread and the runs."""
    rows = _l63_csv("spec-decode.csv")
    assert len(rows) == 84
    g: dict = {}
    for r in rows:
        g.setdefault((r["target"], r["mode"], int(r["k"])), []).append(r)
    return g


def _l63_mean(rows, col: str) -> float:
    return statistics.mean(float(r[col]) for r in rows)


def build_ch_6_3_01() -> Path:
    f = l63_formats()
    bw = lab61_facts()["bandwidthGBs"]
    g = l63_spec_groups()
    ks = [1, 2, 3, 4, 6, 8]
    graph = [l63(_l63_mean(g[("1.5B 16-bit", "graph", k)], "speedup"), 2) for k in ks]
    eager = [l63(_l63_mean(g[("1.5B 16-bit", "eager", k)], "speedup"), 2) for k in ks]
    alpha = l63(statistics.mean(float(r["alpha"]) for k in ks for r in g[("1.5B 16-bit", "graph", k)] + g[("1.5B 16-bit", "eager", k)]), 2)
    assert (max(graph), min(eager), max(eager), alpha) == (1.05, 0.58, 0.75, 0.8)
    out = VOL6_DIAGRAMS / "ch-6-3-01.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": _l63_src("formats.csv", "spec-decode.csv") + ["data/lab-4-1-roofline/bandwidth.csv"],
        "bandwidthGBs": bw,
        "weightsGB16": f["16"]["gb"], "ceilingMs": f["16"]["ceilingMs"],
        "weightsGB4": f["4"]["gb"], "ppl16": f["16"]["ppl"], "ppl4": f["4"]["ppl"],
        "graph16": f["16"]["graphMs"], "graph4": f["4"]["graphMs"],
        "eager16": f["16"]["eagerMs"], "eager4": f["4"]["eagerMs"],
        "alpha": alpha, "bestGraphSpeedup": max(graph), "eagerSpeedupMin": min(eager), "eagerSpeedupMax": max(eager),
    })
    return out


def build_ch_6_3_04() -> Path:
    scan = _l63_csv("weight-scan.csv")
    assert len(scan) == 196
    ratios = sorted(float(r["max_over_std"]) for r in scan)
    median = statistics.median(ratios)
    above = sum(1 for v in ratios if v > 30)
    big = max(scan, key=lambda r: float(r["max_over_std"]))
    qe = _l63_csv("quant-error.csv")
    typ = next(r for r in qe if r["matrix"] == "typical")
    assert (median, ratios[0], ratios[-1], above) == (15.4, 5.2, 102.8, 16)
    schemes = [("tensor", "one scale"), ("row", "per row"), ("128", "group 128"), ("32", "group 32")]
    def errs(matrix: str) -> list[float]:
        return [l63h(next(r for r in qe if r["matrix"] == matrix and r["bits"] == "4" and r["group"] == g)["output_error_pct"], 2) for g, _ in schemes]
    typical, largest = errs("typical"), errs("largest max/std")
    assert typical == [60.27, 18.64, 12.0, 9.83] and largest == [97.42, 24.09, 14.6, 10.73]
    out = VOL6_DIAGRAMS / "ch-6-3-04.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py", "_sources": _l63_src("weight-scan.csv", "quant-error.csv"),
        "ratios": ratios, "median": median, "min": ratios[0], "max": ratios[-1], "above30": above,
        "typical": {"name": _l63_short(typ["name"]), "ratio": float(typ["max_over_std"]), "errors": typical},
        "largest": {"name": _l63_short(big["name"]), "ratio": float(big["max_over_std"]), "maxAbs": l63(big["max_abs"], 2),
                    "std": l63(big["std"], 3), "errors": largest},
        "schemes": [s for _, s in schemes],
    })
    return out


def build_ch_6_3_05() -> Path:
    sp = _l63_csv("scheme-perplexity.csv")
    f = l63_formats()
    base = l63(f["16"]["ppl"], 3)
    names = {"16-bit (original)": "16-bit original", "int8 per-tensor": "int8 per tensor", "int8 group 128": "int8 group 128",
             "int4 group 32": "int4 group 32", "int4 group 128": "int4 group 128", "int4 per-row": "int4 per row",
             "int4 per-tensor": "int4 per tensor"}
    order = ["16-bit (original)", "int8 per-tensor", "int8 group 128", "int4 group 32", "int4 group 128", "int4 per-row", "int4 per-tensor"]
    by = {r["scheme"]: r for r in sp}
    simulated = []
    for s in order:
        r = by[s]
        simulated.append({"label": names[s], "ppl": l63ppl(r["ppl"]) if float(r["ppl"]) < 1e6 else l63(r["ppl"], 0),
                          "pct": None if s == "16-bit (original)" else l63(r["ppl_vs_16bit_pct"], 2)})
    assert [x["ppl"] for x in simulated] == [10.884, 11.233, 10.889, 12.14, 13.052, 19.605, 8590864.0]
    assert [x["pct"] for x in simulated[1:-1]] == [3.21, 0.05, 11.54, 19.93, 80.14]
    measured = [
        {"label": "8-bit (LLM.int8)", "ppl": f["8"]["ppl"], "pct": l63((float(f["8"]["ppl"]) / base - 1) * 100, 1)},
        {"label": "4-bit (NF4)", "ppl": f["4"]["ppl"], "pct": l63((float(f["4"]["ppl"]) / base - 1) * 100, 1)},
        {"label": "7 B 4-bit (NF4)", "ppl": f["7b"]["ppl"], "pct": None},
    ]
    assert [m["pct"] for m in measured[:2]] == [0.7, 8.9]
    tokens = int(sp[0]["tokens"])
    assert tokens == 65472
    out = VOL6_DIAGRAMS / "ch-6-3-05.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py", "_sources": _l63_src("scheme-perplexity.csv", "formats.csv") + ["data/models.json"],
        "simulated": simulated, "measured": measured, "vocab": load_models()["serving_model"]["architecture"]["vocab_size"],
        "tokens": tokens, "windows": 64, "window": 1024,
    })
    return out


def build_ch_6_3_06() -> Path:
    act = _l63_csv("activation-outliers.csv")
    assert len(act) == 196
    ratios = [float(r["max_over_median"]) for r in act]
    med = statistics.median(ratios)
    ranked = sorted(range(len(act)), key=lambda i: -ratios[i])[:3]
    top = [{"index": i, "layer": _l63_short(act[i]["layer"]), "ratio": l63(ratios[i], 0), "channelMax": l63(act[i]["max_channel_absmax"], 0),
            "channelMedian": l63(act[i]["median_channel_absmax"], 2)} for i in ranked]
    assert [t["ratio"] for t in top] == [8315.0, 5477.0, 1008.0] and top[0]["channelMax"] == 3646.0 and top[0]["channelMedian"] == 0.44
    medlayer = next(i for i, r in enumerate(act) if float(r["max_over_median"]) == med and r["layer"].endswith("k_proj"))
    w = _l63_csv("w8a8-error.csv")
    import re
    split = next(r for r in w if r["method"].startswith("LLM.int8"))
    outlier_channels = int(re.search(r"(\d+) outlier channels", split["method"]).group(1))
    errs = [l63h(r["output_error_pct"], 2) for r in w]
    assert errs == [1.16, 5.47, 2.37, 0.59] and outlier_channels == 115 and med == 16.0
    out = VOL6_DIAGRAMS / "ch-6-3-06.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py", "_sources": _l63_src("activation-outliers.csv", "w8a8-error.csv"),
        "ratios": ratios, "median": med, "medianLayer": _l63_short(act[medlayer]["layer"]), "medianLayerIndex": medlayer, "top": top,
        "errorLayer": _l63_short(w[0]["layer"]), "errors": errs, "outlierChannels": outlier_channels,
    })
    return out


def build_ch_6_3_07() -> Path:
    f = l63_formats()
    prof = _l63_csv("decode-profile.csv")
    vram = int(next(r for r in read_csv("lab-4-1-roofline/specs.csv") if r["key"] == "vram_bytes")["value"])
    b7 = load_models()["published_configs_for_kv_cache_presets"]["qwen2.5-7b-instruct"]
    params7 = load_models()["quantization_sibling_note"]["same_family_permissive_alternatives"][0]["parameters"]
    assert vram == 12488343552 and b7["weights_bytes_fp16_from_parameters"] == params7 * 2
    fmts = []
    for key, label in (("16", "16-bit"), ("8", "8-bit"), ("4", "4-bit (NF4)"), ("7b", "7 B 4-bit (NF4)")):
        d = f[key]
        fmts.append({"label": label, "gb": d["gb"], "ppl": d["ppl"], "eagerMs": d["eagerMs"], "graphMs": d["graphMs"], "ceilingMs": d["ceilingMs"]})
    rows = [{"kernels": int(r["kernels"]), "gpuBusyMs": l63h(r["gpu_busy_ms"], 2), "pythonMs": l63h(r["python_issue_ms"], 2)} for r in prof]
    assert [r["kernels"] for r in rows] == [1169, 3917, 1141] and [r["gpuBusyMs"] for r in rows] == [11.98, 15.79, 7.95]
    assert [r["pythonMs"] for r in rows] == [28.48, 126.34, 40.57]
    out = VOL6_DIAGRAMS / "ch-6-3-07.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py", "_sources": _l63_src("formats.csv", "decode-profile.csv") + ["data/lab-4-1-roofline/specs.csv", "data/models.json"],
        "formats": fmts, "profile": rows, "vramBytes": vram, "vramGB": l63(vram / 1e9, 2),
        "gb7b16": l63(b7["weights_bytes_fp16_from_parameters"] / 1e9, 1), "params7b": l63(params7 / 1e9, 1),
        "issueRangesMs": [L63_PRINTED["issueRangesMs"][k] for k in ("16-bit", "8-bit", "4-bit")],
        "bandwidthGBs": lab61_facts()["bandwidthGBs"],
    })
    return out


def build_ch_6_3_08() -> Path:
    mb = _l63_csv("dequant-microbench.csv")
    us = [l63(float(r["ms"]) * 1000, 1) for r in mb]
    stored = [int(r["stored_bytes"]) for r in mb]
    err = [l63(r["output_error_pct"], 2) for r in mb]
    slower = l63(us[1] / us[0], 0)
    faster = l63(us[0] / us[2], 2)
    fewer = l63(stored[0] / stored[2], 2)
    assert us == [85.7, 1033.7, 43.5] and err == [0.0, 12.22, 9.36] and (slower, faster, fewer) == (12.0, 1.97, 3.56)
    out = VOL6_DIAGRAMS / "ch-6-3-08.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py", "_sources": _l63_src("dequant-microbench.csv"),
        "us": us, "storedMB": [l63(b / 1e6, 2) for b in stored], "errorPct": err, "gbps": [l63(r["effective_GBps"], 0) for r in mb],
        "slower": int(slower), "faster": faster, "fewerBytes": fewer,
    })
    return out


def build_ch_6_3_10() -> Path:
    vc = _l63_csv("verify-cost.csv")
    series = {}
    for r in vc:
        series.setdefault(r["model"], []).append({"tokens": int(r["tokens_in_pass"]), "ms": l63h(r["ms"], 2), "raw": float(r["ms"])})
    a, b = series["1.5B 16-bit"], series["1.5B 4-bit (NF4)"]
    at = lambda s, n: next(p["raw"] for p in s if p["tokens"] == n)
    r16, r4 = l63(at(a, 9) / at(a, 1), 2), l63(at(b, 5) / at(b, 1), 2)
    assert [p["ms"] for p in a] == [12.49, 13.68, 13.75, 13.85, 13.96, 15.14, 15.63, 22.47, 35.47]
    assert [p["ms"] for p in b] == [8.33, 11.1, 12.28, 15.53, 15.85, 16.22, 21.94, 30.9, 46.15] and (r16, r4) == (1.12, 1.86)
    out = VOL6_DIAGRAMS / "ch-6-3-10.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py", "_sources": _l63_src("verify-cost.csv"),
        "bit16": [{"tokens": p["tokens"], "ms": p["raw"]} for p in a], "nf4": [{"tokens": p["tokens"], "ms": p["raw"]} for p in b],
        "ratio16At9": r16, "ratio4At5": r4, "k": 4,
    })
    return out


def build_ch_6_3_11() -> Path:
    g = l63_spec_groups()
    rows = _l63_csv("spec-decode.csv")
    ks = [1, 2, 3, 4, 6, 8]
    def series(target: str, mode: str, col: str, kk=ks):
        return [l63(_l63_mean(g[(target, mode, k)], col), 2) for k in kk]
    graph_m, graph_f = series("1.5B 16-bit", "graph", "speedup"), series("1.5B 16-bit", "graph", "predicted_speedup")
    eager_m, eager_f = series("1.5B 16-bit", "eager", "speedup"), series("1.5B 16-bit", "eager", "predicted_speedup")
    nf4 = series("1.5B 4-bit (NF4)", "graph", "speedup", [2, 4])
    assert graph_m == [0.91, 1.03, 1.05, 1.05, 1.03, 0.93] and graph_f == [1.2, 1.25, 1.21, 1.17, 1.08, 0.95]
    assert eager_m == [0.68, 0.75, 0.74, 0.73, 0.67, 0.58] and eager_f == [0.98, 0.92, 0.84, 0.78, 0.69, 0.6] and nf4 == [0.74, 0.7]
    band = [{"k": k, "min": min(float(r["speedup"]) for r in g[("1.5B 16-bit", "graph", k)]),
             "max": max(float(r["speedup"]) for r in g[("1.5B 16-bit", "graph", k)])} for k in ks]
    k3 = band[2]
    assert (l63(k3["min"], 2), l63(k3["max"], 2)) == (0.96, 1.24)
    best = max(rows, key=lambda r: float(r["speedup"]))
    alpha_by_prompt = []
    for p in range(6):
        v = [float(r["alpha"]) for r in rows if r["target"] == "1.5B 16-bit" and r["mode"] == "eager" and int(r["prompt"]) == p]
        alpha_by_prompt.append({"prompt": L63_PROMPTS[p], "alpha": l63(statistics.mean(v), 2)})
    alpha_by_prompt.sort(key=lambda a: -a["alpha"])
    assert [a["alpha"] for a in alpha_by_prompt] == [0.96, 0.87, 0.77, 0.77, 0.75, 0.69]
    st = L63_PRINTED["stepMs"]
    c_eager, c_graph = l63(st["eager"]["draft"] / st["eager"]["target"], 2), l63(st["graph"]["draft"] / st["graph"]["target"], 2)
    assert (c_eager, c_graph) == (0.84, 0.48)
    lib = _l63_csv("spec-library.csv")[0]
    diff = _l63_csv("spec-differences.csv")
    differing = sum(1 for r in rows if r["identical_to_plain"] != "True")
    assert differing == len(diff) == 6 and {r["top1_minus_top2"] for r in diff} == {"0.016"}
    out = VOL6_DIAGRAMS / "ch-6-3-11.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py", "_sources": _l63_src("spec-decode.csv", "acceptance-by-position.csv", "spec-library.csv", "spec-differences.csv"),
        "ks": ks, "graphMeasured": graph_m, "graphFormula": graph_f, "eagerMeasured": eager_m, "eagerFormula": eager_f,
        "nf4Ks": [2, 4], "nf4Measured": nf4, "graphBand": band,
        "best": {"speedup": l63(best["speedup"], 3), "k": int(best["k"]), "alpha": l63(best["alpha"], 2), "prompt": L63_PROMPTS[int(best["prompt"])]},
        "k3": {"min": l63(k3["min"], 2), "max": l63(k3["max"], 2), "minPrompt": L63_PROMPTS[int(next(r for r in g[("1.5B 16-bit", "graph", 3)] if float(r["speedup"]) == k3["min"])["prompt"])],
               "maxPrompt": L63_PROMPTS[int(next(r for r in g[("1.5B 16-bit", "graph", 3)] if float(r["speedup"]) == k3["max"])["prompt"])]},
        "alphaByPrompt": alpha_by_prompt,
        "stepMs": st, "cEager": c_eager, "cGraph": c_graph,
        "library": {"speedup": l63(lib["speedup"], 2), "assistedS": l63(lib["assisted_s"], 2), "plainS": l63(lib["plain_s"], 2),
                    "range": L63_PRINTED["libraryRange"], "newTokens": int(lib["new_tokens"])},
        "runs": len(rows), "differing": differing, "gap": l63(diff[0]["top1_minus_top2"], 3),
    })
    return out


def build_lab_6_3_01() -> Path:
    f = l63_formats()
    scan = [float(r["max_over_std"]) for r in _l63_csv("weight-scan.csv")]
    qe = _l63_csv("quant-error.csv")
    big = lambda g: next(r for r in qe if r["matrix"] == "largest max/std" and r["bits"] == "4" and r["group"] == g)["output_error_pct"]
    mb = _l63_csv("dequant-microbench.csv")
    act = _l63_csv("activation-outliers.csv")
    top = max(act, key=lambda r: float(r["max_over_median"]))
    w = _l63_csv("w8a8-error.csv")
    rows = _l63_csv("spec-decode.csv")
    g = l63_spec_groups()
    ks = [1, 2, 3, 4, 6, 8]
    graph = [l63(_l63_mean(g[("1.5B 16-bit", "graph", k)], "speedup"), 2) for k in ks]
    eager = [l63(_l63_mean(g[("1.5B 16-bit", "eager", k)], "speedup"), 2) for k in ks]
    alpha = l63(statistics.mean(float(r["alpha"]) for r in rows if r["target"] == "1.5B 16-bit"), 2)
    ident = sum(1 for r in rows if r["identical_to_plain"] == "True")
    pc = {r["model"] + r["window"]: r for r in _l63_csv("ppl-comparability.csv")}
    q = next(r for r in _l63_csv("ppl-comparability.csv") if r["model"] == "Qwen2.5-0.5B" and r["window"] == "256")
    q1 = next(r for r in _l63_csv("ppl-comparability.csv") if r["model"] == "Qwen2.5-0.5B" and r["window"] == "1024")
    fail = _l63_csv("spec-failure.csv")[0]
    us = [float(r["ms"]) * 1000 for r in mb]
    a = L63_PRINTED["playground7a"]
    assert (l63(q["ppl"], 1), l63(q1["ppl"], 1), l63(fail["alpha"], 2), l63(fail["speedup"], 2), ident) == (23.7, 16.2, 0.03, 0.46, 78)
    out = VOL6_DIAGRAMS / "lab-6-3-01.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": _l63_src("weight-scan.csv", "quant-error.csv", "formats.csv", "dequant-microbench.csv", "activation-outliers.csv",
                             "w8a8-error.csv", "spec-decode.csv", "ppl-comparability.csv", "spec-failure.csv"),
        "matrices": len(scan), "ratioMin": min(scan), "ratioMax": max(scan),
        "int4OneScalePct": l63(big("tensor"), 0), "int4G128Pct": l63(big("128"), 1),
        "gb": [f[k]["gb"] for k in ("16", "8", "4", "7b")], "ppl": [f[k]["ppl"] for k in ("16", "8", "4", "7b")],
        "eagerMs": [f[k]["eagerMs"] for k in ("16", "8", "4")], "graphMs": [f["16"]["graphMs"], None, f["4"]["graphMs"]],
        "slower": int(l63(us[1] / us[0], 0)), "faster": l63(us[0] / us[2], 2),
        "channelMax": l63(top["max_channel_absmax"], 0), "channelMedian": l63(top["median_channel_absmax"], 2),
        "splitErrorPct": l63(next(r for r in w if r["method"].startswith("LLM.int8"))["output_error_pct"], 2),
        "alpha": alpha, "bestGraphSpeedup": max(graph), "eagerSpeedupMin": min(eager), "eagerSpeedupMax": max(eager),
        "identical": ident, "runs": len(rows),
        "playground7a": a, "ppl256": l63(q["ppl"], 1), "ppl1024": l63(q1["ppl"], 1),
        "gpt2Alpha": l63(fail["alpha"], 2), "gpt2Speedup": l63(fail["speedup"], 2),
    })
    return out




LAB43 = DATA_DIR / "lab-4-3-triton"


def _lab43_softmax_map() -> dict[tuple[int, str], dict[str, str]]:
    return {(int(r["n_cols"]), r["variant"]): r for r in read_csv_path(LAB43 / "softmax.csv")}


def _lab43_attn_rows() -> list[dict[str, str]]:
    return read_csv_path(LAB43 / "attention-bench.csv")


def _lab43_io_map() -> dict[int, dict[str, str]]:
    return {int(r["T"]): r for r in read_csv_path(LAB43 / "io-model.csv")}


def build_ch_4_3_01() -> Path:
    """Ch 4.3 at a glance: measured RTX 3060 headline badges from Lab 4.3 CSVs."""
    facts = lab41_facts()
    sm = _lab43_softmax_map()
    attn = {(int(r["T"]), r["variant"]): r for r in _lab43_attn_rows()}

    sm_naive_4k = float(sm[(4096, "naive_5op")]["ms"])
    sm_triton_4k = float(sm[(4096, "triton_fused")]["ms"])
    sm_triton_gbs = float(sm[(4096, "triton_fused")]["effective_gbs"])
    sm_speedup = sm_naive_4k / sm_triton_4k

    naive_4k = attn[(4096, "naive")]
    sdpa_4k = attn[(4096, "sdpa_flash")]
    sdpa_16k = attn[(16384, "sdpa_flash")]
    oom_t = min(int(r["T"]) for r in _lab43_attn_rows() if r["variant"] == "naive" and r["status"] == "OOM")

    speedup_4k = float(naive_4k["ms"]) / float(sdpa_4k["ms"])
    vram_ratio_4k = float(naive_4k["peak_mib"]) / float(sdpa_4k["peak_mib"])
    fp16_ceil_tflops = facts["bestFp16GFlops"] / 1000.0
    sdpa_16k_tflops = float(sdpa_16k["tflops"])
    pct_roof = round(100.0 * sdpa_16k_tflops / fp16_ceil_tflops)

    return write_vol4(
        "ch-4-3-01",
        {
            "oomT": f"{oom_t:,}",
            "naive4kTflops": f"{float(naive_4k['tflops']):.2f}",
            "softmaxSpeedup": f"{sm_speedup:.2f} ×",
            "softmaxGbs": f"{sm_triton_gbs:.1f}",
            "attnSpeedup4k": f"{speedup_4k:.1f} ×",
            "sdpa4kMs": f"{float(sdpa_4k['ms']):.2f}",
            "vramRatio4k": f"{round(vram_ratio_4k)} ×",
            "sdpa4kMib": f"{float(sdpa_4k['peak_mib']):.1f}",
            "sdpa16kTflops": f"{sdpa_16k_tflops:.2f}",
            "sdpa16kPctRoof": f"{pct_roof} %",
        },
        [
            "data/lab-4-3-triton/softmax.csv",
            "data/lab-4-3-triton/attention-bench.csv",
            f"data/{LAB41}/matmul.csv",
        ],
    )


def build_ch_4_3_02() -> Path:
    """Unfused vs fused softmax memory traffic and measured Triton results (Lab 4.3)."""
    facts = lab41_facts()
    sm = _lab43_softmax_map()
    bw_ceil = facts["bestBandwidthGBs"]

    def pack(n_cols: int, variant: str, label: str) -> dict:
        r = sm[(n_cols, variant)]
        return {
            "variant": variant,
            "label": label,
            "nCols": n_cols,
            "idealBytes": int(r["ideal_bytes_per_el"]),
            "ms": float(r["ms"]),
            "msLabel": f"{float(r['ms']):.4f}",
            "effectiveGbs": float(r["effective_gbs"]),
            "effectiveGbsLabel": f"{float(r['effective_gbs']):.1f}",
            "actualGbs": float(r["actual_gbs"]),
            "actualGbsLabel": f"{float(r['actual_gbs']):.1f}",
        }

    bars4096 = [
        pack(4096, "naive_5op", "naive 5-op"),
        pack(4096, "torch_softmax", "torch.softmax"),
        pack(4096, "triton_fused", "Triton fused"),
    ]
    naive4k, _, triton4k = bars4096
    speedup_4k = naive4k["ms"] / triton4k["ms"]
    pct_ceil_4k = 100.0 * triton4k["effectiveGbs"] / bw_ceil

    naive8k = pack(8192, "naive_5op", "naive 5-op")
    triton8k = pack(8192, "triton_fused", "Triton fused")
    triton3k = pack(3000, "triton_fused", "Triton fused")
    torch3k = pack(3000, "torch_softmax", "torch.softmax")

    return write_vol4(
        "ch-4-3-02",
        {
            "bwCeilingGbs": bw_ceil,
            "bwCeilingLabel": f"{bw_ceil:.1f}",
            "bars4096": bars4096,
            "speedup4kLabel": f"{speedup_4k:.2f} ×",
            "pctCeiling4kLabel": f"{pct_ceil_4k:.1f} %",
            "note8192": {
                "tritonMs": triton8k["msLabel"],
                "tritonGbs": triton8k["effectiveGbsLabel"],
                "speedup": f"{naive8k['ms'] / triton8k['ms']:.2f} ×",
            },
            "note3000": {
                "tritonMs": f"{triton3k['ms']:.3f}",  # 3 dp: CSV keeps 5 dp, so a 4th would round off from the chapter's 0.2967
                "tritonGbs": triton3k["effectiveGbsLabel"],
                "torchMs": f"{torch3k['ms']:.3f}",
            },
        },
        [
            "data/lab-4-3-triton/softmax.csv",
            f"data/{LAB41}/bandwidth.csv",
            f"data/{LAB41}/specs.csv",
        ],
    )


def build_ch_4_3_04() -> Path:
    """FlashAttention tiling SRAM/VRAM numbers and IO at T = 4,096 (Lab 4.3)."""
    facts = lab41_facts()
    io4k = _lab43_io_map()[4096]
    B = int(io4k["B"])
    H = int(io4k["H"])
    D = int(io4k["D"])
    T = int(io4k["T"])

    qkvo_mib = float(io4k["qkvo_mib"])
    one_tt_mib = float(io4k["one_tt_mib"])
    std_io_mib = float(io4k["std_3kernel_io_mib"])
    flash_nc_mib = float(io4k["flash_br128_noncausal_io_mib"])
    flash_c_mib = float(io4k["flash_br128_causal_io_mib"])

    # Causal attention FLOPs: 2 * B * H * T^2 * D
    causal_flops = 2 * B * H * T * T * D
    # The 3-kernel standard path computes every score (no causal skipping): 4 * B * H * T^2 * D
    # (Ch 4.3: 206.2 GFLOP / 6.54 GB = 31.5 FLOP/byte; technical review d-4).
    full_flops = 2 * causal_flops
    std_ai = full_flops / (std_io_mib * 1024 * 1024)
    flash_c_ai = causal_flops / (flash_c_mib * 1024 * 1024)

    return write_vol4(
        "ch-4-3-04",
        {
            "B": B,
            "H": H,
            "D": D,
            "T": T,
            "vramGB": facts["vramGB"],
            "bwGbs": f"{facts['bestBandwidthGBs']:.1f}",
            "sharedKB": facts["sharedPerSmBytes"] // 1024,
            "registersKB": facts["registersKB"],
            "sharedTheoreticalTBs": f"{facts['sharedTheoreticalTBs']:.1f}",
            "ridgeFp16": f"{facts['ridgeMeasuredFp16']:.1f}",
            "qkvoMib": f"{qkvo_mib:,.0f}",
            "oneTtMib": f"{one_tt_mib:,.0f}",
            "stdIoMib": f"{std_io_mib:,.0f}",
            "stdAi": f"{std_ai:.1f}",
            "flashNcIoMib": f"{flash_nc_mib:,.0f}",
            "flashNcRatio": f"{std_io_mib / flash_nc_mib:.1f} ×",
            "flashCausalIoMib": f"{flash_c_mib:,.0f}",
            "flashCausalRatio": f"{std_io_mib / flash_c_mib:.1f} ×",
            "flashCausalAi": f"{flash_c_ai:.0f}",
        },
        [
            "data/lab-4-3-triton/io-model.csv",
            f"data/{LAB41}/specs.csv",
            f"data/{LAB41}/bandwidth.csv",
            f"data/{LAB41}/matmul.csv",
        ],
    )


def _lab43_attention_series() -> tuple[list[int], list[dict], int]:
    rows = _lab43_attn_rows()
    order = [
        ("naive", "naive"),
        ("sdpa_flash", "sdpa_flash"),
        ("triton_flash", "triton_flash"),
    ]
    by_var: dict[str, list[dict]] = {}
    sizes: set[int] = set()
    oom_t = None
    for r in rows:
        t = int(r["T"])
        sizes.add(t)
        v = r["variant"]
        if r["status"] == "ok":
            by_var.setdefault(v, []).append({
                "T": t,
                "ms": float(r["ms"]),
                "peak_mib": float(r["peak_mib"]),
                "extra_mib": float(r["extra_mib"]),
                "tflops": float(r["tflops"]),
            })
        elif v == "naive" and r["status"] == "OOM" and (oom_t is None or t < oom_t):
            oom_t = t
    for pts in by_var.values():
        pts.sort(key=lambda p: p["T"])
    assert oom_t is not None
    series = [{"id": vid, "label": label, "points": by_var[vid]} for vid, label in order]
    return sorted(sizes), series, oom_t


def build_ch_4_3_05() -> Path:
    """Measured attention forward time vs T on RTX 3060 (Lab 4.3)."""
    facts = lab41_facts()
    sizes, series, oom_t = _lab43_attention_series()
    by_id = {s["id"]: {p["T"]: p for p in s["points"]} for s in series}

    naive_tflops = [p["tflops"] for p in by_id["naive"].values()]
    fp16_ceil_tflops = facts["bestFp16GFlops"] / 1000.0
    sdpa_16k = by_id["sdpa_flash"][16384]

    return write_vol4(
        "ch-4-3-05",
        {
            "sizes": sizes,
            "oomT": oom_t,
            "series": [
                {
                    "id": s["id"],
                    "label": s["label"],
                    "points": [{"T": p["T"], "ms": p["ms"], "tflops": p["tflops"]} for p in s["points"]],
                }
                for s in series
            ],
            "annotations": {
                "speedup4k": f"{by_id['naive'][4096]['ms'] / by_id['sdpa_flash'][4096]['ms']:.1f} ×",
                "naive4kMs": f"{by_id['naive'][4096]['ms']:.2f}",
                "sdpa4kMs": f"{by_id['sdpa_flash'][4096]['ms']:.2f}",
                "speedup6k": f"{by_id['naive'][6144]['ms'] / by_id['sdpa_flash'][6144]['ms']:.1f} ×",
                "sdpa16kMs": f"{sdpa_16k['ms']:.2f}",
                "sdpa16kTflops": f"{sdpa_16k['tflops']:.2f}",
                "sdpa16kPctRoof": f"{100.0 * sdpa_16k['tflops'] / fp16_ceil_tflops:.1f} %",
                "naiveTflopsRange": f"{min(naive_tflops):.2f}–{max(naive_tflops):.2f}",
            },
        },
        [
            "data/lab-4-3-triton/attention-bench.csv",
            f"data/{LAB41}/matmul.csv",
        ],
    )


def build_ch_4_3_06() -> Path:
    """Measured peak VRAM vs T on RTX 3060 (Lab 4.3)."""
    sp = lab41_specs()
    vram_bytes = int(sp["vram_bytes"])
    usable_mib = int(vram_bytes // (1024 * 1024))
    usable_gib = vram_bytes / (1024 ** 3)

    sizes, series, oom_t = _lab43_attention_series()
    by_id = {s["id"]: {p["T"]: p for p in s["points"]} for s in series}
    io_map = _lab43_io_map()

    sdpa_16k_mib = by_id["sdpa_flash"][16384]["peak_mib"]
    triton_16k_mib = by_id["triton_flash"][16384]["peak_mib"]
    qkvo_16k_mib = float(io_map[16384]["qkvo_mib"])
    stats_16k_mib = sdpa_16k_mib - triton_16k_mib
    oom_one_matrix_gib = float(io_map[oom_t]["one_tt_mib"]) / 1024.0

    return write_vol4(
        "ch-4-3-06",
        {
            "sizes": sizes,
            "oomT": oom_t,
            "usableVramMib": usable_mib,
            "usableVramGibLabel": f"{usable_gib:.2f} GiB",
            "oomMatrixGibLabel": f"{oom_one_matrix_gib:.2f} GiB",
            "series": [
                {
                    "id": s["id"],
                    "label": s["label"],
                    "points": [
                        {"T": p["T"], "peak_mib": p["peak_mib"], "extra_mib": p["extra_mib"]}
                        for p in s["points"]
                    ],
                }
                for s in series
            ],
            "annotations": {
                "naive4kMib": f"{by_id['naive'][4096]['peak_mib']:,.0f}",
                "sdpa4kMib": f"{by_id['sdpa_flash'][4096]['peak_mib']:.1f}",
                "ratio4k": f"{round(by_id['naive'][4096]['peak_mib'] / by_id['sdpa_flash'][4096]['peak_mib'])} ×",
                "naive6kMib": f"{by_id['naive'][6144]['peak_mib']:,.0f}",
                "sdpa6kMib": f"{by_id['sdpa_flash'][6144]['peak_mib']:.1f}",
                "ratio6k": f"{by_id['naive'][6144]['peak_mib'] / by_id['sdpa_flash'][6144]['peak_mib']:.1f} ×",
                "sdpa16kMib": f"{sdpa_16k_mib:.1f}",
                "triton16kMib": f"{triton_16k_mib:.1f}",
                "qkvo16kMib": f"{qkvo_16k_mib:.0f}",
                "stats16kMib": f"{stats_16k_mib:.1f}",
            },
        },
        [
            "data/lab-4-3-triton/attention-bench.csv",
            "data/lab-4-3-triton/io-model.csv",
            f"data/{LAB41}/specs.csv",
        ],
    )


def build_lab_4_3_01() -> Path:
    """Lab 4.3 'what you will build': measured RTX 3060 badges from Lab 4.3 CSVs."""
    sm = _lab43_softmax_map()
    sizes, series, oom_t = _lab43_attention_series()
    by_id = {s["id"]: {p["T"]: p for p in s["points"]} for s in series}
    io_map = _lab43_io_map()

    sm_naive_4k = float(sm[(4096, "naive_5op")]["ms"])
    sm_triton_4k = float(sm[(4096, "triton_fused")]["ms"])
    sm_triton_gbs = float(sm[(4096, "triton_fused")]["effective_gbs"])
    oom_inputs_mib = float(io_map[oom_t]["qkvo_mib"]) * 3.0 / 4.0  # Q, K, V only
    oom_matrix_gib = float(io_map[oom_t]["one_tt_mib"]) / 1024.0

    return write_vol4(
        "lab-4-3-01",
        {
            "softmaxMs": f"{sm_triton_4k:.4f}",
            "softmaxGbs": f"{sm_triton_gbs:.1f}",
            "softmaxSpeedup": f"{sm_naive_4k / sm_triton_4k:.2f} ×",
            "triton4kMs": f"{by_id['triton_flash'][4096]['ms']:.2f}",
            "triton4kTflops": f"{by_id['triton_flash'][4096]['tflops']:.2f}",
            "sdpaSpeedup4k": f"{by_id['naive'][4096]['ms'] / by_id['sdpa_flash'][4096]['ms']:.1f} ×",
            "sdpa16kMib": f"{by_id['sdpa_flash'][16384]['peak_mib']:.1f}",
            "sdpa8kMib": f"{by_id['sdpa_flash'][oom_t]['peak_mib']:.1f}",
            "oomT": f"{oom_t:,}",
            "oomInputsMib": f"{oom_inputs_mib:.0f}",
            "oomMatrixGib": f"{oom_matrix_gib:.2f}",
            # Checkpoint accuracy prints from book/vol-4/lab-4-3.md (not saved in CSV)
            "tiledFp32Diff": "5.36e-07",
            "tritonSdpaDiff": "4.88e-04",
        },
        [
            "data/lab-4-3-triton/softmax.csv",
            "data/lab-4-3-triton/attention-bench.csv",
            "data/lab-4-3-triton/io-model.csv",
            "book/vol-4/lab-4-3.md (checkpoint max-diff figures)",
        ],
    )



LAB53 = DATA_DIR / "lab-5-3-parallel"


VOL5_DIAGRAMS = BOOK_DIR / "vol-5/diagrams"


def _fmt_gb(v: float) -> str:
    if abs(v - round(v)) < 1e-6:
        return f"{int(round(v))}"
    return f"{v:.2f}".rstrip("0").rstrip(".")


def build_ch_5_3_02() -> Path:
    """Data parallelism equivalence check and parameter count (Lab 5.3)."""
    ddp = {(r["dtype"], int(r["processes"])): r for r in read_csv_path(LAB53 / "ddp-equivalence.csv")}
    fsdp = read_csv_path(LAB53 / "fsdp-check.csv")
    total_params = int(fsdp[0]["total_params"])
    out = VOL5_DIAGRAMS / "ch-5-3-02.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": [
            "data/lab-5-3-parallel/ddp-equivalence.csv",
            "data/lab-5-3-parallel/fsdp-check.csv",
        ],
        "totalParams": total_params,
        "totalParamsLabel": f"{total_params:,}",
        "float32Procs2": f"{float(ddp[('float32', 2)]['grad_max_abs_diff']):.2e}",
        "float32Procs4": f"{float(ddp[('float32', 4)]['grad_max_abs_diff']):.2e}",
        "float64Procs2": f"{float(ddp[('float64', 2)]['grad_max_abs_diff']):.2e}",
        "float64Procs4": f"{float(ddp[('float64', 4)]['grad_max_abs_diff']):.2e}",
    })
    return out


def build_ch_5_3_03() -> Path:
    """Ring all-reduce per-worker traffic table from ring-cost.csv (Lab 5.3)."""
    rows = [
        {
            "n": int(r["workers_N"]),
            "traffic": float(r["per_worker_traffic_in_units_of_S"]),
            "label": f"{float(r['per_worker_traffic_in_units_of_S']):.4f}",
        }
        for r in read_csv_path(LAB53 / "ring-cost.csv")
    ]
    rows.sort(key=lambda r: r["n"])
    out = VOL5_DIAGRAMS / "ch-5-3-03.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-5-3-parallel/ring-cost.csv"],
        "ringCost": rows,
    })
    return out


def build_ch_5_3_04() -> Path:
    """ZeRO stages memory per GPU for 7 B on 8 GPUs and 7.5 B on 64 GPUs (Lab 5.3)."""
    rows = read_csv_path(LAB53 / "zero-memory.csv")
    case_7b = [r for r in rows if r["case"] == "7 B on 8 GPUs"]
    case_paper = [r for r in rows if r["case"].startswith("7.5 B on 64 GPUs")]

    # Breakdown from the 16 B/param formula: weights 2, gradients 2, optimizer state K = 12 (sharded by N = 8)
    stage_meta = {
        "plain data parallel": ("(2+2+12) = 16", 1, 1, 1),
        "ZeRO-1": ("(2+2+12/8) = 5.5", 1, 1, 8),
        "ZeRO-2": ("(2+14/8) = 3.75", 1, 8, 8),
        "ZeRO-3": ("(16/8) = 2", 8, 8, 8),
    }
    bars = []
    for r in case_7b:
        stage = r["stage"]
        params = float(r["parameters"])
        total_gb = float(r["GB_per_gpu"])
        formula, dw, dg, do = stage_meta[stage]
        w_gb = (2.0 / dw) * params / 1e9
        g_gb = (2.0 / dg) * params / 1e9
        o_gb = (12.0 / do) * params / 1e9
        assert abs((w_gb + g_gb + o_gb) - total_gb) < 1e-6, (stage, w_gb + g_gb + o_gb, total_gb)
        bars.append({
            "stage": stage,
            "formula": formula,
            "bytesPerParam": float(r["bytes_per_param"]),
            "weightsGB": w_gb,
            "gradsGB": g_gb,
            "optGB": o_gb,
            "totalGB": total_gb,
            "weightsLabel": _fmt_gb(w_gb),
            "gradsLabel": _fmt_gb(g_gb),
            "optLabel": _fmt_gb(o_gb),
            "totalLabel": _fmt_gb(total_gb),
        })

    paper_ours = [_fmt_gb(round(float(r["GB_per_gpu"]), 2)) for r in case_paper]
    out = VOL5_DIAGRAMS / "ch-5-3-04.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-5-3-parallel/zero-memory.csv"],
        "bars": bars,
        "paperCheckOurs": " / ".join(paper_ours),
        # Published figures from Rajbhandari et al. (2019), ZeRO paper Figure 1 (not run here)
        "paperCheckPublished": "120 / 31.4 / 16.6 / 1.9",
    })
    return out


def build_ch_5_3_05() -> Path:
    """Tensor parallelism MLP 2-way split checks (Lab 5.3)."""
    rows = {int(r["ways"]): r for r in read_csv_path(LAB53 / "tensor-parallel-check.csv")}
    r2 = rows[2]
    # Per-tensor and broken-backward differences: the notebook printed them but its CSV does not keep them; the
    # CPU rerun (reruns/printed_outputs.py, same workers) saved them.
    rerun = {
        (int(r["ways"]), int(r["backward_allreduce"])): r
        for r in read_csv_path(LAB53 / "reruns" / "printed_outputs-tp.csv")
    }
    ok2, broken2 = rerun[(2, 1)], rerun[(2, 0)]
    out = VOL5_DIAGRAMS / "ch-5-3-05.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": [
            "data/lab-5-3-parallel/tensor-parallel-check.csv",
            "data/lab-5-3-parallel/reruns/printed_outputs-tp.csv",
        ],
        "ways": 2,
        "paramsPerRank": int(r2["params_per_rank"]),
        "paramsPerRankLabel": f"{int(r2['params_per_rank']):,}",
        "paramsUnsplit": int(r2["params_unsplit"]),
        "paramsUnsplitLabel": f"{int(r2['params_unsplit']):,}",
        "bytesForward": int(r2["bytes_per_forward_allreduce"]),
        "bytesForwardLabel": f"{int(r2['bytes_per_forward_allreduce']):,}",
        "outputDiff": f"{float(r2['worst_max_abs_diff']):.2e}",
        # From the saved CPU rerun (the notebook printed the same figures but did not save them)
        "inputGradDiff": f"{float(ok2['input_grad_diff']):.2e}",
        "noBackwardAllReduceDiff": f"{float(broken2['input_grad_diff']):.2e}",
    })
    return out


def build_ch_5_3_06() -> Path:
    """Pipeline schedule bubble fractions from pipeline-bubble.csv (Lab 5.3)."""
    rows = read_csv_path(LAB53 / "pipeline-bubble.csv")
    p4 = [
        {
            "p": int(r["stages_p"]),
            "m": int(r["micro_batches_m"]),
            "bubble": float(r["idle_fraction_counted"]),
            "label": f"{float(r['idle_fraction_counted']):.4f}",
        }
        for r in rows
        if int(r["stages_p"]) == 4
    ]
    p4.sort(key=lambda r: r["m"])
    p8_32 = next(r for r in rows if int(r["stages_p"]) == 8 and int(r["micro_batches_m"]) == 32)
    p4_4 = next(r for r in p4 if r["m"] == 4)
    out = VOL5_DIAGRAMS / "ch-5-3-06.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-5-3-parallel/pipeline-bubble.csv"],
        "p4Rows": p4,
        "p4m4Label": p4_4["label"],
        "p8m32": {
            "p": 8,
            "m": 32,
            "bubble": float(p8_32["idle_fraction_counted"]),
            "label": f"{float(p8_32['idle_fraction_counted']):.4f}",
        },
        "totalCases": len(rows),
    })
    return out


def build_ch_5_3_07() -> Path:
    """Measured CPU process step time and throughput from scaling.csv (Lab 5.3)."""
    rows = read_csv_path(LAB53 / "scaling.csv")
    best: dict[tuple[str, int], dict[str, str]] = {}
    loads = [float(r["machine_load_avg_1min"]) for r in rows]
    for r in rows:
        key = (r["scenario"], int(r["processes"]))
        if key not in best or float(r["step_ms"]) < float(best[key]["step_ms"]):
            best[key] = r

    def pack(scenario: str) -> list[dict]:
        items = []
        for procs in (1, 2, 4):
            r = best[(scenario, procs)]
            share_raw = r["allreduce_share_of_step"].strip()
            share = float(share_raw) if share_raw else None
            items.append({
                "processes": procs,
                "globalBatch": int(r["global_batch"]),
                "perRankBatch": int(r["per_rank_batch"]),
                "computeMs": float(r["compute_ms"]),
                "waitMs": float(r["wait_ms"]),
                "allreduceMs": float(r["allreduce_ms"]),
                "optMs": float(r["opt_ms"]),
                "stepMs": float(r["step_ms"]),
                "stepLabel": f"{float(r['step_ms']):.1f} ms",
                "allreduceShare": share,
                "allreduceSharePct": f"{share * 100:.1f} %" if share is not None else None,
                "samplesPerS": float(r["samples_per_s"]),
                "samplesLabel": f"{round(float(r['samples_per_s'])):,}",
                "load": float(r["machine_load_avg_1min"]),
            })
        return items

    strong = pack("strong")
    weak = pack("weak")
    strong_ddp = pack("strong-ddp")
    weak_base = weak[0]["samplesPerS"]
    ideal_weak = [
        {"processes": p, "samplesPerS": round(weak_base * p, 1), "samplesLabel": f"{round(weak_base * p):,}"}
        for p in (1, 2, 4)
    ]

    out = VOL5_DIAGRAMS / "ch-5-3-07.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-5-3-parallel/scaling.csv"],
        "strong": strong,
        "weak": weak,
        "strongDdp": strong_ddp,
        "idealWeak": ideal_weak,
        "loadMin": f"{min(loads):.1f}",
        "loadMax": f"{max(loads):.1f}",
    })
    return out


def build_lab_5_3_01() -> Path:
    """Lab 5.3 'what you will build': summary numbers read from Lab 5.3 CSVs."""
    ring = {int(r["workers_N"]): float(r["per_worker_traffic_in_units_of_S"]) for r in read_csv_path(LAB53 / "ring-cost.csv")}
    ddp = {(r["dtype"], int(r["processes"])): r for r in read_csv_path(LAB53 / "ddp-equivalence.csv")}
    zero1 = read_csv_path(LAB53 / "zero1-measured.csv")
    fsdp = {int(r["processes"]): r for r in read_csv_path(LAB53 / "fsdp-check.csv")}
    tp = {int(r["ways"]): r for r in read_csv_path(LAB53 / "tensor-parallel-check.csv")}
    pipe = {(int(r["stages_p"]), int(r["micro_batches_m"])): r for r in read_csv_path(LAB53 / "pipeline-bubble.csv")}

    plain_adam_mb = int(zero1[0]["plain_adam_state_bytes"]) / 1e6
    out = VOL5_DIAGRAMS / "lab-5-3-01.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": [
            "data/lab-5-3-parallel/ring-cost.csv",
            "data/lab-5-3-parallel/ddp-equivalence.csv",
            "data/lab-5-3-parallel/zero1-measured.csv",
            "data/lab-5-3-parallel/fsdp-check.csv",
            "data/lab-5-3-parallel/tensor-parallel-check.csv",
            "data/lab-5-3-parallel/pipeline-bubble.csv",
        ],
        "ringTraffic4": f"{ring[4]:g}",
        "ddpDiff2": f"{float(ddp[('float32', 2)]['grad_max_abs_diff']):.2e}",
        "zero1PlainMB": f"{plain_adam_mb:.2f}",
        "fsdpPerRank2": f"{int(fsdp[2]['max_params_stored_on_one_rank']):,}",
        "fsdpTotal": f"{int(fsdp[2]['total_params']):,}",
        "tpOutputDiff2": f"{float(tp[2]['worst_max_abs_diff']):.2e}",
        "bubble44": f"{float(pipe[(4, 4)]['idle_fraction_counted']):.4f}",
    })
    return out


# ---------------------------------------------------------------------------------------------
# Vol 5: Ch 5.1 and Lab 5.1 (RTX 3060 12 GB, data/lab-5-1-memory/*.csv).
# ---------------------------------------------------------------------------------------------
LAB51 = DATA_DIR / "lab-5-1-memory"
VOL5_EXPLORERS = BOOK_DIR / "vol-5/explorers"


def _fmt_sci_unicode(val: float, digits: int = 2) -> str:
    """Format a float like 9.499e-08 as '9.50×10⁻⁸'."""
    sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    mant, exp = f"{val:.{digits}e}".split("e")
    return f"{mant}×10{str(int(exp)).translate(sup)}"


def _round_half_up_int(val_str: str) -> int:
    return int(Decimal(val_str).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def _load_lab51_configs() -> dict[str, dict[str, str]]:
    return {r["config"]: r for r in read_csv_path(LAB51 / "configs.csv")}


def _load_lab51_max_batch() -> dict[str, dict[str, str]]:
    return {r["config"]: r for r in read_csv_path(LAB51 / "max-batch.csv")}


def build_ch_5_1_01() -> Path:
    """Ch 5.1 at a glance: measured multipliers and headline VRAM/time reduction (Lab 5.1)."""
    cfgs = _load_lab51_configs()
    mb = _load_lab51_max_batch()
    fp32 = cfgs["fp32"]
    bf16 = cfgs["bf16"]
    bf16_ckpt = cfgs["bf16 + ckpt"]
    all3 = cfgs["bf16 + accum + ckpt"]

    bf16_speedup = float(fp32["ms_per_step"]) / float(bf16["ms_per_step"])
    ckpt_pct = (float(bf16_ckpt["ms_per_step"]) / float(bf16["ms_per_step"]) - 1.0) * 100.0
    max_batch_mult = int(mb["bf16 + ckpt"]["max_batch"]) / int(mb["fp32"]["max_batch"])
    vram_mult = float(fp32["peak_alloc_mb"]) / float(all3["peak_alloc_mb"])
    all3_speedup = float(fp32["ms_per_step"]) / float(all3["ms_per_step"])

    out = VOL5_DIAGRAMS / "ch-5-1-01.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": [
            "data/lab-5-1-memory/configs.csv",
            "data/lab-5-1-memory/max-batch.csv",
        ],
        "bf16Speedup": f"{bf16_speedup:.2f}×",
        "ckptOverheadPct": f"+{round(ckpt_pct)} %",
        "maxBatchMult": f"{max_batch_mult:.2f}×",
        "fp32PeakLabel": f"{float(fp32['peak_alloc_mb']):,.1f} MB",
        "all3PeakLabel": f"{float(all3['peak_alloc_mb']):,.1f} MB",
        "vramReductionMult": f"{vram_mult:.2f}×",
        "all3Speedup": f"{all3_speedup:.2f}×",
    })
    return out


def build_ch_5_1_02() -> Path:
    """Static memory breakdown: formula vs measured on RTX 3060 (Lab 5.1 components.csv)."""
    label_map = {
        "weights_fp32": "Weights",
        "gradients_fp32": "Gradients",
        "adamw_states_fp32": "AdamW m + v",
        "total_static": "Total static",
    }
    rows = []
    for r in read_csv_path(LAB51 / "components.csv"):
        key = r["component"]
        rows.append({
            "id": key,
            "label": label_map[key],
            "formulaMB": float(r["formula_mb"]),
            "measuredMB": float(r["measured_mb"]),
            "formulaLabel": f"{float(r['formula_mb']):.2f} MB",
            "measuredLabel": f"{float(r['measured_mb']):.2f} MB",
            "bPerParam": float(r["measured_b_per_param"]),
            "bPerParamLabel": f"{float(r['measured_b_per_param']):.3f} B/p",
        })
    cfgs = _load_lab51_configs()
    n_params = int(cfgs["fp32"]["params"])
    out = VOL5_DIAGRAMS / "ch-5-1-02.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": [
            "data/lab-5-1-memory/components.csv",
            "data/lab-5-1-memory/configs.csv",
        ],
        "params": n_params,
        "paramsLabel": f"{n_params:,}",
        "components": rows,
    })
    return out


def build_ch_5_1_03() -> Path:
    """Activation memory growth vs sequence length T (Lab 5.1 activation-growth.csv)."""
    raw = read_csv_path(LAB51 / "activation-growth.csv")
    specs = [
        ("eager-fp32", "eager", "fp32", "Eager attention (fp32)"),
        ("sdpa-fp32", "sdpa", "fp32", "SDPA (fp32)"),
        ("sdpa-bf16", "sdpa", "bf16", "SDPA (bf16)"),
    ]
    series = []
    seq_lens: set[int] = set()
    for sid, attn, prec, label in specs:
        pts = [
            {
                "seqLen": int(r["seq_len"]),
                "activationsMB": float(r["activations_mb"]),
                "estMB": float(r["est_activations_mb"]),
                "activationsLabel": f"{float(r['activations_mb']):,.2f}",
                "estLabel": f"{float(r['est_activations_mb']):,.2f}",
            }
            for r in raw
            if r["attention"] == attn and r["precision"] == prec
        ]
        pts.sort(key=lambda p: p["seqLen"])
        for p in pts:
            seq_lens.add(p["seqLen"])
        series.append({"id": sid, "label": label, "points": pts})

    eager_1024 = next(p for p in series[0]["points"] if p["seqLen"] == 1024)["activationsMB"]
    sdpa_1024 = next(p for p in series[1]["points"] if p["seqLen"] == 1024)["activationsMB"]
    delta_1024 = eager_1024 - sdpa_1024
    batch_size = int(raw[0]["batch_size"])

    out = VOL5_DIAGRAMS / "ch-5-1-03.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-5-1-memory/activation-growth.csv"],
        "batchSize": batch_size,
        "seqLens": sorted(seq_lens),
        "series": series,
        "deltaAt1024MB": round(delta_1024, 2),
        "deltaAt1024Label": f"+{round(delta_1024):,} MB",
    })
    return out


def build_ch_5_1_05() -> Path:
    """Gradient accumulation timeline & equivalence numbers (Lab 5.1 configs.csv, accum-equiv.csv)."""
    cfgs = _load_lab51_configs()
    eq = {r["precision"]: r for r in read_csv_path(LAB51 / "accum-equiv.csv")}
    full = cfgs["bf16"]
    acc = cfgs["bf16 + accum (4x4)"]

    out = VOL5_DIAGRAMS / "ch-5-1-05.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": [
            "data/lab-5-1-memory/configs.csv",
            "data/lab-5-1-memory/accum-equiv.csv",
        ],
        "full": {
            "actMB": float(full["activations_mb"]),
            "actLabel": f"{float(full['activations_mb']):,.1f} MB",
            "peakMB": float(full["peak_alloc_mb"]),
            "peakLabel": f"{float(full['peak_alloc_mb']):,.1f} MB",
            "staticMB": float(full["static_mb"]),
            "msLabel": f"{float(full['ms_per_step']):.2f} ms",
        },
        "accum": {
            "actMB": float(acc["activations_mb"]),
            "actLabel": f"{float(acc['activations_mb']):,.1f} MB",
            "peakMB": float(acc["peak_alloc_mb"]),
            "peakLabel": f"{float(acc['peak_alloc_mb']):,.1f} MB",
            "staticMB": float(acc["static_mb"]),
            "staticApproxLabel": f"~{round(float(acc['static_mb']))} MB",
            "msLabel": f"{float(acc['ms_per_step']):.2f} ms",
        },
        "equivFp32": _fmt_sci_unicode(float(eq["fp32"]["max_abs_diff"]), 2),
        "equivBf16": _fmt_sci_unicode(float(eq["bf16"]["max_abs_diff"]), 2),
    })
    return out


def build_ch_5_1_06() -> Path:
    """Activation checkpointing measured bf16 step-time overhead (Lab 5.1 configs.csv)."""
    cfgs = _load_lab51_configs()
    bf16_ms = float(cfgs["bf16"]["ms_per_step"])
    ckpt_ms = float(cfgs["bf16 + ckpt"]["ms_per_step"])
    overhead = (ckpt_ms / bf16_ms - 1.0) * 100.0
    out = VOL5_DIAGRAMS / "ch-5-1-06.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-5-1-memory/configs.csv"],
        "bf16OverheadLabel": f"+{overhead:.1f} %",
    })
    return out


def build_ch_5_1_07() -> Path:
    """Six training configs (VRAM + step time) and max single micro-batch on RTX 3060 (Lab 5.1)."""
    cfg_rows = read_csv_path(LAB51 / "configs.csv")
    mb_rows = read_csv_path(LAB51 / "max-batch.csv")

    configs = []
    for r in cfg_rows:
        configs.append({
            "config": r["config"].replace("4x4", "4×4"),
            "staticMB": float(r["static_mb"]),
            "activationsMB": float(r["activations_mb"]),
            "peakMB": float(r["peak_alloc_mb"]),
            "peakLabel": f"{float(r['peak_alloc_mb']):,.1f} MB",
            "ms": float(r["ms_per_step"]),
            "msLabel": f"{float(r['ms_per_step']):.1f} ms",
            "tokensPerS": float(r["tokens_per_s"]),
        })

    fp32_c = next(c for c in configs if c["config"] == "fp32")
    bf16_c = next(c for c in configs if c["config"] == "bf16")
    all3_c = next(c for c in configs if c["config"] == "bf16 + accum + ckpt")
    bf16_speedup = fp32_c["ms"] / bf16_c["ms"]
    bf16_vram_pct = round((1.0 - bf16_c["peakMB"] / fp32_c["peakMB"]) * 100.0)
    all3_vram_mult = fp32_c["peakMB"] / all3_c["peakMB"]
    all3_speedup = fp32_c["ms"] / all3_c["ms"]

    base_batch = int(mb_rows[0]["max_batch"])
    max_batches = []
    for r in mb_rows:
        b = int(r["max_batch"])
        tok_k = float(r["tokens_per_s"]) / 1000.0
        max_batches.append({
            "config": r["config"],
            "maxBatch": b,
            "oomBatch": int(r["oom_batch"]),
            "peakMB": float(r["peak_alloc_mb"]),
            "ms": float(r["ms_per_step"]),
            "tokKLabel": f"{tok_k:.1f} k tok/s",
            "multLabel": f"{b / base_batch:.2f}×",
        })

    out = VOL5_DIAGRAMS / "ch-5-1-07.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": [
            "data/lab-5-1-memory/configs.csv",
            "data/lab-5-1-memory/max-batch.csv",
        ],
        "configs": configs,
        "bf16Callout": f"bf16: {bf16_speedup:.2f}× faster & −{bf16_vram_pct} % VRAM",
        "all3Callout": f"all three: {all3_vram_mult:.2f}× less VRAM & {all3_speedup:.2f}× faster than fp32",
        "maxBatches": max_batches,
    })
    return out


def build_lab_5_1_01() -> Path:
    """Lab 5.1 'what you will build': summary numbers read from all five Lab 5.1 CSVs."""
    comp = {r["component"]: r for r in read_csv_path(LAB51 / "components.csv")}
    act = read_csv_path(LAB51 / "activation-growth.csv")
    cfgs = _load_lab51_configs()
    mb = _load_lab51_max_batch()
    eq = {r["precision"]: r for r in read_csv_path(LAB51 / "accum-equiv.csv")}

    def act_1024(attn: str, prec: str) -> int:
        r = next(x for x in act if x["attention"] == attn and x["precision"] == prec and int(x["seq_len"]) == 1024)
        return _round_half_up_int(r["activations_mb"])

    tot = comp["total_static"]
    out = VOL5_DIAGRAMS / "lab-5-1-01.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": [
            "data/lab-5-1-memory/components.csv",
            "data/lab-5-1-memory/activation-growth.csv",
            "data/lab-5-1-memory/configs.csv",
            "data/lab-5-1-memory/max-batch.csv",
            "data/lab-5-1-memory/accum-equiv.csv",
        ],
        "paramsM": f"{int(cfgs['fp32']['params']) / 1e6:.1f} M",
        "staticMB": f"{float(tot['measured_mb']):.2f} MB",
        "staticBpp": f"{float(tot['measured_b_per_param']):.3f} B/param",
        "eager1024": f"{act_1024('eager', 'fp32'):,} MB",
        "sdpaFp32_1024": f"{act_1024('sdpa', 'fp32'):,}",
        "sdpaBf16_1024": f"{act_1024('sdpa', 'bf16'):,} MB",
        "cfgFp32": f"{_round_half_up_int(cfgs['fp32']['peak_alloc_mb']):,}",
        "cfgAll3": f"{_round_half_up_int(cfgs['bf16 + accum + ckpt']['peak_alloc_mb']):,} MB",
        "maxBatchLo": int(mb["fp32"]["max_batch"]),
        "maxBatchHi": int(mb["bf16 + ckpt"]["max_batch"]),
        "accumDiffFp32": _fmt_sci_unicode(float(eq["fp32"]["max_abs_diff"]), 2),
    })
    return out


def build_train_memory_explorer() -> Path:
    """Training memory calculator presets (SmallGPT N read from Lab 5.1 configs.csv)."""
    cfgs = _load_lab51_configs()
    small_gpt_n = int(cfgs["fp32"]["params"])
    presets = [
        {
            "id": "smallgpt-fp32",
            "label": "Lab 5.1 SmallGPT (29.7 M, fp32, B = 16)",
            "params": small_gpt_n,
            "layers": 8,
            "dModel": 512,
            "batch": 16,
            "seqLen": 512,
            "precision": "fp32",
            "optimizer": "adamw",
            "checkpointing": False,
        },
        {
            "id": "smallgpt-bf16-ckpt",
            "label": "Lab 5.1 SmallGPT (29.7 M, bf16 + ckpt, B = 16)",
            "params": small_gpt_n,
            "layers": 8,
            "dModel": 512,
            "batch": 16,
            "seqLen": 512,
            "precision": "autocast",
            "optimizer": "adamw",
            "checkpointing": True,
        },
        {
            "id": "gpt2-small-bf16",
            "label": "GPT-2 small (124 M, bf16, B = 8, T = 1024)",
            "params": 124439808,
            "layers": 12,
            "dModel": 768,
            "batch": 8,
            "seqLen": 1024,
            "precision": "autocast",
            "optimizer": "adamw",
            "checkpointing": False,
        },
        {
            "id": "llm-7b-bf16",
            "label": "7 B LLM (bf16, B = 1, T = 4096)",
            "params": 7000000000,
            "layers": 32,
            "dModel": 4096,
            "batch": 1,
            "seqLen": 4096,
            "precision": "zero_mixed",
            "optimizer": "adamw",
            "checkpointing": False,
        },
        {
            "id": "llm-7b-inf",
            "label": "7 B LLM (16-bit inference)",
            "params": 7000000000,
            "layers": 32,
            "dModel": 4096,
            "batch": 1,
            "seqLen": 4096,
            "precision": "inference",
            "optimizer": "adamw",
            "checkpointing": False,
        },
        {
            "id": "llm-70b-bf16-ckpt",
            "label": "70 B LLM (bf16 + ckpt, B = 1, T = 4096)",
            "params": 70000000000,
            "layers": 80,
            "dModel": 8192,
            "batch": 1,
            "seqLen": 4096,
            "precision": "zero_mixed",
            "optimizer": "adamw",
            "checkpointing": True,
        },
    ]
    out = VOL5_EXPLORERS / "train-memory.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": [
            "data/lab-5-1-memory/configs.csv",
            "book/vol-5/diagrams/SPECS-ch-5-1.md",
        ],
        "initialPreset": "smallgpt-fp32",
        "presets": presets,
    })
    return out



LAB52 = DATA_DIR / "lab-5-2-scaling"


def _lab52_pred_blocks() -> dict[str, str]:
    rows = read_csv_path(LAB52 / "prediction.csv")
    return next(r for r in rows if r["fitted_on"] == "N (blocks only)")


def _fmt_lr_short(raw: str) -> str:
    """Format '2e-03' -> '2e-3' matching the spec."""
    return raw.strip().replace("e-0", "e-")


def build_ch_5_2_01() -> Path:
    """Ch 5.2 at a glance: measured prediction error from prediction.csv."""
    pred = _lab52_pred_blocks()
    err_pct = float(pred["error_percent"])
    out = VOL5_DIAGRAMS / "ch-5-2-01.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-5-2-scaling/prediction.csv"],
        "errorPct": err_pct,
        "errorPctLabel": f"{err_pct:.2f} %".replace("-", "\u2212"),
    })
    return out


def build_ch_5_2_02() -> Path:
    """Ch 5.2 FLOP check footnote numbers from flop-check.csv."""
    rows = sorted(read_csv_path(LAB52 / "flop-check.csv"), key=lambda r: int(r["n_blocks"]))
    diffs = [
        abs(float(r["counted_per_token"]) - float(r["six_n_plus_head_plus_attention"]))
        / float(r["counted_per_token"])
        * 100.0
        for r in rows
    ]
    small = rows[0]
    large = rows[-1]
    out = VOL5_DIAGRAMS / "ch-5-2-02.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-5-2-scaling/flop-check.csv"],
        "minDiffPct": f"{min(diffs):.1f}",
        "maxDiffPct": f"{max(diffs):.1f}",
        "smallNLabel": f"{round(int(small['n_blocks']) / 1000)} k",
        "smallRatio": f"{float(small['counted_over_six_n']):.1f}",
        "largeNLabel": f"{int(large['n_blocks']) / 1e6:.1f} M",
        "largeRatio": f"{float(large['counted_over_six_n']):.2f}",
    })
    return out


def build_ch_5_2_04() -> Path:
    """Measured validation loss vs 6ND, least-squares fit, and held-back prediction (Lab 5.2)."""
    sweep = sorted(read_csv_path(LAB52 / "sweep.csv"), key=lambda r: int(r["n_blocks"]))
    res_by_key = {
        (int(r["d_model"]), int(r["n_layer"])): r
        for r in read_csv_path(LAB52 / "residuals.csv")
    }
    pred = _lab52_pred_blocks()

    points = []
    for r in sweep:
        d = int(r["d_model"])
        l = int(r["n_layer"])
        res = res_by_key[(d, l)]
        seed_gap = float(r["seed_gap"])
        points.append({
            "d": d,
            "L": l,
            "label": f"({d}, {l})",
            "nBlocks": int(r["n_blocks"]),
            "flops6nd": float(r["flops_6nd"]),
            "valLoss": float(r["val_loss"]),
            "seedGap": seed_gap,
            "halfGap": round(seed_gap / 2.0, 5),
            "bestLr": _fmt_lr_short(r["best_lr"]),
            "isTest": bool(int(r["is_test"])),
            "lineVal": float(res["line"]),
            "residualPct": float(res["residual_percent"]),
        })

    tokens_d = int(sweep[0]["tokens_D"])
    max_gap = max(p["seedGap"] for p in points)
    pt96 = next(p for p in points if p["d"] == 96 and p["L"] == 3)
    other_lrs = sorted({p["bestLr"] for p in points if not (p["d"] == 96 and p["L"] == 3)})
    assert len(other_lrs) == 1, other_lrs

    fitted = [p for p in points if not p["isTest"]]
    test_pt = next(p for p in points if p["isTest"])
    slope = float(pred["slope"])
    err_nats = float(pred["error_nats"])
    err_pct = float(pred["error_percent"])

    out = VOL5_DIAGRAMS / "ch-5-2-04.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": [
            "data/lab-5-2-scaling/sweep.csv",
            "data/lab-5-2-scaling/prediction.csv",
            "data/lab-5-2-scaling/residuals.csv",
        ],
        "tokensD": tokens_d,
        "tokensDLabel": f"{tokens_d:,}",
        "maxSeedGapLabel": f"{max_gap:.3f}",
        "outlier96Label": pt96["label"],
        "outlier96ResidualLabel": f"{abs(pt96['residualPct']):.1f} %",
        "outlier96Lr": pt96["bestLr"],
        "otherLr": other_lrs[0],
        "fit": {
            "slope": slope,
            "alphaLabel": f"{abs(slope):.3f}",
            "r2Log": float(pred["r2_log"]),
            "r2Label": f"{float(pred['r2_log']):.2f}",
            "predictedLoss": float(pred["predicted_loss"]),
            "predictedLabel": f"{float(pred['predicted_loss']):.4f}",
            "measuredLoss": float(pred["measured_loss"]),
            "measuredLabel": f"{float(pred['measured_loss']):.4f}",
            "errorNats": err_nats,
            "errorNatsLabel": f"{err_nats:.3f}".replace("-", "\u2212"),
            "errorPct": err_pct,
            "errorPctLabel": f"{err_pct:.2f} %".replace("-", "\u2212"),
            "solidStart": {"flops6nd": fitted[0]["flops6nd"], "loss": fitted[0]["lineVal"]},
            "solidEnd": {"flops6nd": fitted[-1]["flops6nd"], "loss": fitted[-1]["lineVal"]},
            "extrapEnd": {"flops6nd": test_pt["flops6nd"], "loss": test_pt["lineVal"]},
        },
        "points": points,
    })
    return out


def build_ch_5_2_06() -> Path:
    """Loss against counted FLOPs across six sizes and three token budgets (Lab 5.2)."""
    grid_rows = read_csv_path(LAB52 / "grid.csv")
    matched_rows = read_csv_path(LAB52 / "matched-compute.csv")

    by_size: dict[tuple[int, int], list[dict[str, str]]] = {}
    for r in grid_rows:
        key = (int(r["d_model"]), int(r["n_layer"]))
        by_size.setdefault(key, []).append(r)

    size_order = sorted(by_size.keys(), key=lambda k: int(by_size[k][0]["n_blocks"]))
    series = []
    for d, l in size_order:
        pts_raw = sorted(by_size[(d, l)], key=lambda r: float(r["fraction"]))
        series.append({
            "id": f"{d}-{l}",
            "label": f"({d}, {l})",
            "d": d,
            "L": l,
            "nBlocks": int(pts_raw[0]["n_blocks"]),
            "points": [
                {
                    "fraction": float(r["fraction"]),
                    "tokensD": int(r["tokens_D"]),
                    "flopsCounted": float(r["flops_counted"]),
                    "valLoss": float(r["val_loss"]),
                    "tokensPerParamBlocks": float(r["tokens_per_param_blocks"]),
                    "onFrontier": bool(int(r["on_frontier"])),
                }
                for r in pts_raw
            ],
        })

    frontier = sorted(
        [
            {
                "label": f"({int(r['d_model'])}, {int(r['n_layer'])})",
                "d": int(r["d_model"]),
                "L": int(r["n_layer"]),
                "fraction": float(r["fraction"]),
                "flopsCounted": float(r["flops_counted"]),
                "valLoss": float(r["val_loss"]),
            }
            for r in grid_rows
            if int(r["on_frontier"]) == 1
        ],
        key=lambda p: p["flopsCounted"],
    )

    grid_lookup = {
        (int(r["d_model"]), int(r["n_layer"]), float(r["fraction"])): r
        for r in grid_rows
    }

    def pack_pair(small_key: tuple[int, int, float], big_key: tuple[int, int, float]) -> dict:
        s_str = f"({small_key[0]},{small_key[1]}) f={small_key[2]}"
        b_str = f"({big_key[0]},{big_key[1]}) f={big_key[2]}"
        m = next(r for r in matched_rows if r["small"] == s_str and r["big"] == b_str)
        sg = grid_lookup[small_key]
        bg = grid_lookup[big_key]
        return {
            "winner": m["winner"],
            "small": {
                "label": f"({small_key[0]}, {small_key[1]})",
                "fraction": small_key[2],
                "tokensMLabel": f"{int(m['tokens_small']) / 1e6:.1f} M",
                "flopsCounted": float(sg["flops_counted"]),
                "valLoss": float(sg["val_loss"]),
                "lossLabel": f"{float(m['loss_small']):.4f}",
                "tokensPerParamBlocks": f"{float(sg['tokens_per_param_blocks']):.1f}",
                "nBlocksKLabel": f"{round(int(sg['n_blocks']) / 1000)} k",
            },
            "big": {
                "label": f"({big_key[0]}, {big_key[1]})",
                "fraction": big_key[2],
                "tokensMLabel": f"{int(m['tokens_big']) / 1e6:.1f} M",
                "flopsCounted": float(bg["flops_counted"]),
                "valLoss": float(bg["val_loss"]),
                "lossLabel": f"{float(m['loss_big']):.4f}",
            },
        }

    small_wins = sum(1 for r in matched_rows if r["winner"] == "small, more tokens")

    # Matched pairs are within 20 %, not equal. Where the smaller model has MORE compute, take its loss at the
    # bigger model's compute by log-log interpolation between its two neighbouring budgets (an interpolation, not a
    # run); where it has less compute it keeps its measured loss. Same method as
    # data/lab-5-2-scaling/reruns/csv_arithmetic.py.
    def _parse_cell(text: str) -> tuple[tuple[int, int], float]:
        name, frac = text.split(" f=")
        d_s, l_s = name.strip("()").split(",")
        return (int(d_s), int(l_s)), float(frac)

    def _interp(size: tuple[int, int], compute: float) -> float:
        pts = sorted(
            (float(r["flops_counted"]), float(r["val_loss"]))
            for r in grid_rows
            if (int(r["d_model"]), int(r["n_layer"])) == size
        )
        for (c0, l0), (c1, l1) in zip(pts, pts[1:]):
            if c0 <= compute <= c1:
                return l0 * (compute / c0) ** (math.log(l1 / l0) / math.log(c1 / c0))
        raise ValueError(f"{size}: compute {compute} outside the measured budgets")

    equal_compute_wins = 0
    smaller_more_compute = 0
    for r in matched_rows:
        small_size, _ = _parse_cell(r["small"])
        c_small, c_big = float(r["compute_small"]), float(r["compute_big"])
        if c_small > c_big:
            smaller_more_compute += 1
            small_loss = _interp(small_size, c_big)
        else:
            small_loss = float(r["loss_small"])
        equal_compute_wins += small_loss < float(r["loss_big"])

    out = VOL5_DIAGRAMS / "ch-5-2-06.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": [
            "data/lab-5-2-scaling/grid.csv",
            "data/lab-5-2-scaling/matched-compute.csv",
        ],
        "series": series,
        "frontier": frontier,
        "matchedTotal": len(matched_rows),
        "matchedSmallWins": small_wins,
        "equalComputeSmallWins": equal_compute_wins,
        "smallerHasMoreCompute": smaller_more_compute,
        "pairWin": pack_pair((128, 4, 1.0), (192, 5, 0.5)),
        "pairCounter": pack_pair((64, 2, 1.0), (96, 3, 0.5)),
    })
    return out


def build_lab_5_2_01() -> Path:
    """Lab 5.2 'what you will build': summary figures read from sweep.csv and prediction.csv."""
    sweep = sorted(read_csv_path(LAB52 / "sweep.csv"), key=lambda r: int(r["n_blocks"]))
    pred = _lab52_pred_blocks()
    fit_sizes = [f"({int(r['d_model'])}, {int(r['n_layer'])})" for r in sweep if int(r["is_test"]) == 0]
    test_row = next(r for r in sweep if int(r["is_test"]) == 1)
    tokens_d = int(sweep[0]["tokens_D"])
    n_seeds = int(sweep[0]["n_seeds"])
    err_pct = float(pred["error_percent"])

    out = VOL5_DIAGRAMS / "lab-5-2-01.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": [
            "data/lab-5-2-scaling/sweep.csv",
            "data/lab-5-2-scaling/prediction.csv",
        ],
        "fitSizes": fit_sizes,
        "testSize": f"({int(test_row['d_model'])}, {int(test_row['n_layer'])})",
        "tokensMLabel": f"{tokens_d / 1e6:.1f} M",
        "nSeeds": n_seeds,
        "predictedLabel": f"{float(pred['predicted_loss']):.4f}",
        "measuredLabel": f"{float(pred['measured_loss']):.4f}",
        "errorPctLabel": f"{err_pct:.2f} %".replace("-", "\u2212"),
    })
    return out


# ---------------------------------------------------------------------------
# Ch 5.4 / Lab 5.4: From Predictor to Assistant (data/lab-5-4-finetune/*.csv)
# ---------------------------------------------------------------------------
LAB54 = DATA_DIR / "lab-5-4-finetune"

# Numbers the Lab 5.4 notebook printed and ch-5-4.md quotes, but that are in no CSV
# (the committed notebook has no outputs and counting tokens needs the tokenizer).
# Each is tagged with where the book states it.
_L54_PRINTED = {
    "templateTokens": 36,        # ch-5-4.md part 1: the template of one message is 36 tokens
    "answerShareOfTrainPct": "12.4",  # ch-5-4.md part 2: answers are 12.4 % of all tokens in the 160 examples
    "dpoChosenTokens": "3.8",    # ch-5-4.md part 5: chosen answers average 3.8 tokens
    "dpoRejectedTokens": "43.1", # ch-5-4.md part 5: rejected answers average 43.1 tokens
    # ch-5-4.md 13c table: held-out exactly right, per run (failure-overfit.csv has losses only)
    "overfitExact": {
        "r=4, lr=1e-4": "91.7 %",
        "r=64, lr=1e-4": "100 %",
        "r=64, lr=1e-3": "72.9 %",
    },
}
_L54_PRINTED_SRC = "book/vol-5/ch-5-4.md (numbers printed by the notebook that are in no CSV)"


def _l54_int(v) -> str:
    return f"{int(round(float(v))):,}"


def _l54_pct2(raw: str) -> str:
    """Two decimals, half up, from the CSV string (0.445 -> 0.45)."""
    return str(Decimal(raw).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _l54_measure() -> dict[str, dict[str, str]]:
    return {r["run"]: r for r in read_csv_path(LAB54 / "finetune-measure.csv")}


def _l54_row(m: dict[str, dict[str, str]], run: str) -> dict[str, str]:
    return m[run]


def _l54_pct1(x: float) -> str:
    return str(Decimal(str(x)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def build_ch_5_4_01() -> Path:
    """Ch 5.4 at a glance: LoRA count and the two measured peaks."""
    m = _l54_measure()
    lora8 = _l54_row(m, "LoRA r=8")
    full = _l54_row(m, "full fine-tuning (fp32 weights)")
    out = VOL5_DIAGRAMS / "ch-5-4-01.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-5-4-finetune/finetune-measure.csv"],
        "rank": int(lora8["rank"]),
        "trainable": _l54_int(lora8["trainable_params"]),
        "totalParams": _l54_int(lora8["total_params"]),
        "trainablePct": _l54_pct2(lora8["trainable_pct"]),
        "loraPeakMiB": float(lora8["peak_mib"]),
        "fullPeakMiB": float(full["peak_mib"]),
        "loraPeakLabel": _l54_int(lora8["peak_mib"]),
        "fullPeakLabel": _l54_int(full["peak_mib"]),
    })
    return out


def build_ch_5_4_02() -> Path:
    """Pipeline: the lab's France example (base vs instruct, chat template) and the DPO token averages."""
    rows = read_csv_path(LAB54 / "base-vs-instruct.csv")
    base = next(r for r in rows if r["input_mode"] == "chat template" and r["model"] == "base"
                and r["prompt"] == "What is the capital of France?")
    inst = next(r for r in rows if r["input_mode"] == "chat template" and r["model"] == "instruct"
                and r["prompt"] == "What is the capital of France?")
    head = base["output"].split(" \U0001F44D")[0].strip()
    germ = "What is the capital of Germany?"
    assert germ in base["output"]
    out = VOL5_DIAGRAMS / "ch-5-4-02.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-5-4-finetune/base-vs-instruct.csv", _L54_PRINTED_SRC],
        "prompt": base["prompt"],
        "baseAnswerHead": head,
        "baseNextQuestion": germ,
        "baseStopped": base["stopped_by_end_token"] == "1",
        "instructAnswer": inst["output"].strip(),
        "instructStopped": inst["stopped_by_end_token"] == "1",
        "chosenTokens": _L54_PRINTED["dpoChosenTokens"],
        "rejectedTokens": _L54_PRINTED["dpoRejectedTokens"],
    })
    return out


def build_ch_5_4_03() -> Path:
    """Loss mask over the 60 tokens of one example (chat-template-tokens.csv)."""
    rows = read_csv_path(LAB54 / "chat-template-tokens.csv")
    rows.sort(key=lambda r: int(r["position"]))
    end_id = rows[-1]["token_id"]
    assert rows[-1]["token"] == "<|im_end|>" and rows[-1]["in_loss"] == "1"

    def group_of(r):
        if r["part"] == "answer" and int(r["position"]) == len(rows) - 1:
            return "end"
        return r["part"]

    groups = []
    for r in rows:
        g = group_of(r)
        if not groups or groups[-1]["id"] != g:
            groups.append({"id": g, "start": int(r["position"]), "tokens": []})
        groups[-1]["tokens"].append(r)
    gl = []
    for g in groups:
        toks = g["tokens"]
        gl.append({
            "id": g["id"],
            "start": g["start"],
            "end": g["start"] + len(toks) - 1,
            "count": len(toks),
            "inLoss": all(t["in_loss"] == "1" for t in toks),
            "first": toks[0]["token"],
            "last": toks[-1]["token"],
        })
    zoom = [
        {
            "position": int(r["position"]),
            "token": r["token"],
            "label": r["label"],
            "inLoss": r["in_loss"] == "1",
        }
        for r in rows if int(r["position"]) >= 47
    ]
    n_total = len(rows)
    n_loss = sum(1 for r in rows if r["in_loss"] == "1")
    out = VOL5_DIAGRAMS / "ch-5-4-03.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-5-4-finetune/chat-template-tokens.csv", _L54_PRINTED_SRC],
        "total": n_total,
        "promptTokens": n_total - n_loss,
        "answerTokens": n_loss,
        "sharePct": _l54_pct1(n_loss / n_total * 100),
        "answerShareOfTrainPct": _L54_PRINTED["answerShareOfTrainPct"],
        "nTrainExamples": len(read_csv_path(LAB54 / "triage-train.csv")),
        "groups": gl,
        "zoom": zoom,
    })
    return out


def build_ch_5_4_04() -> Path:
    """LoRA on one q_proj layer: shapes and counts (lora-params.csv, finetune-measure.csv)."""
    lp = {r["layer"]: r for r in read_csv_path(LAB54 / "lora-params.csv")}
    q = lp["q_proj"]
    m = _l54_measure()
    row = _l54_row(m, "LoRA r=8")
    r = int(row["rank"])
    alpha = int(row["alpha"])
    d_in, d_out = int(q["in_features"]), int(q["out_features"])
    a_params, b_params = r * d_in, d_out * r
    assert a_params + b_params == int(q["lora_r8"])
    full = int(q["full_params"])
    out = VOL5_DIAGRAMS / "ch-5-4-04.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": [
            "data/lab-5-4-finetune/lora-params.csv",
            "data/lab-5-4-finetune/finetune-measure.csv",
        ],
        "dIn": d_in,
        "dOut": d_out,
        "rank": r,
        "alpha": alpha,
        "alphaOverR": alpha // r,
        "fullWeights": f"{full:,}",
        "aParams": f"{a_params:,}",
        "bParams": f"{b_params:,}",
        "loraParams": f"{int(q['lora_r8']):,}",
        "layerPct": _l54_pct2(str(int(q["lora_r8"]) / full * 100)),
    })
    return out


def build_ch_5_4_05() -> Path:
    """Trainable parameters: full fine-tuning vs LoRA r = 16/8/4, and the per-block table at r = 8."""
    m = _l54_measure()
    bars = []
    for label, run in [
        ("full fine-tuning", "full fine-tuning (fp32 weights)"),
        ("LoRA r = 16", "LoRA r=16"),
        ("LoRA r = 8", "LoRA r=8"),
        ("LoRA r = 4", "LoRA r=4"),
    ]:
        row = _l54_row(m, run)
        n = int(row["trainable_params"])
        bars.append({
            "label": label,
            "params": n,
            "paramsLabel": f"{n:,}",
            "pctLabel": "100" if run.startswith("full") else _l54_pct2(row["trainable_pct"]),
            "isLora": not run.startswith("full"),
        })
    lp = read_csv_path(LAB54 / "lora-params.csv")
    layers = [{"layer": r["layer"], "r8": f"{int(r['lora_r8']):,}"} for r in lp]
    block = sum(int(r["lora_r8"]) for r in lp)
    r8_total = int(_l54_row(m, "LoRA r=8")["trainable_params"])
    assert r8_total % block == 0
    out = VOL5_DIAGRAMS / "ch-5-4-05.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": [
            "data/lab-5-4-finetune/finetune-measure.csv",
            "data/lab-5-4-finetune/lora-params.csv",
        ],
        "bars": bars,
        "layers": layers,
        "blockTotal": f"{block:,}",
        "nBlocks": r8_total // block,
        "r8Total": f"{r8_total:,}",
    })
    return out


def build_ch_5_4_06() -> Path:
    """Measured peak memory (with static bill) and median step time for six runs."""
    m = _l54_measure()
    runs = [
        ("full fp32", None, "full fine-tuning (fp32 weights)"),
        ("full bf16", None, "full fine-tuning (bf16 weights)"),
        ("LoRA r=4", None, "LoRA r=4"),
        ("LoRA r=8", None, "LoRA r=8"),
        ("LoRA r=16", None, "LoRA r=16"),
        ("LoRA r=8", "fp32 weights", "LoRA r=8 (fp32 weights)"),
    ]
    rows = []
    for label, sub, run in runs:
        r = _l54_row(m, run)
        peak = float(r["peak_mib"])
        static = float(r["predicted_static_mib"])
        rows.append({
            "label": label,
            "sub": sub,
            "peakMiB": peak,
            "staticMiB": static,
            "peakLabel": _l54_int(peak),
            "staticLabel": _l54_int(static),
            "stepMs": float(r["median_step_ms"]),
            "stepLabel": r["median_step_ms"],
            "isLora": label.startswith("LoRA"),
        })
    vram = int(next(r for r in read_csv_path(DATA_DIR / "lab-4-1-roofline" / "specs.csv")
                    if r["key"] == "vram_bytes")["value"])
    vis = int(round(vram / (1024 * 1024)))
    ref = _l54_row(m, "LoRA r=8")
    out = VOL5_DIAGRAMS / "ch-5-4-06.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": [
            "data/lab-5-4-finetune/finetune-measure.csv",
            "data/lab-4-1-roofline/specs.csv (vram_bytes, rounded to MiB)",
        ],
        "rows": rows,
        "visibleMiB": vis,
        "visibleLabel": f"{vis:,}",
        "batchSize": int(ref["batch_size"]),
        "epochs": int(ref["epochs"]),
        "model": "Qwen2.5-0.5B-Instruct",
    })
    return out


def build_ch_5_4_07() -> Path:
    """Overfitting: train and held-out loss per epoch for three settings (failure-overfit.csv)."""
    runs: dict[str, list[dict[str, str]]] = {}
    for r in read_csv_path(LAB54 / "failure-overfit.csv"):
        runs.setdefault(r["run"], []).append(r)
    heldout_n = len(read_csv_path(LAB54 / "triage-heldout.csv"))
    panels = []
    for name, rows in runs.items():
        rows.sort(key=lambda r: int(r["epoch"]))
        lo = min(float(r["heldout_loss"]) for r in rows)
        # the CSV rounds to 4 decimals; ties go to the latest epoch (the notebook's unrounded minimum
        # for r=64, lr=1e-4 is epoch 27, which ch-5-4.md quotes; epochs 23 and 27 both print 0.0023)
        best = [r for r in rows if float(r["heldout_loss"]) == lo][-1]
        last = rows[-1]
        rank = int(rows[0]["rank"])
        lr = float(rows[0]["lr"])
        panels.append({
            "run": name,
            "title": f"r = {rank}, lr = {lr:.0e}".replace("e-0", "e-"),
            "epochs": [int(r["epoch"]) for r in rows],
            "train": [float(r["train_loss"]) for r in rows],
            "heldout": [float(r["heldout_loss"]) for r in rows],
            "bestEpoch": int(best["epoch"]),
            "bestLabel": f"{best['heldout_loss']} at epoch {best['epoch']}",
            "bestValue": float(best["heldout_loss"]),
            "lastTrain": last["train_loss"],
            "lastHeldout": last["heldout_loss"],
            "exact": _L54_PRINTED["overfitExact"][name],
        })
    out = VOL5_DIAGRAMS / "ch-5-4-07.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["data/lab-5-4-finetune/failure-overfit.csv", "data/lab-5-4-finetune/triage-heldout.csv", _L54_PRINTED_SRC],
        "panels": panels,
        "heldoutN": heldout_n,
        "onePointPct": _l54_pct1(100 / heldout_n),
        "nTrain": 24,
    })
    return out


def build_lab_5_4_01() -> Path:
    """Lab 5.4 'what you will build': counts and before/after from the CSVs."""
    m = _l54_measure()
    lora8 = _l54_row(m, "LoRA r=8")
    untuned = _l54_row(m, "instruct (untuned)")
    base_rows = read_csv_path(LAB54 / "base-vs-instruct.csv")
    n_prompts = len({r["prompt"] for r in base_rows})
    tok = read_csv_path(LAB54 / "chat-template-tokens.csv")
    n_loss = sum(1 for r in tok if r["in_loss"] == "1")
    out = VOL5_DIAGRAMS / "lab-5-4-01.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": [
            "data/lab-5-4-finetune/finetune-measure.csv",
            "data/lab-5-4-finetune/base-vs-instruct.csv",
            "data/lab-5-4-finetune/chat-template-tokens.csv",
            "data/lab-5-4-finetune/triage-train.csv",
            "data/lab-5-4-finetune/triage-heldout.csv",
            _L54_PRINTED_SRC,
        ],
        "nPrompts": n_prompts,
        "templateTokens": _L54_PRINTED["templateTokens"],
        "maskLoss": n_loss,
        "maskTotal": len(tok),
        "rank": int(lora8["rank"]),
        "trainable": _l54_int(lora8["trainable_params"]),
        "nTrain": len(read_csv_path(LAB54 / "triage-train.csv")),
        "nHeldout": len(read_csv_path(LAB54 / "triage-heldout.csv")),
        "trainSeconds": float(lora8["train_s"]),
        "exactBefore": _l54_pct1(float(untuned["exact"]) * 100),
        "exactAfter": _l54_pct1(float(lora8["exact"]) * 100),
    })
    return out



VOL7_DIAGRAMS = BOOK_DIR / "vol-7/diagrams"


LAB73 = DATA_DIR / "lab-7-3-evals"


L73_PRINTED = {
    # lab-7-3.md Checkpoint: "indexed 20,000 training stories in 9 s: ..."
    "indexedStories": 20000,
    "distinct5": 2720647,
    "distinct8": 3205886,
    "distinct13": 3214546,
    # notebook constants (data/README.md): bootstrap resamples; tokens per request in the Lab 6.2 load test (256 + 256)
    "resamples": 10000,
    "tokensPerRequest": 512,
}


L73_POLICY = {"ttftSloMs": 1000, "idleMultiple": 5, "cacheAlertPct": 90}


def l73_src(*names: str) -> list[str]:
    return [f"data/lab-7-3-evals/{n}" for n in names]


def l73(path: str) -> list[dict[str, str]]:
    return read_csv_path(LAB73 / path)


def l73_mc(model: str, block: str, fmt: str = "plain", norm: str = "byte") -> dict:
    r = next(x for x in l73("mc-accuracy.csv") if x["model"] == model and x["format"] == fmt and x["block"] == block and x["normalisation"] == norm)
    return {"items": int(r["items"]), "correct": int(r["correct"]), "accuracy": float(r["accuracy"]), "lo": float(r["ci_lo"]), "hi": float(r["ci_hi"])}


def l73_compare() -> tuple[dict, dict]:
    rows = l73("compare-fp16-nf4.csv")
    acc = next(r for r in rows if r["metric"].startswith("multiple-choice"))
    bpb = next(r for r in rows if r["metric"].startswith("bits per byte"))
    return acc, bpb


def l73_pairs(acc: dict) -> tuple[int, int]:
    n = int(acc["both_right"]) + int(acc["both_wrong"]) + int(acc["only_baseline_right"]) + int(acc["only_candidate_right"])
    return n, int(acc["only_baseline_right"]) + int(acc["only_candidate_right"])


def l73_item(item_id: str) -> dict:
    r = next(x for x in l73("items.csv") if x["id"] == item_id)
    return {"context": r["context"], "options": [r[f"option_{i}"] for i in range(4)], "answer": int(r["answer"])}


def l73_serving() -> list[dict]:
    return [
        {
            "users": int(r["users"]), "requests": int(r["requests"]), "p50": float(r["ttft_p50_ms"]), "p95": float(r["ttft_p95_ms"]),
            "shareOver1s": float(r["share_ttft_over_1s"]), "tpot95": float(r["tpot_p95_ms"]), "kvUsed": float(r["kv_used_at_most"]),
            "firesSlo": r["fires_slo_1s"] == "True", "fires5x": r["fires_5x_idle"] == "True",
        }
        for r in l73("serving-alerts.csv")
    ]


def l73_kv() -> dict:
    rows = read_csv("lab-6-2-batching/server-startup.csv")
    tokens = int(next(r for r in rows if r["key"] == "kv_cache_tokens")["value"].replace(",", ""))
    line = next(r for r in rows if r["key"] == "max_concurrency_line")["value"]
    ratio = float(line.rsplit(":", 1)[1].strip().rstrip("x"))
    ctx = int(line.split("for ")[1].split(" tokens")[0].replace(",", ""))
    return {"tokens": tokens, "ratio": ratio, "ctx": ctx}


def build_ch_7_3_01() -> Path:
    acc, bpb = l73_compare()
    srv = {r["users"]: r for r in l73_serving()}
    n, differ = l73_pairs(acc)
    out = VOL7_DIAGRAMS / "ch-7-3-01.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": l73_src("compare-fp16-nf4.csv", "serving-alerts.csv"),
        "bpbDelta": float(bpb["delta"]), "bpbLo": float(bpb["delta_ci_lo"]), "bpbHi": float(bpb["delta_ci_hi"]),
        "bothRight": int(acc["both_right"]), "items": n, "differ": differ,
        "users64": 64, "ttft64": srv[64]["p95"], "kv64": srv[64]["kvUsed"], "users32": 32, "ttft32": srv[32]["p95"],
    })
    return out


def build_ch_7_3_02() -> Path:
    ppl = next(r for r in l73("perplexity.csv") if r["model"].startswith("Vol 3 GPT") and r["text"] == "held-out stories")
    out = VOL7_DIAGRAMS / "ch-7-3-02.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": l73_src("perplexity.csv"),
        "stories": int(ppl["stories"]), "bytes": int(ppl["bytes"]), "resamples": L73_PRINTED["resamples"],
    })
    return out


def build_ch_7_3_03() -> Path:
    it = l73_item("F19")
    g = "Qwen2.5-1.5B-Instruct fp16"
    rules = {n: l73_mc(g, "all", norm=n) for n in ("sum", "token", "byte")}
    out = VOL7_DIAGRAMS / "ch-7-3-03.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": l73_src("items.csv", "mc-accuracy.csv"),
        "itemId": "F19", "question": it["context"], "options": it["options"], "answer": it["answer"],
        "rules": rules, "items": rules["sum"]["items"],
    })
    return out


def build_ch_7_3_04() -> Path:
    import random
    rows = [r for r in l73("mc-per-item.csv") if r["model"] == "Qwen2.5-1.5B-Instruct fp16" and r["format"] == "plain"]
    right = [r["pick_byte"] == r["answer"] for r in rows]
    m = l73_mc("Qwen2.5-1.5B-Instruct fp16", "all")
    assert sum(right) == m["correct"] and len(right) == m["items"]
    rng = random.Random(0)  # three illustrative resamples (not the lab's 10,000)
    resamples = [[right[rng.randrange(len(right))] for _ in right] for _ in range(3)]
    p, n = m["accuracy"], m["items"]
    out = VOL7_DIAGRAMS / "ch-7-3-04.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": l73_src("mc-per-item.csv", "mc-accuracy.csv"),
        "right": right, "resamples": resamples, "items": n, "correct": m["correct"], "accuracy": p, "lo": m["lo"], "hi": m["hi"],
        "formulaHalf": 1.96 * math.sqrt(p * (1 - p) / n), "draws": L73_PRINTED["resamples"],
    })
    return out


def build_ch_7_3_05() -> Path:
    specs = [
        ("gpt", "Vol 3 GPT", "S", "Vol 3 GPT", "30 story questions"),
        ("q05", "Qwen2.5-0.5B-Instruct fp16", "all", "Qwen2.5-0.5B-Instruct", "16-bit"),
        ("q15", "Qwen2.5-1.5B-Instruct fp16", "all", "Qwen2.5-1.5B-Instruct", "16-bit"),
        ("q15n", "Qwen2.5-1.5B-Instruct NF4", "all", "Qwen2.5-1.5B-Instruct", "4-bit NF4"),
    ]
    rows = [dict(id=i, name=a, variant=b, **l73_mc(model, blk)) for i, model, blk, a, b in specs]
    out = VOL7_DIAGRAMS / "ch-7-3-05.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": l73_src("mc-accuracy.csv"),
        "rows": rows, "chance": 1 / 4, "draws": L73_PRINTED["resamples"],
    })
    return out


def build_ch_7_3_06() -> Path:
    acc, bpb = l73_compare()
    n, differ = l73_pairs(acc)
    assert int(acc["only_baseline_right"]) == 0
    upper = 1 - 0.025 ** (1 / n)  # exact 95 % upper bound on the share of items lost when 0 of n are lost
    perp = next(r for r in l73("perplexity.csv") if r["model"] == "Vol 3 GPT (3.3 M)" and r["text"] == "held-out stories")
    out = VOL7_DIAGRAMS / "ch-7-3-06.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": l73_src("compare-fp16-nf4.csv", "perplexity.csv"),
        "bpbDelta": float(bpb["delta"]), "bpbLo": float(bpb["delta_ci_lo"]), "bpbHi": float(bpb["delta_ci_hi"]), "bpbMargin": float(bpb["margin"]),
        "stories": int(perp["stories"]),
        "items": n, "differ": differ, "accLo": float(acc["delta_ci_lo"]), "accHi": float(acc["delta_ci_hi"]),
        "accMargin": float(acc["margin"]), "upperLost": upper,
    })
    return out


def build_ch_7_3_07() -> Path:
    it = l73_item("S01")
    _pn = json.loads((LAB73 / "reruns" / "printed_numbers.json").read_text())   # CPU rerun of the index sizes (Lab 7.3 prints them, never saved them)
    groups = [
        {"label": r["group"], "items": int(r["items"]), "flagged": [int(r["flagged_5gram"]), int(r["flagged_8gram"]), int(r["flagged_13gram"])]}
        for r in l73("contamination.csv")
    ]
    out = VOL7_DIAGRAMS / "ch-7-3-07.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": l73_src("items.csv", "contamination.csv", "reruns/printed_numbers.json"),
        "text": it["context"] + " " + it["options"][it["answer"]],
        "groups": groups,
        "stories": _pn["indexed_stories"], "distinct": [_pn["distinct_5grams"], _pn["distinct_8grams"], _pn["distinct_13grams"]],
        "ns": [5, 8, 13],
    })
    return out


def build_ch_7_3_08() -> Path:
    srv = l73_serving()
    kv = l73_kv()
    idle = srv[0]["p95"]
    tpr = L73_PRINTED["tokensPerRequest"]
    out = VOL7_DIAGRAMS / "ch-7-3-08.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": l73_src("serving-alerts.csv") + ["data/lab-6-2-batching/server-startup.csv"],
        "rows": srv,
        "sloMs": L73_POLICY["ttftSloMs"], "idleMs": idle, "idleMultiple": L73_POLICY["idleMultiple"], "idleLimitMs": round(idle * L73_POLICY["idleMultiple"], 1),
        "cacheAlertPct": L73_POLICY["cacheAlertPct"],
        "kvTokens": kv["tokens"], "cacheContext": kv["ctx"], "cacheHolds": kv["ratio"], "tokensPerRequest": tpr,
        "tokensAtMax": srv[-1]["users"] * tpr,
    })
    return out


def build_lab_7_3_01() -> Path:
    perp = next(r for r in l73("perplexity.csv") if r["model"] == "Vol 3 GPT (3.3 M)" and r["text"] == "held-out stories")
    out = VOL7_DIAGRAMS / "lab-7-3-01.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": l73_src("perplexity.csv", "items.csv"),
        "stories": int(perp["stories"]), "questions": len(l73("items.csv")),
    })
    return out


# ---------------------------------------------------------------------------------------------------------------
# Vol 7, Ch 7.2 and Lab 7.2: capacity, cost per token, power (data/lab-7-2-cost/*.csv and data/lab-7-1-serve/sweep-main.csv).
# Everything a diagram prints that is measured, fitted or derived from those files is computed here; the diagrams hold
# only layout and the words of the labels.
# ---------------------------------------------------------------------------------------------------------------
L72 = DATA_DIR / "lab-7-2-cost"
_L72_SRC = "data/lab-7-2-cost/"


def _l72(name: str) -> list[dict[str, str]]:
    return read_csv_path(L72 / name)


def _l72_assumptions() -> dict[str, dict[str, str]]:
    return {r["name"]: r for r in _l72("assumptions-and-prices.csv")}


def _l72_coeff(kind: str = "gpu time") -> dict[str, float]:
    row = next(r for r in _l72("token-cost-coefficients.csv") if r["fit"] == kind)
    return {"a": float(row["a_input_token"]), "b": float(row["b_output_token"]), "d": float(row["d_per_thousand_cached_tokens_read"])}


def _l72_gpu_ms(c: dict[str, float], n_in: int, n_out: int) -> dict:
    """The fit of Ch 7.2 part 5, per request: a * n_in, b * n_out and the cache read d * n_out * (n_in + n_out / 2) / 1000."""
    prompt = c["a"] * n_in
    out = c["b"] * n_out
    cache = c["d"] * n_out * (n_in + n_out / 2) / 1000
    total = prompt + out + cache
    return {"prompt": prompt, "output": out, "cache": cache, "total": total, "promptShare": prompt / total}


def _l72_ceiling() -> dict:
    top = max(_l71_sweep(), key=lambda r: r["offered"])
    return {"reqPerS": top["throughput_req_per_s"], "tokPerS": top["throughput_tokens_per_s"]}


def _l72_capacity() -> list[dict]:
    sweep = _l71_sweep()
    rows = []
    for r in _l72("capacity.csv"):
        nxt = float(r["next_rate_measured_req_per_s"])
        rows.append({
            "targetMs": int(float(r["p95_ttft_target_ms"])),
            "capacity": float(r["capacity_req_per_s"]),
            "p95There": float(r["p95_ttft_ms_there"]),
            "tokPerSThere": float(r["tokens_per_s_there"]),
            "users": float(r["users_at_think_s"]),
            "thinkS": float(r["think_s_assumed"]),
            "shareOfCeiling": float(r["share_of_ceiling"]),
            "nextRate": nxt,
            "nextP95": _l71_at(sweep, nxt)["ttft_ms_p95"],
        })
    return rows


def _l72_ratio_range() -> dict:
    """Output token cost over input token cost on a busy server, at the two contexts of the chapter (128 / 128 and 1,024 / 128)."""
    c = _l72_coeff()
    ctx = [128 + 128 // 2, 1024 + 128 // 2]
    ms = [c["b"] + c["d"] * k / 1000 for k in ctx]
    return {"contexts": ctx, "outputMs": ms, "ratios": [m / c["a"] for m in ms]}


def _l72_day() -> dict:
    day = _l72("day-summary.csv")[0]
    ceil = _l72_ceiling()
    return {
        "meanTokPerS": float(day["mean_output_tokens_per_s"]),
        "utilisation": float(day["mean_output_tokens_per_s"]) / ceil["tokPerS"],
    }


def _l72_prefill() -> dict:
    rows = {r["quantity"]: r for r in _l72("prefill-ignored.csv")}
    rps = rows["requests per second at saturation"]
    ms = rows["GPU milliseconds per request, from the fit of section 5"]
    share = rows["share of that time spent on the prompt (fit)"]
    return {
        "plannedRps": float(rps["plan_from_128_128"]),
        "measuredRps": float(rps["measured_1024_128"]),
        "plannedMs": float(ms["plan_from_128_128"]),
        "measuredMs": float(ms["measured_1024_128"]),
        "plannedShare": float(share["plan_from_128_128"]),
        "measuredShare": float(share["measured_1024_128"]),
    }


def build_ch_7_2_01() -> Path:
    """Ch 7.2 at a glance: the numbers on the tags (idle power, the output/input range, the three failures, the price ratio)."""
    ass = _l72_assumptions()
    idle = {r["phase"]: float(r["power_w_mean"]) for r in _l72("idle-power.csv")}
    pre = _l72_prefill()
    day = _l72_day()
    ratios = _l72_ratio_range()["ratios"]
    outs = [float(ass[f"Claude {m} output"]["value"]) for m in ("Opus 5.5", "Sonnet 5.5")]
    ins = [float(ass[f"Claude {m} input"]["value"]) for m in ("Opus 5.5", "Sonnet 5.5")]
    out = VOL7_DIAGRAMS / "ch-7-2-01.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": [_L71_SRC + "sweep-main.csv", _L72_SRC + "assumptions-and-prices.csv", _L72_SRC + "idle-power.csv",
                     _L72_SRC + "prefill-ignored.csv", _L72_SRC + "day-summary.csv", _L72_SRC + "token-cost-coefficients.csv"],
        "thinkS": float(ass["THINK_S"]["value"]),
        "ratioLow": round(ratios[0], 1),
        "ratioHigh": round(ratios[1], 1),
        "priceRatio": outs[0] / ins[0] if outs[0] / ins[0] == outs[1] / ins[1] else None,
        "dayUtilPct": round(day["utilisation"] * 100, 1),
        "prefillTimes": round(pre["plannedRps"] / pre["measuredRps"], 2),
        "idleW": idle["gpu idle, no server process"],
        "quotedDate": ass["Claude Opus 5.5 input"]["date"],
    })
    return out


def build_ch_7_2_02() -> Path:
    """Latency against offered rate with a target line: the Lab 7.1 sweep, the Lab 7.2 repeat and the capacity at each target."""
    main = _l71_sweep()
    rep = [r for r in _l72("power-sweep.csv") if float(r["load"]) >= 2.0]
    cap = _l72_capacity()
    out = VOL7_DIAGRAMS / "ch-7-2-02.props.json"
    last_pass = _l71_at(main, 20.0)
    first_fail = _l71_at(main, 22.0)
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": [_L71_SRC + "sweep-main.csv", _L72_SRC + "power-sweep.csv", _L72_SRC + "capacity.csv"],
        "sweep": [{"rate": r["offered"], "p95": r["ttft_ms_p95"]} for r in main],
        "repeat": [{"rate": float(r["load"]), "p95": float(r["ttft_ms_p95"])} for r in rep],
        "targets": [{"targetMs": c["targetMs"], "capacity": c["capacity"], "p95There": c["p95There"]} for c in cap],
        "gap": {"from": last_pass["offered"], "to": first_fail["offered"], "p95From": last_pass["ttft_ms_p95"], "p95To": first_fail["ttft_ms_p95"]},
        "run": {"nIn": int(main[0]["n_in"]), "nOut": int(main[0]["n_out"])},
    })
    return out


def build_ch_7_2_03() -> Path:
    """Capacity bars with users at the assumed think time, the ceiling, and the same capacity at other think times."""
    cap = _l72_capacity()
    ass = _l72_assumptions()
    base = next(c for c in cap if c["targetMs"] == 200)
    other = [10.0, 600.0]
    think = float(ass["THINK_S"]["value"])
    strip = sorted([{"thinkS": t, "users": base["capacity"] * t} for t in other + [think]], key=lambda x: x["thinkS"])
    out = VOL7_DIAGRAMS / "ch-7-2-03.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": [_L71_SRC + "sweep-main.csv", _L72_SRC + "capacity.csv", _L72_SRC + "assumptions-and-prices.csv"],
        "bars": cap,
        "ceiling": _l72_ceiling(),
        "thinkS": think,
        "strip": {"rate": base["capacity"], "rows": strip},
    })
    return out


def build_ch_7_2_04() -> Path:
    """The cost formula: the inputs of the worked example (assumed, measured, quoted) and the three results."""
    ass = _l72_assumptions()
    card = float(ass["CARD_USD"]["value"])
    years = float(ass["CARD_YEARS"]["value"])
    kwh = float(ass["KWH_USD"]["value"])
    full = next(r for r in _l72("cost-per-mtok.csv") if float(r["utilisation_of_capacity"]) == 1.0)
    cap200 = next(c for c in _l72_capacity() if c["targetMs"] == 200)
    watts = float(full["watts_interpolated"])
    secure = ass["Runpod RTX 3090 24 GB, Secure Cloud"]
    community = ass["Runpod RTX 3090 24 GB, Community Cloud"]
    card_h = card / (years * 8760)
    power_h = kwh * watts / 1000
    assert abs(card_h + power_h - float(full["owned_usd_per_hour"])) < 6e-5
    assert float(full["output_tokens_per_s"]) == cap200["tokPerSThere"]
    out = VOL7_DIAGRAMS / "ch-7-2-04.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": [_L72_SRC + "assumptions-and-prices.csv", _L72_SRC + "cost-per-mtok.csv", _L72_SRC + "capacity.csv"],
        "card": card, "years": years, "kwh": kwh,
        "watts": watts, "targetMs": cap200["targetMs"], "capacityTokPerS": cap200["tokPerSThere"],
        "cardPerHour": round(card_h, 4), "powerPerHour": round(power_h, 4), "ownedPerHour": float(full["owned_usd_per_hour"]),
        "ownedPerMillion": float(full["owned_usd_per_million"]),
        "secure": {"perHour": float(secure["value"]), "perMillion": float(full["cloud_secure_usd_per_million"])},
        "community": {"perHour": float(community["value"]), "perMillion": float(full["cloud_community_usd_per_million"])},
        "url": secure["source"], "quotedDate": secure["date"],
    })
    return out


def build_ch_7_2_05() -> Path:
    """Energy per output token against output tokens per second, closed loop and open loop, with the board power."""
    conc = _l72("concurrency-power.csv")
    sweep = _l72("power-sweep.csv")
    idle = {r["phase"]: float(r["power_w_mean"]) for r in _l72("idle-power.csv")}
    c1, c256 = conc[0], conc[-1]
    r4 = next(r for r in sweep if float(r["load"]) == 4.0)
    r18 = next(r for r in sweep if float(r["load"]) == 18.0)

    def pts(rows: list[dict[str, str]], key) -> list[dict]:
        return [{"label": key(r), "tok": float(r["output_tokens_per_s"]), "j": float(r["j_per_output_token"]), "w": float(r["power_w_mean"])} for r in rows]

    f = lambda r: f"{float(r['load']):g}"
    t1, t256 = float(c1["output_tokens_per_s"]), float(c256["output_tokens_per_s"])
    w1, w256 = float(c1["power_w_mean"]), float(c256["power_w_mean"])
    out = VOL7_DIAGRAMS / "ch-7-2-05.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": [_L72_SRC + "concurrency-power.csv", _L72_SRC + "power-sweep.csv", _L72_SRC + "idle-power.csv"],
        "closed": pts(conc, f),
        "open": pts(sweep, f),
        "idleW": idle["server up, no request, 30 to 60 s after the last one"],
        "limitW": 170.0,
        "closedRatio": {
            "tokens": round(t256 / t1, 0), "tokFrom": t1, "tokTo": t256, "power": round(w256 / w1, 2),
            "wFrom": w1, "wTo": w256, "energy": round(float(c1["j_per_output_token"]) / float(c256["j_per_output_token"]), 0),
        },
        "openSpan": {
            "from": float(r4["load"]), "to": float(r18["load"]),
            "tokFrom": float(r4["output_tokens_per_s"]), "tokTo": float(r18["output_tokens_per_s"]),
            "wFrom": float(r4["power_w_mean"]), "wTo": float(r18["power_w_mean"]),
            "tokens": round(float(r18["output_tokens_per_s"]) / float(r4["output_tokens_per_s"]), 1),
            "power": round(float(r18["power_w_mean"]) / float(r4["power_w_mean"]), 2),
        },
    })
    return out


def build_ch_7_2_06() -> Path:
    """GPU milliseconds per request for five shapes (the fit of part 5), the token costs and the one-user cost."""
    c = _l72_coeff()
    energy = _l72_coeff("energy")
    pre = _l72_prefill()
    conc = _l72("concurrency-power.csv")
    shapes = [(128, 128), (1024, 128), (16, 512), (512, 256), (1024, 1)]
    names = {(r["n_in"], r["n_out"]) for r in _l72("token-cost-fit.csv")}
    rows = []
    for n_in, n_out in shapes:
        assert (str(n_in), str(n_out)) in names, (n_in, n_out)
        g = _l72_gpu_ms(c, n_in, n_out)
        rows.append({"nIn": n_in, "nOut": n_out, **{k: round(v, 4) for k, v in g.items()}})
    # the two shapes that prefill-ignored.csv states must agree with the fit
    assert abs(rows[0]["total"] - pre["plannedMs"]) < 0.05 and abs(rows[1]["total"] - pre["measuredMs"]) < 0.05
    assert abs(rows[0]["promptShare"] - pre["plannedShare"]) < 0.0006 and abs(rows[1]["promptShare"] - pre["measuredShare"]) < 0.0006
    ratios = _l72_ratio_range()
    one = conc[0]
    alone_ms = 1000.0 / float(one["output_tokens_per_s"])
    ass = _l72_assumptions()
    price = {}
    for m in ("Opus 5.5", "Sonnet 5.5", "Haiku 5.5 (prompts up to 100,000 tokens)"):
        price[m] = {"in": float(ass[f"Claude {m} input"]["value"]), "out": float(ass[f"Claude {m} output"]["value"])}
    out = VOL7_DIAGRAMS / "ch-7-2-06.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": [_L72_SRC + "token-cost-coefficients.csv", _L72_SRC + "token-cost-fit.csv", _L72_SRC + "prefill-ignored.csv",
                     _L72_SRC + "concurrency-power.csv", _L72_SRC + "assumptions-and-prices.csv"],
        "coef": {"a": c["a"], "b": c["b"], "d": c["d"], "aMj": energy["a"]},
        "shapes": rows,
        "times": round(pre["measuredMs"] / pre["plannedMs"], 2),
        "measuredRps": [pre["plannedRps"], pre["measuredRps"]],
        "measuredTimes": round(pre["plannedRps"] / pre["measuredRps"], 2),
        "outputTokens": [{"context": k, "ms": round(m, 3), "times": round(r, 1)} for k, m, r in zip(ratios["contexts"], ratios["outputMs"], ratios["ratios"])],
        "alone": {"ms": round(alone_ms, 2), "tokPerS": float(one["output_tokens_per_s"]), "times": round(alone_ms / c["a"], 0)},
        "prices": price,
        "priceRatio": next(iter({round(p["out"] / p["in"], 6) for p in price.values()})) if len({round(p["out"] / p["in"], 6) for p in price.values()}) == 1 else None,
        "priceUrl": ass["Claude Opus 5.5 input"]["source"], "priceDate": ass["Claude Opus 5.5 input"]["date"],
    })
    return out


def build_lab_7_2_01() -> Path:
    """Lab 7.2 'what you will build': checks that every CSV the diagram names exists in data/lab-7-2-cost/ and the Lab 7.1 sweep."""
    names = [
        "capacity.csv", "idle-power.csv", "power-trace.csv", "power-sweep.csv", "concurrency-power.csv", "shapes.csv",
        "token-cost-fit.csv", "token-cost-coefficients.csv", "cost-per-mtok.csv", "assumptions-and-prices.csv",
        "day-profile.csv", "day-summary.csv", "prefill-ignored.csv", "per-request-vs-per-token.csv",
    ]
    for n in names:
        assert (L72 / n).is_file(), n
    assert (LAB71 / "sweep-main.csv").is_file()
    ass = _l72_assumptions()
    out = VOL7_DIAGRAMS / "lab-7-2-01.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": [_L71_SRC + "sweep-main.csv"] + [_L72_SRC + n for n in names],
        "files": names,
        "hourlyPrices": sorted(float(r["value"]) for r in ass.values() if r["kind"] == "quoted price" and r["unit"] == "USD/hour"),
    })
    return out


def main() -> None:
    written = [
        build_ch_0_1_05(),
        build_ch_1_1_04(),
        build_ch_1_1_06(),
        build_ch_1_2_06(),
        build_ch_1_3_07(),
        build_lab_1_3_01(),
        build_ch_2_1_04(),
        build_ch_2_1_05(),
        build_ch_2_1_06(),
        build_tokenizer_explorer(),
        build_ch_2_2_06(),
        build_ch_2_2_07(),
        build_ch_2_2_08(),
        build_lab_2_2_01(),
    ] + build_vol4_facts_diagrams() + [
        build_lab_4_1_01_extra(),
        build_ch_4_1_05(),
        build_ch_4_1_06(),
        build_ch_4_1_07(),
        build_ch_4_1_08(),
        build_ch_4_1_09(),
        build_roofline_explorer(),
        build_lab_2_3_01(),
        build_lab_2_3_02(),
        build_ch_3_1_07(),
        build_lab_3_1_01(),
        build_attention_explorer(),
        build_ch_3_2_03(),
        build_ch_3_2_04(),
        build_ch_3_2_07(),
        build_lab_3_2_01(),
        build_ch_3_3_01(),
        build_ch_3_3_02(),
        build_ch_3_3_03(),
        build_ch_3_3_04(),
        build_ch_3_3_05(),
        build_ch_3_3_06(),
        build_lab_3_3_01(),
        build_ch_4_2_06(),
        build_lab_4_2_01(),
        build_ch_6_1_01(),
        build_ch_6_1_02(),
        build_ch_6_1_03(),
        build_ch_6_1_04(),
        build_ch_6_1_05(),
        build_ch_6_1_06(),
        build_ch_6_1_07(),
        build_ch_6_1_08(),
        build_lab_6_1_01(),
        build_kv_cache_explorer(),
        build_ch_6_2_01(),
        build_ch_6_2_02(),
        build_ch_6_2_03(),
        build_ch_6_2_04(),
        build_ch_6_2_05(),
        build_ch_6_2_06(),
        build_lab_6_2_01(),
        build_prefill_decode_explorer(),
        build_ch_7_1_01(),
        build_ch_7_1_02(),
        build_ch_7_1_03(),
        build_ch_7_1_04(),
        build_ch_7_1_05(),
        build_ch_7_1_06(),
        build_lab_7_1_01(),
        build_ch_3_4_01(),
        build_ch_3_4_02(),
        build_ch_3_4_04(),
        build_ch_3_4_05(),
        build_ch_3_4_06(),
        build_ch_3_4_07(),
        build_lab_3_4_01(),
        build_ch_6_3_01(),
        build_ch_6_3_04(),
        build_ch_6_3_05(),
        build_ch_6_3_06(),
        build_ch_6_3_07(),
        build_ch_6_3_08(),
        build_ch_6_3_10(),
        build_ch_6_3_11(),
        build_lab_6_3_01(),
        build_ch_4_3_01(),
        build_ch_4_3_02(),
        build_ch_4_3_04(),
        build_ch_4_3_05(),
        build_ch_4_3_06(),
        build_lab_4_3_01(),
        build_ch_5_3_02(),
        build_ch_5_3_03(),
        build_ch_5_3_04(),
        build_ch_5_3_05(),
        build_ch_5_3_06(),
        build_ch_5_3_07(),
        build_lab_5_3_01(),
        build_ch_5_1_01(),
        build_ch_5_1_02(),
        build_ch_5_1_03(),
        build_ch_5_1_05(),
        build_ch_5_1_06(),
        build_ch_5_1_07(),
        build_lab_5_1_01(),
        build_train_memory_explorer(),
        build_ch_5_2_01(),
        build_ch_5_2_02(),
        build_ch_5_2_04(),
        build_ch_5_2_06(),
        build_lab_5_2_01(),
        build_ch_5_4_01(),
        build_ch_5_4_02(),
        build_ch_5_4_03(),
        build_ch_5_4_04(),
        build_ch_5_4_05(),
        build_ch_5_4_06(),
        build_ch_5_4_07(),
        build_lab_5_4_01(),
        build_ch_7_3_01(),
        build_ch_7_3_02(),
        build_ch_7_3_03(),
        build_ch_7_3_04(),
        build_ch_7_3_05(),
        build_ch_7_3_06(),
        build_ch_7_3_07(),
        build_ch_7_3_08(),
        build_lab_7_3_01(),
        build_ch_7_2_01(),
        build_ch_7_2_02(),
        build_ch_7_2_03(),
        build_ch_7_2_04(),
        build_ch_7_2_05(),
        build_ch_7_2_06(),
        build_lab_7_2_01(),
    ]
    for path in written:
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
