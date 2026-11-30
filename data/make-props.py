#!/usr/bin/env python3
"""Regenerate sibling .props.json files for all data-driven book diagrams.

Pure Python (stdlib only). Run from the repository root:
    python3 data/make-props.py
"""
from __future__ import annotations

import csv
import json
import math
from decimal import Decimal, ROUND_HALF_EVEN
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

    # Learned weights after 3000 steps in Lab 1.1 (lr=0.1, start (0, 0, 0)):
    # verified in notebooks/src/lab-1-1-neuron.py checkpoint.
    weights = {"w1": 1.116, "w2": 0.826, "b": -10.459}

    out = BOOK_DIR / "vol-1/diagrams/ch-1-1-04.props.json"
    write_json(out, {
        "_generated_by": "data/make-props.py",
        "_sources": ["book/vol-1/explorers/neuron.props.json", "notebooks/src/lab-1-1-neuron.py"],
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
        "_sources": ["data/lab-1-1/loss-curves.csv"],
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
        "_sources": ["data/lab-2-2-embeddings/pca-learned.csv"],
        # axis ranges: data range plus 0.05, rounded outwards to 0.1
        "xRange": [math.floor((min(xs) - 0.05) * 10) / 10, math.ceil((max(xs) + 0.05) * 10) / 10],
        "yRange": [math.floor((min(ys) - 0.05) * 10) / 10, math.ceil((max(ys) + 0.05) * 10) / 10],
        # variance shares printed by the notebook and quoted in book/vol-2/ch-2-2.md (not in the CSV)
        "pc1Share": "9.0 %",
        "pc2Share": "7.8 %",
        "learnedShare": "16.8 %",
        "randomShare": "11.1 %",
        "points": points,
    })
    return out


def build_ch_2_2_07() -> Path:
    """Loss while the tiny model learns: learned d=32, frozen random table, d=1 (Lab 2.2)."""
    rows = read_csv_path(LAB22 / "loss-curves.csv")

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
        "_sources": ["data/lab-2-2-embeddings/loss-curves.csv"],
        # reference lines printed by the notebook (V = 8,343; unigram on the validation split)
        "logV": round(math.log(8343), 4),
        "unigram": 5.9310,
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
        build_ch_3_1_07(),
        build_lab_3_1_01(),
        build_attention_explorer(),
    ]
    for path in written:
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
