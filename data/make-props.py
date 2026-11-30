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
        build_ch_4_2_06(),
        build_lab_4_2_01(),
    ]
    for path in written:
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
