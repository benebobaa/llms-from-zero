#!/usr/bin/env python3
"""Convert notebook sources (notebooks/src/*.py, "percent" format) into Jupyter notebooks.

    python3 build/nb.py                 # every source → notebooks/<name>.ipynb
    python3 build/nb.py lab-1-1-neuron  # one

Source format (the same one Jupytext and VS Code understand):
    # %% [markdown]
    # # A heading
    # Text, every line starting with "# ".
    # %%
    print("a code cell")

Why sources: a .py diff is reviewable, an .ipynb diff is not. The .ipynb files are generated and
committed so Colab, Kaggle and GitHub can open them directly. No third-party packages needed.
"""
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "notebooks" / "src"
OUT = ROOT / "notebooks"


def cells_of(text):
    cells, kind, buf = [], None, []

    def flush():
        if kind is None:
            return
        lines = buf[:]
        while lines and not lines[-1].strip():
            lines.pop()
        while lines and not lines[0].strip():
            lines.pop(0)
        if kind == "markdown":
            lines = [re.sub(r"^# ?", "", l) for l in lines]
        if not lines:
            return
        src = [l + "\n" for l in lines[:-1]] + [lines[-1]]
        cell = {"cell_type": kind, "metadata": {}, "source": src}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    for line in text.splitlines():
        m = re.match(r"^# %%(.*)$", line)
        if m:
            flush()
            kind, buf = ("markdown" if "[markdown]" in m.group(1) else "code"), []
        elif kind is not None:
            buf.append(line)
    flush()
    return cells


def convert(src):
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {"name": "python"},
        },
        "cells": cells_of(src.read_text()),
    }
    for i, c in enumerate(nb["cells"]):
        c["id"] = f"{src.stem[:40]}-{i:02d}"
    out = OUT / f"{src.stem}.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    return out


if __name__ == "__main__":
    names = sys.argv[1:]
    srcs = [SRC / f"{n}.py" for n in names] if names else sorted(SRC.glob("*.py"))
    for s in srcs:
        print(convert(s).relative_to(ROOT))
