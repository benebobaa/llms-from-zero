#!/usr/bin/env python3
"""Check a chapter after the beginner pass (authoring/beginner-pass.md).

    python3 build/check_beginner.py book/vol-N/ch-N-M.md [--base main]

Compares the chapter with the same file on the base ref (default: main) and fails if
  - a number of the old chapter appears in neither the new chapter nor its lab page,
  - a {{diagram|explorer|notebook}} directive or a "## " heading disappeared,
  - the "Before you start" or "In one minute" box is missing.
It reports (without failing) new numbers that are in no chapter, lab page or data CSV of the book,
and the readability figures: words, average sentence length, sentences over 30 words, numbers per
100 words of prose.
"""
import glob
import os
import re
import subprocess
import sys

NUM = re.compile(r"(?<![\w.])\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])\d+\.\d+|(?<![\w.,])\d{2,}(?![\w])")


def nums(text):
    return {m.group(0).replace(",", "") for m in NUM.finditer(text) if not re.fullmatch(r"(19|20)\d\d", m.group(0))}


def prose(text):
    t = re.sub(r"```.*?```", " ", text, flags=re.S)
    t = re.sub(r"^\|.*$", " ", t, flags=re.M)
    t = re.sub(r"^\{\{.*\}\}$", " ", t, flags=re.M)
    t = re.sub(r"^#.*$", " ", t, flags=re.M)
    t = re.sub(r"`[^`]*`", "x", t)
    return t


def stats(text):
    p = prose(text)
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", p)
    sents = [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z*(>\[])", re.sub(r"\s+", " ", p)) if len(s.split()) > 3]
    lens = [len(s.split()) for s in sents]
    n_num = len(NUM.findall(re.sub(r"```.*?```", " ", text, flags=re.S)))
    return {
        "words": len(words),
        "avg_sentence": round(sum(lens) / max(1, len(lens)), 1),
        "sentences_over_30": sum(1 for x in lens if x > 30),
        "numbers_per_100w": round(100 * n_num / max(1, len(words)), 1),
    }


def main():
    path = sys.argv[1]
    base = sys.argv[sys.argv.index("--base") + 1] if "--base" in sys.argv else "main"
    new = open(path).read()
    old = subprocess.run(["git", "show", f"{base}:{path}"], capture_output=True, text=True).stdout
    lab_path = path.replace("/ch-", "/lab-")
    lab = open(lab_path).read() if os.path.exists(lab_path) else ""
    fails = []

    lost = sorted(nums(old) - nums(new) - nums(lab))
    if lost:
        fails.append(f"numbers lost (in neither the chapter nor its lab page): {lost}")
    d_old = set(re.findall(r"^\{\{.*\}\}$", old, flags=re.M))
    d_new = set(re.findall(r"^\{\{.*\}\}$", new, flags=re.M))
    if d_old - d_new:
        fails.append(f"directives removed: {sorted(d_old - d_new)}")
    h_old = set(re.findall(r"^## .*$", old, flags=re.M))
    h_new = set(re.findall(r"^## .*$", new, flags=re.M))
    if h_old - h_new:
        fails.append(f"headings removed or renamed: {sorted(h_old - h_new)}")
    for box in ("**Before you start.**", "**In one minute.**"):
        if box not in new:
            fails.append(f"missing box {box}")

    corpus = set()
    for f in glob.glob("book/vol-*/*.md") + glob.glob("data/**/*.csv", recursive=True):
        if f != path and os.path.getsize(f) < 400_000:
            corpus |= nums(open(f, errors="ignore").read())
    new_nums = sorted(nums(new) - nums(old) - corpus)

    s_old, s_new = stats(old), stats(new)
    print(f"{path} (base {base})")
    for k in s_new:
        print(f"  {k:20} {s_old[k]:>8} -> {s_new[k]}")
    if new_nums:
        print(f"  NOTE new numbers found nowhere else in the book (must be labelled worked examples): {new_nums}")
    if fails:
        for f in fails:
            print("  FAIL", f)
        sys.exit(1)
    print("  OK")


if __name__ == "__main__":
    main()
