"""CPU rerun of the Lab 7.3 numbers the notebook printed but never saved (2026-12-02 technical review, finding 8).

Runs the notebook's own code (slices of notebooks/src/lab-7-3-evals.py, so nothing is retyped) on the CPU in float32:
  1. section 2: the 98 % / 2 % split of the first 120 MB of TinyStories, the Vol 3 GPT's validation loss over all 2,240
     windows and its perplexity (the notebook printed 2.0649 nats, perplexity 7.88);
  2. section 6: the index of 20,000 training stories, the number of distinct 5-, 8- and 13-grams (the notebook printed
     2,720,647 / 3,205,886 / 3,214,546);
  3. playground 10a: the number of passes over the 2,000 training stories that 1,500 steps of 16 windows make, and the mean
     share of 8-grams found in the index for the 300 questions built from training stories and from unseen stories
     (the notebook printed 17.1 passes, 100.0 % and 17.1 %). The 1,500-step training itself (a GPU run) is NOT repeated.
Needs .work/tinystories-train-head-120mb.txt (the notebook downloads it there; the same Range request) and
data/lab-3-3-tinygpt/tinygpt-reference.pt. Run from the repository root:  python3 data/lab-7-3-evals/reruns/printed_numbers.py
Writes data/lab-7-3-evals/reruns/printed_numbers.json.
"""
import json, os, pathlib, sys, time

ROOT = pathlib.Path(__file__).resolve().parents[3]
os.chdir(ROOT)
os.environ["LAB_OUT_DIR"] = str(ROOT / ".work" / "lab73-scratch")        # the notebook's save_csv is never called here
SRC = (ROOT / "notebooks/src/lab-7-3-evals.py").read_text()

def between(a, b, include_b=False):
    i = SRC.index(a)
    j = SRC.index(b, i + len(a))
    return SRC[i:j + (len(b) if include_b else 0)]

ns = {"__name__": "lab73_rerun"}
exec(compile(SRC[:SRC.index("# ## 3 · Build: perplexity by hand")], "lab-7-3-evals.py:1-sec2", "exec"), ns)   # sections 1-2
exec(compile(between("def short_enough(s):", "\n\n\n@torch.no_grad()"), "short_enough", "exec"), ns)
exec(compile(between("def encodable(it):", "\n\n\nMC = {}"), "encodable", "exec"), ns)
exec(compile(between("def words(s):", "contam_rows = []"), "index", "exec"), ns)                            # section 6 index
exec(compile(between("MINI_N = 100 if FAST else 2000", "t0 = time.time()\nmini = train_mini"), "mini-stories", "exec"), ns)
exec(compile(between("def split_sentences(s):", "K = min(len(val_short)"), "10a-items", "exec"), ns)
passes = ns["MINI_STEPS"] * 16 * ns["T"] / len(ns["stream"])
ov_seen = float(ns["np"].mean([ns["overlap"](ns["item_text"](i), 8)[0] for i in ns["items_seen"]]))
ov_unseen = float(ns["np"].mean([ns["overlap"](ns["item_text"](i), 8)[0] for i in ns["items_unseen"]]))
index = ns["index"]
out = {
    "validation_tokens": int(len(ns["val_flat"])), "windows": int(ns["n_full"]),
    "mean_loss_nats": round(float(ns["losses"].mean()), 4), "perplexity": round(float(ns["math"].exp(ns["losses"].mean())), 2),
    "stories_train": len(ns["train_stories"]), "stories_validation": len(ns["val_stories"]),
    "heldout_short_stories": len(ns["val_short"]), "heldout_short_bytes": int(ns["val_bytes"].sum()),
    "indexed_stories": ns["N_INDEX"], "distinct_5grams": len(index[5]), "distinct_8grams": len(index[8]), "distinct_13grams": len(index[13]),
    "mini_stories": len(ns["mini_stories"]), "mini_stream_tokens": len(ns["stream"]), "mini_steps": ns["MINI_STEPS"], "passes_over_training_stories": round(passes, 2),
    "items_seen": len(ns["items_seen"]), "items_unseen": len(ns["items_unseen"]),
    "mean_8gram_overlap_items_from_training_stories_pct": round(100 * ov_seen, 1),
    "mean_8gram_overlap_items_from_unseen_stories_pct": round(100 * ov_unseen, 1),
}
for k, v in out.items():
    print(f"{k:55s} {v}")
(ROOT / "data/lab-7-3-evals/reruns/printed_numbers.json").write_text(json.dumps(out, indent=2) + "\n")
