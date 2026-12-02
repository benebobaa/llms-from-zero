"""Regenerates the four temperature / top-k samples printed in Ch 3.3 part 6 (prompt 'One day, a girl named Mia found a', seed 0,
80 new tokens, the reference checkpoint) on the CPU in float32, saves them to temperature-samples.json and checks them against the
text of the chapter. (The notebook only printed them; the chapter text was copied from that output.)
Run from the repo root: TS120=<slice> uv run --with torch --with tiktoken --with numpy python data/lab-3-3-tinygpt/reruns/temperature_samples.py"""
import sys, pathlib, re; sys.path.insert(0, str(pathlib.Path(__file__).parent))
from common import *
torch.set_num_threads(4)
m = load(); chapter = (ROOT / "book" / "vol-3" / "ch-3-3.md").read_text()
out = {}
for temp, k in ((0.3, 40), (0.8, 40), (1.5, 40), (0.8, 1)):
    ids = torch.tensor([encode("One day, a girl named Mia found a")])
    toks = generate(m, ids, 80, temp, k, seed=0)[0].tolist(); text = decode(toks)
    out[f"temperature {temp}, top-k {k}"] = {"new_tokens": len(toks) - ids.shape[1], "text": text}
    t = text.strip(); j = chapter.find(t[:60])
    i = 0
    while j >= 0 and i < len(t) and chapter[j + i] == t[i]: i += 1
    print(f"temperature {temp}, top-k {k}: {len(toks) - ids.shape[1]} new tokens; identical to the chapter's sample for {i} of {len(t)} characters"
          + ("" if i == len(t) else f" (then CPU: {t[i - 15:i + 15]!r} / chapter: {chapter[j + i - 15:j + i + 15]!r})"))
(pathlib.Path(__file__).parent / "temperature-samples.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
