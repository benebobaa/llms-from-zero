"""Why the step-0 samples of Ch 3.3 are not 'drawn almost uniformly': the untrained tied model (seed 1337, the
training run's initial weights) ranks the INPUT token at the top of its logits, and the samples use top-k 40.
CPU, float32. Run from the repo root: TS120=<slice> uv run --with torch --with tiktoken --with numpy python data/lab-3-3-tinygpt/reruns/step0_samples.py"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parent))
from common import *
torch.set_num_threads(4)
torch.manual_seed(1337); m0 = GPT(cfg); m0.eval()
g = torch.Generator().manual_seed(5)
x = torch.randint(0, V, (8, 256), generator=g)                       # 8 windows of 256 random token ids
with torch.no_grad(): lg, _ = m0(x)
print(f"untrained model (seed 1337) on 8 x 256 random token ids, V = {V:,}")
print(f"  full softmax at temperature 1: mean entropy {(-(lg.softmax(-1) * lg.log_softmax(-1)).sum(-1)).mean().item():.3f}   (log V = {math.log(V):.3f})")
print(f"  the logit argmax equals the input token at {100 * (lg.argmax(-1) == x).float().mean().item():.1f} % of positions")
rk = (lg > lg.gather(-1, x[..., None])).sum(-1).float() + 1
print(f"  mean rank of the input token among the {V:,} logits: {rk.mean().item():.1f} (a uniform draw would give {(V + 1) / 2:,.0f}); in the top 40: {100 * (rk <= 40).float().mean().item():.1f} % of positions")
print("\nthe three step-0 samples of the chapter (prompts of Lab 3.3, T = 0.8, top-k 40, 60 tokens, seeds 0..2), regenerated on the CPU:")
SS = json.load(open(D / "lab-3-3-tinygpt" / "samples.json"))
S, Q = SS["reference"]["checkpoints"]["0"], SS["quick"]["checkpoints"]["0"]   # reference: RTX 3060 bfloat16; quick: M1 CPU float32 (same seed-1337 initial model)
for k, it in enumerate(S):
    ids = torch.tensor([encode(it["prompt"])]); out = generate(m0, ids, 60, 0.8, 40, seed=k)[0].tolist()[len(ids[0]):]
    txt = decode(out)
    adj = sum(a == b for a, b in zip(out, out[1:]))
    print(f"  sample {k}: {len(set(out))} distinct tokens in 60; adjacent repeated tokens {adj}; "
          f"tokens that already occurred earlier in the continuation {sum(out[i] in out[:i] for i in range(len(out)))}; "
          f"identical to the stored quick-run (M1 CPU float32) sample: {txt.strip() in Q[k]['text']}; to the stored reference-run (GPU bfloat16) sample: {txt.strip() in it['text']}")

import csv
with open(pathlib.Path(__file__).parent / "step0_untrained.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["metric", "value"])
    w.writerow(["mean entropy of the full softmax (nats; log V = 9.854)", round((-(lg.softmax(-1) * lg.log_softmax(-1)).sum(-1)).mean().item(), 3)])
    w.writerow(["percent of positions where the logit argmax is the input token", round(100 * (lg.argmax(-1) == x).float().mean().item(), 1)])
    w.writerow(["mean rank of the input token among the 19,040 logits", round(rk.mean().item(), 1)])
    w.writerow(["percent of positions where the input token is in the top 40", round(100 * (rk <= 40).float().mean().item(), 1)])
