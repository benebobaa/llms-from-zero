"""CPU rerun of the numbers Lab 3.3 only printed (no CSV): the data counts, the unigram loss, bytes per token,
the five checks before training, the learning rate at the last step. float32, this Mac.
Run from the repo root: TS120=<slice> uv run --with torch --with tiktoken --with numpy python data/lab-3-3-tinygpt/reruns/data_and_checks.py"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parent))
from common import *
torch.set_num_threads(4)
print(f"torch {torch.__version__}, cpu, float32")

# --- data (Lab 3.3 section 2)
stories, tr_s, va_s = stories_split()
trf, vaf, _ = data()
print(f"stories {len(stories):,} (train {len(tr_s):,}, validation {len(va_s):,})")
print(f"train tokens {len(trf):,}   validation tokens {len(vaf):,}   V = {V:,}   log V = {math.log(V):.4f}")
file_bytes = TS120.stat().st_size
print(f"slice file {file_bytes:,} bytes; file bytes / all tokens = {file_bytes / (len(trf) + len(vaf)):.4f}   (the notebook's 'bytes per token')")
text_bytes = sum(len(s.encode()) for s in stories)
n_eot = len(stories)
print(f"story text alone (stripped, without the {n_eot:,} '<|endoftext|>' separators) {text_bytes:,} bytes;"
      f" / (all tokens - {n_eot:,} end-of-story tokens) = {text_bytes / (len(trf) + len(vaf) - n_eot):.4f};"
      f" / all tokens = {text_bytes / (len(trf) + len(vaf)):.4f}")
print(f"training array as uint16: {len(trf) * 2 / 1e6:.1f} MB")
counts = np.bincount(trf, minlength=V) + 1.0; pu = counts / counts.sum()
print(f"unigram loss on the validation tokens (train counts + 1): {float(-np.log(pu[vaf]).mean()):.5f}")

# --- the five checks before training (notebook section 3): seed 0 model, first window of the training array
torch.manual_seed(0); m0 = GPT(cfg); m0.eval()
print(f"parameters {sum(p.numel() for p in m0.parameters()):,}")
x0 = torch.from_numpy(trf[None, :T + 1])
_, loss = m0(x0[:, :-1], x0[:, 1:]); print(f"seed 0: step-zero loss on one window {loss.item():.4f}")
with torch.no_grad():
    a, _ = m0(x0[:, :-1]); b, _ = m0(x0[:, :-1], manual=True)
    print(f"library vs hand-written attention: max abs difference of the logits {(a - b).abs().max().item():.2e}   (hardware dependent: the book's GPU run printed 7.75e-07)")
    x1 = x0[:, :-1].clone(); x1[0, 100] = (x1[0, 100] + 1) % V; c, _ = m0(x1)
    print(f"changing token 100: before position 100 {(a[0, :100] - c[0, :100]).abs().max().item():.1e}, from position 100 on {(a[0, 100:] - c[0, 100:]).abs().max().item():.1e}")

# --- the step-zero loss of the training run's model (seed 1337) on the 256 fixed windows (Lab 3.3 uses seed 1337 for the model)
def fixed(dat, n, seed):
    g = torch.Generator().manual_seed(seed); ix = torch.randint(0, len(dat) - T - 1, (n,), generator=g).tolist()
    return (torch.from_numpy(np.stack([dat[i:i + T] for i in ix])), torch.from_numpy(np.stack([dat[i + 1:i + 1 + T] for i in ix])))
@torch.no_grad()
def mean_loss(m, x, y):
    tot = 0.0
    for i in range(0, len(x), 64):
        _, l = m(x[i:i + 64], y[i:i + 64]); tot += l.item() * len(x[i:i + 64])
    return tot / len(x)
torch.manual_seed(1337); m1 = GPT(cfg); m1.eval()
print(f"seed 1337 (the training run's initial model), 256 fixed training windows (seed 11): {mean_loss(m1, *fixed(trf, 256, 11)):.4f}")
print("(the seed-0 value above is a different random model: the checks use seed 0, the training run 1337)")

# --- learning rate at the last step (notebook lr_at, 8,000 steps, warm-up 200, max 2e-3)
def lr_at(step, max_lr=2e-3, warm=200, total=8000, mr=0.1):
    if step < warm: return max_lr * (step + 1) / warm
    p = min(1, (step - warm) / max(1, total - warm)); return max_lr * (mr + (1 - mr) * 0.5 * (1 + math.cos(math.pi * p)))
for s in (0, 199, 200, 1000, 4000, 7999, 8000): print(f"lr_at({s}) = {lr_at(s):.6e}")
print(f"fraction of the peak at step 7,999: {lr_at(7999) / 2e-3:.4f}")

# --- the samples: how many of the 12 stored reference samples contain the end-of-story token
S = json.load(open(D / "lab-3-3-tinygpt" / "samples.json"))["reference"]["checkpoints"]
n = sum(1 for step in S for it in S[step]); k = sum("<|endoftext|>" in it["text"] for step in S for it in S[step])
print(f"stored reference samples: {n}, containing <|endoftext|>: {k}", {step: [("<|endoftext|>" in it["text"]) for it in S[step]] for step in S})

# --- run times from the measured rates (arithmetic)
for name, tps in (("M1 CPU", 9898), ("M1 mps", 22149)):
    s = 131_072_000 / tps; print(f"{name}: {tps:,} tokens/s -> {s:,.0f} s = {s / 3600:.4f} h = {int(s // 3600)} h {(s % 3600) / 60:.1f} min")
print("speed ratios: bf16 b64 / M1 cpu %.2f, / M1 mps %.2f; fp32 b16 / M1 cpu %.2f, / M1 mps %.2f; fp32 b64 / M1 cpu %.2f"
      % (334406 / 9898, 334406 / 22149, 161113 / 9898, 161113 / 22149, 173937 / 9898))

import csv
with open(pathlib.Path(__file__).parent / "data_and_checks.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["quantity", "value"])
    for k, v in (("stories", len(stories)), ("train stories", len(tr_s)), ("validation stories", len(va_s)), ("train tokens", len(trf)), ("validation tokens", len(vaf)),
                 ("vocabulary used V", V), ("slice file bytes", file_bytes), ("file bytes per token", round(file_bytes / (len(trf) + len(vaf)), 4)),
                 ("story text bytes (without separators)", text_bytes), ("story text bytes per story token (without end-of-story tokens)", round(text_bytes / (len(trf) + len(vaf) - n_eot), 4)),
                 ("unigram loss on validation tokens", round(float(-np.log(pu[vaf]).mean()), 5)),
                 ("step-zero loss, seed 0, one window", round(loss.item(), 4)), ("step-zero loss, seed 1337, 256 fixed training windows", round(mean_loss(m1, *fixed(trf, 256, 11)), 4)),
                 ("library vs hand-written attention, max abs logit difference (CPU)", float(f"{(a - b).abs().max().item():.2e}")),
                 ("learning rate used by the last update (step 7,999)", float(f"{lr_at(7999):.6e}")),
                 ("reference samples containing <|endoftext|> (of 12)", k),
                 ("hours at the M1 CPU rate (9,898 tokens/s)", round(131_072_000 / 9898 / 3600, 4)), ("hours at the M1 mps rate (22,149 tokens/s)", round(131_072_000 / 22149 / 3600, 4)),
                 ("speed ratio bf16 b64 / M1 CPU", round(334406 / 9898, 2)), ("speed ratio bf16 b64 / M1 mps", round(334406 / 22149, 2)),
                 ("speed ratio fp32 b16 / M1 CPU", round(161113 / 9898, 2)), ("speed ratio fp32 b16 / M1 mps", round(161113 / 22149, 2))):
        w.writerow([k, v])
