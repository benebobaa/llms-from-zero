"""(1) How the notebook's 68 name tokens arise (tokens after ' named' at least 3 times, plus no-space variants).
(2) The token-only baseline of the probes: as in the notebook (a majority-label lookup fitted on the probe's own 6.9 k / 9.6 k
training positions; an unseen token is predicted 0) and fitted on the first 256 positions of every one of the 130,263 training
stories (balanced-prior rule: predict 1 if P(token | label 1) > P(token | label 0)). Same positions, splits and test sets as
the notebook (5 splits). CPU. Run from the repo root:
TS120=<slice> uv run --with torch --with tiktoken --with numpy python data/lab-3-4-inside/reruns/names_and_baseline.py"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parent))
from common34 import *
base, NAMES = name_tokens()
print(f"tokens that follow ' named' at least 3 times: {len(base)}; with their no-space variants: {len(NAMES)}   (book: 68)")
NAME_ARR = np.zeros(V, dtype=np.int8); NAME_ARR[list(NAMES)] = 1
quote_chars = np.array([decode([i]).count('"') for i in range(V)])
rng = np.random.default_rng(7); SF = 0.12
story_len = [min(len(a), T) for a in val_ids]; order_len = np.argsort(story_len)
LQ, LN, SID, TOK = [], [], [], []
for i0 in range(0, len(order_len), 32):
    for i in order_len[i0:i0 + 32]:
        n = story_len[i]; toks = val_ids[i][:n]
        inside = (np.cumsum(quote_chars[toks]) % 2).astype(np.int8); nxt = np.zeros(n, dtype=np.int8); nxt[:-1] = NAME_ARR[toks[1:]]
        pos = np.arange(1, n - 1); keep = pos[rng.random(len(pos)) < SF]
        if len(keep) == 0: continue
        LQ.append(inside[keep]); LN.append(nxt[keep]); SID.append(np.full(len(keep), i)); TOK.append(toks[keep])
LQ, LN, SID, TOK = map(np.concatenate, (LQ, LN, SID, TOK)); print(f"probe positions {len(LQ):,}   (book: 60,516)")
def balanced_split(labels, seed, test_frac=0.3, cap_train=6000, cap_test=2500):
    r = np.random.default_rng(seed); su = np.unique(SID); ts = set(r.choice(su, int(len(su) * test_frac), replace=False).tolist()); is_test = np.array([s in ts for s in SID]); out = []
    for side, cap in ((~is_test, cap_train), (is_test, cap_test)):
        pos = np.where(side & (labels == 1))[0]; neg = np.where(side & (labels == 0))[0]; k = min(len(pos), len(neg), cap)
        out.append(np.concatenate([r.choice(pos, k, replace=False), r.choice(neg, k, replace=False)]))
    return out
def tok_only(trn, te, y):
    c = {}
    for t_, l_ in zip(TOK[trn], y[trn]): c.setdefault(int(t_), [0, 0])[int(l_)] += 1
    return np.mean([(0 if c.get(int(t_)) is None else int(c[int(t_)][1] > c[int(t_)][0])) == l_ for t_, l_ in zip(TOK[te], y[te])])
# token / label counts over the training stories ([<eot>] + the first 255 tokens of each story: the same positions as the probe's)
EOTpos = np.where(trf == EOTn)[0]; starts = np.concatenate([[0], EOTpos[:-1] + 1])
cq = np.zeros((V, 2)); cn = np.zeros((V, 2))
for s, e in zip(starts, EOTpos):
    toks = np.concatenate([[EOTn], trf[s:e + 1]])[:T]; n = len(toks)
    inside = (np.cumsum(quote_chars[toks]) % 2); nxt = np.zeros(n, dtype=int); nxt[:-1] = NAME_ARR[toks[1:]]; p = np.arange(1, n - 1)
    np.add.at(cq, (toks[p], inside[p]), 1); np.add.at(cn, (toks[p], nxt[p]), 1)
def tok_full(te, y, c):
    pr = c / c.sum(0, keepdims=True); return ((pr[TOK[te], 1] > pr[TOK[te], 0]).astype(int) == y[te]).mean()
print(f"training positions used for the full-data baseline: {int(cq.sum()):,}")
res = []
for name, lab, c in (("inside a quote", LQ, cq), ("next token is a name", LN, cn)):
    a, b, ntr = [], [], []
    for sp in range(5):
        trn, te = balanced_split(lab, sp); a.append(tok_only(trn, te, lab)); b.append(tok_full(te, lab, c)); ntr.append(len(trn))
    print(f"{name:22s} token-only as in the notebook {np.mean(a):.4f}   fitted on all training stories {np.mean(b):.4f}   (mean of 5 splits)")
    print(f"{'':22s} probe training positions per split (balanced): {ntr}, mean {np.mean(ntr):,.0f}")
    res.append((name, np.mean(a), np.mean(b), np.mean(ntr)))

import csv
with open(pathlib.Path(__file__).parent / "names_and_baseline.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["property", "token-only baseline as in the notebook (small training set)", "token-only baseline fitted on all training stories", "mean number of probe training positions per split", "mean of 5 splits; name tokens: %d after ' named' >= 3 times, %d with no-space variants" % (len(base), len(NAMES))])
    for name, a_, b_, n_ in res: w.writerow([name, round(a_, 4), round(b_, 4), round(n_), ""])
