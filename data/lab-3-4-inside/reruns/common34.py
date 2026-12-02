"""Shared pieces of the Lab 3.4 CPU reruns: the notebook's run() (the forward pass written out block by block, with head
ablation), the validation windows, the 68 name tokens. Imports the helpers of ../../lab-3-3-tinygpt/reruns/common.py
(inputs: the TinyStories slice TS120, the reference checkpoint; see there)."""
import sys, pathlib
sys.path.insert(1, str(pathlib.Path(__file__).resolve().parents[2] / "lab-3-3-tinygpt" / "reruns"))
from common import *

torch.set_num_threads(6)
trf, vaf, val_ids = data()
m = load()
for p in m.parameters(): p.requires_grad_(False)
L, H, DM, DH = 4, 4, 128, 32


@torch.no_grad()
def run(idx, ablate=None, att=False, head_out=False):
    """ablate: {(layer, head): None (zero) | tensor [DH] (mean over all positions) | tensor [T, DH] (mean per position)}."""
    B, Tn = idx.shape; x = m.wte(idx) + m.wpe(torch.arange(Tn)); atts, outs = [], []
    mask = torch.tril(torch.ones(Tn, Tn, dtype=torch.bool))
    for l, blk in enumerate(m.blocks):
        h = blk.ln1(x); q, k, v = blk.attn.qkv(h).split(DM, dim=2); q, k, v = (t.view(B, Tn, H, DH).transpose(1, 2) for t in (q, k, v))
        a = ((q @ k.transpose(-2, -1)) / math.sqrt(DH)).masked_fill(~mask, float("-inf")).softmax(-1); y = a @ v      # [B, H, T, DH]
        if head_out: outs.append(y.clone())
        for (al, ah), val in (ablate or {}).items():
            if al == l:
                if val is None: y[:, ah] = 0
                elif val.dim() == 2: y[:, ah] = val[:Tn]
                else: y[:, ah] = val
        if att: atts.append(a)
        x = x + blk.attn.proj(y.transpose(1, 2).reshape(B, Tn, DM)); x = x + blk.mlp(blk.ln2(x))
    return {"logits": m.lm_head(m.ln_f(x)), "att": atts, "head_out": outs}


n_win = (len(vaf) - 1) // T
WIN_X = torch.from_numpy(vaf[: n_win * T].reshape(n_win, T)); WIN_Y = torch.from_numpy(vaf[1: n_win * T + 1].reshape(n_win, T))
EVAL, REF = slice(0, 256), slice(256, 512)     # the notebook: windows for every loss / windows for the mean head outputs


def mean_loss(x, y, ablate=None):
    tot = 0.0; c = 0
    for i in range(0, len(x), 32):
        lg = run(x[i:i + 32], ablate)["logits"]; tot += F.cross_entropy(lg.reshape(-1, V), y[i:i + 32].reshape(-1), reduction="sum").item(); c += y[i:i + 32].numel()
    return tot / c


def name_tokens():
    """The notebook's 68 names: tokens that follow ' named' at least 3 times in the validation stories, plus their no-space variants."""
    named = encode(" named")[0]; cnt = {}
    for a in val_ids:
        for i in np.where(a[:-1] == named)[0]: cnt[int(a[i + 1])] = cnt.get(int(a[i + 1]), 0) + 1
    base = {t for t, c in cnt.items() if c >= 3}; names = set(base)
    for t in list(base):
        try:
            ids = encode(decode([t]).strip())
            if len(ids) == 1: names.add(ids[0])
        except KeyError: pass
    names.discard(EOTn); return base, names
