"""Does forgetting to shift the targets show at step zero? (technical review g-2, finding 2)

Three checks on CPU, same text for all:
  A. an untied random model (embedding table + separate output layer, both std 0.02), V = 50,257
  B. a freshly initialised GPT-2 small (random weights, tied head, no training)
  C. a small tied GPT-2-shaped model (2 layers, d = 128) trained 100 steps with AdamW,
     targets shifted correctly vs not shifted (target = the token already given as input)

Usage: python step_zero_targets.py <text file>   (the first 4 MB of TinyStories-valid.txt, as in Lab 2.2)
"""
import math
import sys

import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Config, GPT2LMHeadModel

text = open(sys.argv[1], "rb").read().decode("utf-8", errors="ignore")
ids = torch.tensor(tiktoken.get_encoding("gpt2").encode(text[:600_000], allowed_special={"<|endoftext|>"}))
V = 50257
print(f"tokens used: {len(ids):,}   V = {V:,}   log V = {math.log(V):.4f}")


def batch(T, B, seed):
    g = torch.Generator().manual_seed(seed)
    i = torch.randint(0, len(ids) - T - 1, (B,), generator=g)
    x = torch.stack([ids[j : j + T] for j in i])
    y = torch.stack([ids[j + 1 : j + T + 1] for j in i])
    return x, y


# A. untied random model
torch.manual_seed(0)
emb, head = nn.Embedding(V, 768), nn.Linear(768, V, bias=False)
nn.init.normal_(emb.weight, std=0.02)
nn.init.normal_(head.weight, std=0.02)
x, y = batch(256, 8, 0)
with torch.no_grad():
    logits = head(emb(x))
    print("\nA. untied random embedding + output layer (std 0.02), 8 x 256 windows")
    print(f"   unshifted targets (target = input): {F.cross_entropy(logits.reshape(-1, V), x.reshape(-1)).item():.4f}")
    print(f"   shifted targets (correct)         : {F.cross_entropy(logits.reshape(-1, V), y.reshape(-1)).item():.4f}")

# B. fresh GPT-2 small (tied)
torch.manual_seed(0)
gpt2 = GPT2LMHeadModel(GPT2Config()).eval()
print("\nB. freshly initialised GPT-2 small (124,439,808 weights, tied head), 8 x 256 windows")
print(f"   parameters: {sum(p.numel() for p in gpt2.parameters()):,}")
with torch.no_grad():
    logits = gpt2(x).logits
    print(f"   unshifted targets (target = input): {F.cross_entropy(logits.reshape(-1, V), x.reshape(-1)).item():.4f}")
    print(f"   shifted targets (correct)         : {F.cross_entropy(logits.reshape(-1, V), y.reshape(-1)).item():.4f}")
    same = (logits.argmax(-1) == x).float().mean().item()
    print(f"   share of positions where the largest logit is the input token: {same:.3f}")

# C. a small tied model trained with correct vs unshifted targets
print("\nC. small tied GPT-2-shaped model (2 layers, d = 128, 4 heads, T = 128), AdamW lr 1e-3, batch 8")
for name, shift in (("shifted (correct)", True), ("unshifted (bug)", False)):
    torch.manual_seed(0)
    cfg = GPT2Config(n_layer=2, n_embd=128, n_head=4, n_positions=128)
    m = GPT2LMHeadModel(cfg)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    row = []
    for step in range(101):
        x, y = batch(128, 8, 1000 + step)
        logits = m(x).logits
        loss = F.cross_entropy(logits.reshape(-1, V), (y if shift else x).reshape(-1))
        if step in (0, 10, 25, 50, 75, 100):
            row.append(f"step {step:3d} {loss.item():.4f}")
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(f"   {name:18s}: " + " | ".join(row))
