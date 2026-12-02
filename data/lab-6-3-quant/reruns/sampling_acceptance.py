"""The speculative sampling rule of Lab 6.3 (cell 'The output distribution is unchanged'), rerun on CPU.

Same code and seed as the notebook, plus the acceptance share the notebook did not save:
share of draws accepted = Sigma min(p, q) = 0.65 on paper.
Usage: uv run --with torch python3 sampling_acceptance.py
"""
import torch

p = torch.tensor([0.50, 0.20, 0.15, 0.10, 0.05])
q = torch.tensor([0.20, 0.40, 0.10, 0.25, 0.05])
gen = torch.Generator().manual_seed(0)
N = 2_000_000
x = torch.multinomial(q, N, replacement=True, generator=gen)
accept = torch.rand(N, generator=gen) < torch.minimum(torch.ones(5), p / q)[x]
resid = torch.clamp(p - q, min=0)
resid = resid / resid.sum()
y = torch.where(accept, x, torch.multinomial(resid, N, replacement=True, generator=gen))
emp = torch.bincount(y, minlength=5).float() / N
emp_q = torch.bincount(x, minlength=5).float() / N
print("empirical after the rule :", [round(v, 5) for v in emp.tolist()])
print("empirical draft alone    :", [round(v, 5) for v in emp_q.tolist()])
print("saved CSV (after / alone): 0.50028 0.19978 0.15018 0.0998 0.04996 / 0.20048 0.39965 0.09996 0.24995 0.04996")
print("largest gap from p, with the rule:", round((emp - p).abs().max().item(), 5), "| without:", round((emp_q - p).abs().max().item(), 5))
print("accepted share of the draws:", round(accept.float().mean().item(), 5), "| sum min(p, q) =", round(torch.minimum(p, q).sum().item(), 5))
