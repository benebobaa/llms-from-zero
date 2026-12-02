import math, torch, torch.nn as nn, torch.nn.functional as F
src=open('/Users/bene/Documents/benelabs/.worktrees/llms-fix-c-3/notebooks/src/lab-3-1-attention.py').read()
a=src.index("V_FP, T_FP, D_FP = 16, 12, 32"); b=src.index("# %% [markdown]\n# Symptom: on completely random")
exec(src[a:b])
