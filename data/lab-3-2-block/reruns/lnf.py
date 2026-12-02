import io, contextlib, math, sys
src=open('/Users/bene/Documents/benelabs/.worktrees/llms-fix-c-3/notebooks/src/lab-3-2-block.py').read()
i=src.index("grad_rows = []")
ns={}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(src[:i],"nb","exec"),ns)
import torch, torch.nn as nn, torch.nn.functional as F
TB=ns['TransformerBlock']
def measure(depth,use_res,norm_mode,keep_lnf,seed=0,d_model=64,n_head=4,vocab=100):
    torch.manual_seed(seed)
    blocks=nn.ModuleList([TB(d_model,n_head,causal=True,use_residual=use_res,norm_mode=norm_mode) for _ in range(depth)])
    ln_f=nn.LayerNorm(d_model) if (norm_mode=="pre" or keep_lnf) else nn.Identity()
    head=nn.Linear(d_model,vocab,bias=False)
    x=torch.randn(4,16,d_model,requires_grad=True)
    t=torch.randint(0,vocab,(4,16))
    h=x
    for b in blocks: h=b(h)
    act=h.std().item()
    loss=F.cross_entropy(head(ln_f(h)).view(-1,vocab),t.view(-1)); loss.backward()
    gb0=math.sqrt(sum(p.grad.pow(2).sum().item() for p in blocks[0].parameters()))
    gbL=math.sqrt(sum(p.grad.pow(2).sum().item() for p in blocks[-1].parameters()))
    return dict(act=act,gx=x.grad.norm().item(),gq=blocks[0].attn.w_q.weight.grad.norm().item(),gb0=gb0,gbL=gbL)
print("seed0 harness check vs CSV (book, ln_f dropped):")
for v,r,m in [("res_no_ln",True,"none"),("no_res_no_ln",False,"none")]:
    for L in (2,8,16,32):
        d=measure(L,r,m,False); print(v,L,{k:f"{x:.3e}" for k,x in d.items()})
print("\nWITH ln_f kept, seed 0:")
for v,r,m in [("res_no_ln",True,"none"),("no_res_no_ln",False,"none")]:
    for L in (2,4,8,16,32):
        d=measure(L,r,m,True); print(v,L,{k:f"{x:.3e}" for k,x in d.items()})
print("\nseeds 0-5, depth 32, res_no_ln: ratio gb0(depth32)/gb0(depth2) without vs with ln_f")
import numpy as np
for keep in (False,True):
    rs=[];g32=[];g2=[];gx=[];act=[]
    for s in range(6):
        a=measure(2,True,"none",keep,seed=s);b=measure(32,True,"none",keep,seed=s)
        rs.append(b['gb0']/a['gb0']);g32.append(b['gb0']);g2.append(a['gb0']);gx.append(b['gx']);act.append(b['act'])
    print("keep_lnf",keep,"ratios",[f"{r:.1f}" for r in rs],"median",f"{np.median(rs):.2f}","gb0@32",[f"{g:.3g}" for g in g32],"gb0@2",[f"{g:.3g}" for g in g2],"act32",[f"{g:.2f}" for g in act])
print("\nseeds 0-5 no_res_no_ln depth 32 / 16, with ln_f kept: gx, gq, gb0")
for keep in (False,True):
  for L in (8,16,32):
    print("keep",keep,"L",L,[ (f"{measure(L,False,'none',keep,seed=s)['gx']:.1e}",f"{measure(L,False,'none',keep,seed=s)['gb0']:.1e}") for s in range(3)])
