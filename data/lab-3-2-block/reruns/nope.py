import io, contextlib, torch, torch.nn as nn, numpy as np
src=open('/Users/bene/Documents/benelabs/.worktrees/llms-fix-c-3/notebooks/src/lab-3-2-block.py').read()
i=src.index("grad_rows = []")
ns={}
with contextlib.redirect_stdout(io.StringIO()): exec(compile(src[:i],"nb","exec"),ns)
TB=ns['TransformerBlock']
V={"dog":0,"bites":1,"man":2,".":3}
a=torch.tensor([[0,1,2,3]]);b=torch.tensor([[2,1,0,3]])
def go(seed,nblocks):
    torch.manual_seed(seed)
    wte=nn.Embedding(4,16)
    blocks=[TB(16,4,causal=True) for _ in range(nblocks)]
    with torch.no_grad():
        ha,hb=wte(a),wte(b)
        for blk in blocks: ha,hb=blk(ha),blk(hb)
    return (ha[0,3]-hb[0,3]).abs().max().item()
for n in (1,2,3,4):
    d=[go(s,n) for s in range(20)]
    print(n,"blocks seed7:",f"{go(7,n):.3e}","| seeds0-19 median",f"{np.median(d):.3e}","min",f"{min(d):.1e}","max",f"{max(d):.2f}")
