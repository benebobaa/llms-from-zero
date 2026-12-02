import math, torch, numpy as np
T=16
mask=torch.triu(torch.full((T,T),float("-inf")),diagonal=1)
def run(seed,D,scale):
    torch.manual_seed(seed)
    q=torch.randn(T,D,requires_grad=True);k=torch.randn(T,D);v=torch.randn(T,D)
    s=q@k.T
    if scale: s=s/math.sqrt(D)
    w=torch.softmax(s+mask,-1)
    out=w@v
    ((out[-1]**2).mean()).backward()
    return q.grad[-1].norm().item(), w[-1].max().item(), w[1:].max(-1).values.mean().item()
N=500
for D in (64,128,512):
    sc=np.array([run(s,D,True)[0] for s in range(N)])
    un=np.array([run(s,D,False)[0] for s in range(N)])
    mw=np.array([run(s,D,False)[1] for s in range(N)])
    print(f"d_k={D} scaled median {np.median(sc):.3e} mean {sc.mean():.3e} | unscaled median {np.median(un):.3e} mean {un.mean():.3e} p10 {np.percentile(un,10):.2e} p90 {np.percentile(un,90):.2e}")
    print(f"   frac unscaled<1e-6 {np.mean(un<1e-6):.3f}  <1e-3 {np.mean(un<1e-3):.3f}  frac unscaled > scaled median {np.mean(un>np.median(sc)):.3f}  frac unscaled>scaled same seed {np.mean(un>sc):.3f}  frac last-row max>0.999 {np.mean(mw>0.999):.3f}")
    ratio=sc/un
    print(f"   seed42 scaled/unscaled {run(42,D,True)[0]:.4e}/{run(42,D,False)[0]:.4e}; median ratio scaled/unscaled {np.median(ratio):.3g}; frac seeds ratio>1e6 {np.mean(ratio>1e6):.3f}; >1e3 {np.mean(ratio>1e3):.3f}")
    print(f"   seed42 percentile of unscaled: {np.mean(un<run(42,D,False)[0])*100:.1f}%; min unscaled {un.min():.2e}")
print("---extra")
for D in (64,512):
    sc=np.array([run(s,D,True)[0] for s in range(N)]); un=np.array([run(s,D,False)[0] for s in range(N)])
    print(D,"scaled p10/p90/min/max",np.percentile(sc,10),np.percentile(sc,90),sc.min(),sc.max(),"| unscaled min/max",un.min(),un.max(),"scaled<1e-3",np.mean(sc<1e-3))
    print("  seeds 0-5 unscaled:",[f"{run(s,D,False)[0]:.2e}" for s in range(6)], "scaled:",[f"{run(s,D,True)[0]:.2e}" for s in range(6)])
