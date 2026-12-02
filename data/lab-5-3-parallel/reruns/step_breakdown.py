"""Rerun of Lab 5.3's step-time cell with the gradient averaging split into its parts, and a no-communication
control (Ch 5.3 "What the lab measured"). CPU processes (gloo), one thread each, on whatever machine runs it.

The notebook times `flat = torch.cat(...)`, `dist.all_reduce(flat)`, `flat /= ws` and the copy back into
`p.grad` as ONE block called "all-reduce". Here the same MLP (2,372,618 parameters), batch split, optimizer and
launcher (all read from notebooks/src/lab-5-3-parallel.py, so they cannot drift) are run in five modes:

  orig     the notebook's own step_time, mode "manual" (compute / wait / all-reduce block / optimizer / step)
  pack     the same step with the block timed line by line: pack (cat), all_reduce, divide, unpack (copy back)
  flatbuf  gradients live in ONE persistent flat buffer (no pack, no unpack): barrier, all_reduce, divide
  ddp      the notebook's step_time, mode "ddp" (real DistributedDataParallel; only the step is measured)
  nocomm   forward + backward + AdamW step on the per-process batch with NO communication at all (a barrier
           before the timed part only starts the ranks together): how much slower is the same work when 2 or 4
           processes share the machine?

Strong scaling (global batch 256). 4 interleaved repeats; every number is the mean over the ranks of that rank's
median over 30 steps (5 warm-up steps), as in the notebook. The load average before every run is printed:
this is NOT an idle machine, and no figure here replaces scaling.csv.

Run: python3 data/lab-5-3-parallel/reruns/step_breakdown.py   (needs torch; about 2 minutes on an M1)
"""
import os
import pathlib
import statistics
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[3]
src = (ROOT / "notebooks/src/lab-5-3-parallel.py").read_text()
helpers = src[src.index("HELPERS = r'''") + len("HELPERS = r'''"):src.index("'''\n\nWORK")]

EXTRA = r'''

def _batch_and_model(rank, per_rank_batch):
    model = make_model(0)
    X, y = make_data(per_rank_batch, rank)
    return model, X, y


def pack(rank, ws, per_rank_batch, steps=30, warmup=5):
    model, X, y = _batch_and_model(rank, per_rank_batch)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    params = list(model.parameters())
    keys = ["pack", "allreduce", "divide", "unpack", "block"]
    rec = {k: [] for k in keys}
    for i in range(warmup + steps):
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model(X), y).backward()
        dist.barrier()
        t0 = time.perf_counter()
        flat = torch.cat([p.grad.reshape(-1) for p in params])
        t1 = time.perf_counter()
        dist.all_reduce(flat)
        t2 = time.perf_counter()
        flat /= ws
        t3 = time.perf_counter()
        off = 0
        for p in params:
            n = p.numel()
            p.grad.copy_(flat[off:off + n].view_as(p))
            off += n
        t4 = time.perf_counter()
        opt.step()
        if i >= warmup:
            for k, v in zip(keys, [t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0]):
                rec[k].append(v * 1000)
    med = lambda a: sorted(a)[len(a) // 2]
    return {k: med(v) for k, v in rec.items()}


def flatbuf(rank, ws, per_rank_batch, steps=30, warmup=5):
    model, X, y = _batch_and_model(rank, per_rank_batch)
    params = list(model.parameters())
    flat = torch.zeros(sum(p.numel() for p in params))
    off = 0
    for p in params:                       # every gradient is a view into the one buffer: nothing to pack or unpack
        p.grad = flat[off:off + p.numel()].view_as(p)
        off += p.numel()
    opt = torch.optim.AdamW(params, lr=1e-3)
    rec = {"allreduce": [], "step": []}
    for i in range(warmup + steps):
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=False)   # in place: the views stay valid
        F.cross_entropy(model(X), y).backward()
        dist.barrier()
        t1 = time.perf_counter()
        dist.all_reduce(flat)
        flat /= ws
        t2 = time.perf_counter()
        opt.step()
        t3 = time.perf_counter()
        if i >= warmup:
            rec["allreduce"].append((t2 - t1) * 1000)
            rec["step"].append((t3 - t0) * 1000)
    med = lambda a: sorted(a)[len(a) // 2]
    return {k: med(v) for k, v in rec.items()}


def nocomm(rank, ws, per_rank_batch, steps=30, warmup=5):
    model, X, y = _batch_and_model(rank, per_rank_batch)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    rec = {"compute": [], "opt": [], "step": []}
    for i in range(warmup + steps):
        dist.barrier()                     # only to start the ranks together; not timed
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model(X), y).backward()
        t1 = time.perf_counter()
        opt.step()
        t2 = time.perf_counter()
        if i >= warmup:
            rec["compute"].append((t1 - t0) * 1000)
            rec["opt"].append((t2 - t1) * 1000)
            rec["step"].append((t2 - t0) * 1000)
    med = lambda a: sorted(a)[len(a) // 2]
    return {k: med(v) for k, v in rec.items()}
'''

work = pathlib.Path(tempfile.mkdtemp(prefix="lab53_rerun_"))
(work / "lab53_helpers.py").write_text(helpers + EXTRA)
sys.path.insert(0, str(work))
import lab53_helpers as H  # noqa: E402

def main():
    GLOBAL, REPS, WORLDS = 256, 4, (1, 2, 4)
    runs = {}      # (mode, ws, rep) -> mean over ranks of each key
    loads = []
    for rep in range(REPS):
        for w in WORLDS:
            per = GLOBAL // w
            for mode in ("orig", "pack", "flatbuf", "ddp", "nocomm"):
                if mode in ("pack", "flatbuf") and w == 1:
                    continue
                loads.append(os.getloadavg()[0])
                if mode in ("orig", "ddp"):
                    res = H.ok_results(H.launch("step_time", w, ("manual" if mode == "orig" else "ddp", per)))
                else:
                    res = H.ok_results(H.launch(mode, w, (per,)))
                runs[(mode, w, rep)] = {k: statistics.mean(r[k] for r in res) for k in res[0]}
    print(f"load average (1 min) before the runs: min {min(loads):.1f}  max {max(loads):.1f}  ({os.cpu_count()} logical cores)")


    def fastest(mode, w, key="step"):
        """The repeat with the smallest step (block for 'pack'), as the notebook picks its repeat."""
        ks = [(mode, w, r) for r in range(REPS) if (mode, w, r) in runs]
        return min(ks, key=lambda k: runs[k][key])


    print("\nA. the notebook's step (orig), fastest of 4 repeats; the block called 'all-reduce' is t3 - t2")
    for w in WORLDS:
        k = fastest("orig", w)
        print(f"   {w} proc: " + "  ".join(f"{n} {runs[k][n]:.1f}" for n in ("compute", "wait", "allreduce", "opt", "step")))

    print("\nB. the same block timed line by line (pack = torch.cat, all_reduce, divide, unpack = copy back), all 4 repeats")
    for w in (2, 4):
        shares = []
        for rep in range(REPS):
            r = runs[("pack", w, rep)]
            loc = r["pack"] + r["divide"] + r["unpack"]
            shares.append(100 * loc / r["block"])
            print(f"   {w} procs repeat {rep}: pack {r['pack']:.2f}  all_reduce {r['allreduce']:.2f}  divide {r['divide']:.2f}  "
                  f"unpack {r['unpack']:.2f}  block {r['block']:.2f} ms  -> local copy/divide {shares[-1]:.1f} % of the block")
        k = fastest("pack", w, "block")
        r = runs[k]
        print(f"   {w} procs, fastest repeat {k[2]}: all_reduce alone {r['allreduce']:.2f} ms of a {r['block']:.2f} ms block "
              f"({100 * r['allreduce'] / r['block']:.1f} %); local share over the 4 repeats: {min(shares):.1f} to {max(shares):.1f} %")

    print("\nC. step time (ms), fastest of 4 repeats: notebook manual, one flat buffer (no pack/unpack), real DDP")
    for w in (2, 4):
        print(f"   {w} procs: manual {runs[fastest('orig', w)]['step']:.1f}   flat buffer {runs[fastest('flatbuf', w)]['step']:.1f}   "
              f"DDP {runs[fastest('ddp', w)]['step']:.1f}      (flat buffer: barrier + all_reduce + divide "
              f"{runs[fastest('flatbuf', w)]['allreduce']:.2f} ms)")
    print(f"   1 proc: manual {runs[fastest('orig', 1)]['step']:.1f}   DDP {runs[fastest('ddp', 1)]['step']:.1f}")

    print("\nD. no communication at all (forward + backward, then optimizer), global batch 256 split over the processes")
    for w in WORLDS:
        k = fastest("nocomm", w)
        print(f"   {w} proc: per-rank batch {GLOBAL // w}: compute {runs[k]['compute']:.1f}  opt {runs[k]['opt']:.1f}  "
              f"step {runs[k]['step']:.1f} ms   (all repeats, step: "
              + ", ".join(f"{runs[('nocomm', w, r)]['step']:.1f}" for r in range(REPS)) + ")")


if __name__ == "__main__":
    main()
