"""Rerun of the Lab 5.3 results that the chapter prints but tensor-parallel-check.csv, fsdp-check.csv and the
failure CSVs do not hold (Ch 5.3 parts 2-4 and In production, Lab 5.3 playgrounds 13a and 13c). Workers, launcher
and every function come from notebooks/src/lab-5-3-parallel.py (read at run time, so they cannot drift).

 - tensor parallelism, 2-way and 4-way: every printed difference (output, input gradient, A and B shard gradients,
   the two bias gradients), and the 2-way run with the backward all-reduce removed
 - playground 13a: the weight spread of the replicas BEFORE any step (seeds 100 and 101), and the three modes again
 - playground 13c: the 5-second timeout (error text, seconds) and the fixed run (mean loss)
 - FSDP: the default `fully_shard` call (does the mps AttributeError reproduce on this machine?)
 - the 64 MiB all-reduce again on this machine, whatever its load: the chapter's "moves with the load" sentence

Run: python3 data/lab-5-3-parallel/reruns/printed_outputs.py   (needs torch; about a minute)
"""
import os
import pathlib
import sys
import tempfile
import torch

ROOT = pathlib.Path(__file__).resolve().parents[3]
src = (ROOT / "notebooks/src/lab-5-3-parallel.py").read_text()
helpers = src[src.index("HELPERS = r'''") + len("HELPERS = r'''"):src.index("'''\n\nWORK")]
EXTRA = r'''

def spread_at_start(rank, ws):
    mine = flat_params(make_model(100 + rank))            # the notebook's diff-seed models, before any step
    gathered = [torch.zeros_like(mine) for _ in range(ws)]
    dist.all_gather(gathered, mine)
    return {"spread_step0": max((g - gathered[0]).abs().max().item() for g in gathered)}
'''
work = pathlib.Path(tempfile.mkdtemp(prefix="lab53_rerun_"))
(work / "lab53_helpers.py").write_text(helpers + EXTRA)
sys.path.insert(0, str(work))
import lab53_helpers as H  # noqa: E402


def main():
    print(f"PyTorch {torch.__version__}, {os.cpu_count()} logical cores, load average (1 min) {os.getloadavg()[0]:.1f}\n")
    print("tensor parallelism: worst difference over ranks from the unsplit layer (d = 64, h = 256, input [4, 8, 64])")
    tp_rows = []
    for w, backward in ((2, True), (4, True), (2, False)):
        res = H.ok_results(H.launch("tp_mlp", w) if backward else H.launch("tp_mlp", w, (64, 256, False)))
        keys = [k for k in res[0] if k.endswith("_diff")]
        label = f"{w}-way" + ("" if backward else ", backward all-reduce removed")
        print(f"  {label}: " + "  ".join(f"{k} {max(x[k] for x in res):.2e}" for k in keys))
        tp_rows.append([w, int(backward)] + [f"{max(x[k] for x in res):.3e}" for k in keys])
    import csv
    with (pathlib.Path(__file__).parent / "printed_outputs-tp.csv").open("w", newline="") as f:
        csv.writer(f).writerows([["ways", "backward_allreduce"] + keys] + tp_rows)

    print("\nplayground 13a")
    r = H.ok_results(H.launch("spread_at_start", 2))
    print(f"  weight spread between the two replicas before step 0 (seeds 100, 101): {max(x['spread_step0'] for x in r):.4e}")
    for mode in ("diff_seed_manual", "same_seed_manual", "diff_seed_ddp"):
        r = H.ok_results(H.launch("fail_seeds", 2, (mode,)))[0]
        print(f"  {mode:<18} spread after 50 steps {r['param_spread']:.4e}  held-out loss per rank {r['eval_loss_per_rank']}")
    print(f"  ln 10 = {torch.log(torch.tensor(10.0)).item():.4f}")

    print("\nplayground 13c (collective timeout 5 s)")
    res = H.launch("fail_deadlock", 2, (False,), collective_timeout=5, hard_timeout=60)
    for i, x in enumerate(res):
        print(f"  rank {i}: {x}")
    res = H.launch("fail_deadlock", 2, (True,), collective_timeout=5, hard_timeout=60)
    print("  fixed:", [x.get("result") for x in res])

    print("\nFSDP, default fully_shard call (2 processes)")
    res = H.launch("fsdp", 2)
    if all(x["ok"] for x in res):
        print("  default:", res[0]["result"].get("default", "FAILED"), "| default_error:", res[0]["result"]["default_error"])
    else:
        print("  failed:", res[0]["error"])

    print("\n64 MiB all-reduce on this machine (median of 10, bus bandwidth = 2(N-1)/N x bytes / time)")
    for w in (2, 4):
        res = H.ok_results(H.launch("allreduce_sizes", w, ([24],)))
        nbytes, ms = res[0][0]
        print(f"  {w} procs: {ms:.2f} ms  ->  {2 * (w - 1) / w * nbytes / (ms / 1000) / 1e9:.2f} GB/s   (load average now {os.getloadavg()[0]:.1f})")


if __name__ == "__main__":
    main()
