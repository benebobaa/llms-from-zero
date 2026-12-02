# %% [markdown]
# # Lab 5.3 · Many GPUs
#
# **Goal:** run real distributed-training code on your laptop, with several CPU processes that talk to
# each other through PyTorch's `gloo` backend. You will do a ring all-reduce by hand, check that
# data-parallel gradients equal the gradients of one process on the whole batch, measure how step
# time and the all-reduce share change with 1, 2 and 4 processes, shard the optimizer state (ZeRO
# stage 1) and the whole model (FSDP), write a 2-way tensor-parallel MLP by hand, count the pipeline
# bubble, and break distributed training three ways.
#
# **Honesty label.** Every worker here is a **CPU process on one machine**, not a GPU. The
# communication is real (sockets on `localhost` moving real tensors) but it is *not* NVLink or
# InfiniBand, and the "speed-ups" you measure say how this laptop behaves, not how a GPU cluster
# behaves. Tensor parallelism is run as two processes for correctness only; pipeline parallelism is
# simulated as a schedule. Everything about real GPU interconnects is explained in the chapter and
# marked "not run here".
#
# **Runs on:** any laptop with 4 or more CPU cores (no GPU needed); macOS, Linux, Colab and Kaggle.
# Install locally with `uv run --with torch --with matplotlib`.
#
# **Versions tested:** printed by the last cell.

# %%
import csv
import math
import pathlib
import platform
import statistics
import sys
import tempfile
import textwrap
import time

import torch

print("PyTorch", torch.__version__, "| CPU cores visible:", __import__("os").cpu_count())
print("gloo available:", torch.distributed.is_available() and torch.distributed.is_gloo_available())


def out_dir():
    for candidate in (pathlib.Path("data"), pathlib.Path("../data")):
        if candidate.is_dir():
            d = candidate / "lab-5-3-parallel"
            d.mkdir(parents=True, exist_ok=True)
            return d
    return pathlib.Path(".")


def save_csv(name, header, rows):
    path = out_dir() / name
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"saved {path} ({len(rows)} rows)")


MACHINE = f"{platform.system()} {platform.machine()}, {__import__('os').cpu_count()} logical cores, CPU processes (gloo), not GPUs"

# %% [markdown]
# ## 1 · Predict first
#
# Write down your answers before running the cells below.
#
# 1. **Equivalence.** Two processes each compute the gradient of a 64-example batch's half, and an
#    all-reduce averages the two gradients. How far from the gradient of one process on all 64
#    examples will the result be (exactly equal, off by rounding noise around `1e-8`, or visibly
#    different)?
# 2. **Ring cost.** Four workers each hold a gradient of `S` numbers. In a ring all-reduce, how many
#    numbers does *each worker* send in total? (Hint: the chapter's formula has `N` in it.)
# 3. **Speed.** Train a 2.4-million-parameter MLP with a global batch of 256. With 1, 2 and 4 CPU
#    processes, what speed-up do you expect for 4 processes (ideal is `4×`)? Which share of the step
#    do you expect the all-reduce to take?
# 4. **Memory.** A 7-billion-parameter model on 8 GPUs, trained with Adam in mixed precision at
#    16 bytes per parameter: how many GB per GPU does ZeRO stage 1, 2 and 3 need (weights, gradients
#    and optimizer state only)?
# 5. **Bubble.** A pipeline has 4 stages. With 4 micro-batches, what fraction of each stage's time is
#    idle? With 16?

# %% [markdown]
# ## 2 · How processes talk: a helper module
#
# A notebook cell cannot be handed to `torch.multiprocessing.spawn`: the child processes start a fresh
# Python and must be able to `import` the function. So the next cell writes the worker code to a small
# module file, and every later cell imports it and launches it. **Which launcher this notebook uses:**
# `torch.multiprocessing.start_processes(..., start_method="spawn")` called from the notebook (not
# `torchrun`), because it works inside a headless notebook run. `torchrun` is the same idea started
# from a terminal; the worker functions would not change.
#
# Each worker runs with **one CPU thread** (`torch.set_num_threads(1)`), so that `N` processes use `N`
# cores and do not fight over them. Each worker joins a *process group* with `init_process_group`
# (backend `gloo`, rank `0 … N-1`, world size `N`); from then on `dist.all_reduce`, `dist.barrier` and
# friends are available. Read the module: every function is a few lines.

# %%
HELPERS = r'''
import json, os, pathlib, socket, tempfile, time
from datetime import timedelta

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp

D_IN, HIDDEN, N_CLASSES = 256, 1024, 10


def make_model(seed=0, dtype=torch.float32, depth=4):
    """MLP 256 -> 1024 -> 1024 -> 1024 -> 10 (about 2.4 M parameters), same init for the same seed."""
    torch.manual_seed(seed)
    layers, d = [], D_IN
    for _ in range(depth - 1):
        layers += [nn.Linear(d, HIDDEN), nn.ReLU()]
        d = HIDDEN
    layers.append(nn.Linear(d, N_CLASSES))
    return nn.Sequential(*layers).to(dtype)


def make_data(n, seed, dtype=torch.float32):
    """Random inputs, labels from a fixed random linear 'teacher' (so there is something to learn)."""
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, D_IN, generator=g)
    teacher = torch.randn(D_IN, N_CLASSES, generator=torch.Generator().manual_seed(123))
    return X.to(dtype), (X @ teacher).argmax(1)


def flat_params(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _entry(rank, fn_name, world_size, port, args, outdir, timeout_s):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank,
                            world_size=world_size, timeout=timedelta(seconds=timeout_s))
    out = pathlib.Path(outdir) / f"rank{rank}.json"
    try:
        res = globals()[fn_name](rank, world_size, *args)
        out.write_text(json.dumps({"ok": True, "result": res}))
    except BaseException as e:  # a worker never crashes the notebook: it reports
        out.write_text(json.dumps({"ok": False, "error": (type(e).__name__ + ": " + str(e))[:600]}))
    finally:
        try:
            dist.destroy_process_group()
        except Exception:
            pass


def launch(fn_name, world_size, args=(), collective_timeout=120, hard_timeout=600, retries=2):
    """Start `world_size` processes running fn_name(rank, world_size, *args); return [rank0, rank1, ...] results.
    If a process dies without reporting (a hard crash, seen once or twice on a loaded laptop), try again."""
    for attempt in range(retries + 1):
        outdir = tempfile.mkdtemp(prefix="lab53_")
        ctx = mp.start_processes(_entry, args=(fn_name, world_size, free_port(), args, outdir, collective_timeout),
                                 nprocs=world_size, join=False, start_method="spawn")
        t0, killed = time.time(), False
        try:
            while not ctx.join(timeout=0.5):
                if time.time() - t0 > hard_timeout:  # last resort: never hang the notebook
                    killed = True
                    for p in ctx.processes:
                        p.kill()
                    break
        except Exception:
            pass
        for p in ctx.processes:
            p.join(5)
        results = []
        for r in range(world_size):
            f = pathlib.Path(outdir) / f"rank{r}.json"
            results.append(json.loads(f.read_text()) if f.exists() else {"ok": False, "error": "no result (killed or crashed)"})
        crashed = any(r["error"].startswith("no result") for r in results if not r["ok"])
        if not crashed or killed or attempt == retries:
            return results
        print(f"[launch] a process of {fn_name} (world size {world_size}) crashed without a result; retrying (attempt {attempt + 2})")


def ok_results(results):
    bad = [r for r in results if not r["ok"]]
    if bad:
        raise RuntimeError(bad[0]["error"])
    return [r["result"] for r in results]


# ---------------------------------------------------------------- data parallel
def ddp_equiv(rank, ws, dtype_name, steps=20, batch=64):
    from torch.nn.parallel import DistributedDataParallel as DDP
    dtype = getattr(torch, dtype_name)
    X, y = make_data(batch, 0, dtype)
    # 1. one process, whole batch
    ref = make_model(0, dtype)
    F.cross_entropy(ref(X), y).backward()
    ref_grads = [p.grad.clone() for p in ref.parameters()]
    # 2. DDP: every rank takes its own slice of the batch
    lo, hi = rank * batch // ws, (rank + 1) * batch // ws
    model = DDP(make_model(0, dtype))
    F.cross_entropy(model(X[lo:hi]), y[lo:hi]).backward()
    grad_diff = max((p.grad - g).abs().max().item() for p, g in zip(model.parameters(), ref_grads))
    grad_scale = max(g.abs().max().item() for g in ref_grads)
    # 3. twenty SGD steps each way
    ref, opt_ref = make_model(0, dtype), None
    opt_ref = torch.optim.SGD(ref.parameters(), lr=0.1)
    for _ in range(steps):
        opt_ref.zero_grad()
        F.cross_entropy(ref(X), y).backward()
        opt_ref.step()
    model = DDP(make_model(0, dtype))
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    for _ in range(steps):
        opt.zero_grad()
        F.cross_entropy(model(X[lo:hi]), y[lo:hi]).backward()
        opt.step()
    param_diff = (flat_params(model) - flat_params(ref)).abs().max().item()
    # 4. are the replicas identical to each other?
    mine = flat_params(model)
    gathered = [torch.zeros_like(mine) for _ in range(ws)]
    dist.all_gather(gathered, mine)
    spread = max((g - gathered[0]).abs().max().item() for g in gathered)
    return {"grad_max_abs_diff": grad_diff, "grad_max_abs": grad_scale, "param_diff_after_steps": param_diff,
            "replica_spread": spread}


def step_time(rank, ws, mode, per_rank_batch, steps=30, warmup=5):
    from torch.nn.parallel import DistributedDataParallel as DDP
    model = make_model(0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    if mode == "ddp":
        model = DDP(model)
    params = list(model.parameters())
    X, y = make_data(per_rank_batch, rank)
    keys = ["compute", "wait", "allreduce", "opt", "step"]
    rec = {k: [] for k in keys}
    for i in range(warmup + steps):
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model(X), y).backward()
        t1 = time.perf_counter()
        t2 = t3 = t1
        if mode == "manual" and ws > 1:
            dist.barrier()                      # wait for the slowest rank
            t2 = time.perf_counter()
            flat = torch.cat([p.grad.reshape(-1) for p in params])
            dist.all_reduce(flat)               # sum over ranks
            flat /= ws                          # then average
            off = 0
            for p in params:
                n = p.numel()
                p.grad.copy_(flat[off:off + n].view_as(p))
                off += n
            t3 = time.perf_counter()
        opt.step()
        t4 = time.perf_counter()
        if i >= warmup:
            for k, v in zip(keys, [t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0]):
                rec[k].append(v * 1000)
    srt = lambda a: sorted(a)[len(a) // 2]
    return {k: srt(v) for k, v in rec.items()}


def allreduce_sizes(rank, ws, log2_sizes, iters=10):
    out = []
    for e in log2_sizes:
        t = torch.ones(2 ** e)
        for _ in range(2):
            dist.all_reduce(t)
        times = []
        for _ in range(iters):
            dist.barrier()
            t0 = time.perf_counter()
            dist.all_reduce(t)
            times.append((time.perf_counter() - t0) * 1000)
        out.append([t.numel() * 4, sorted(times)[len(times) // 2]])
    return out


# ---------------------------------------------------------------- ZeRO stage 1 and FSDP
def zero1(rank, ws, steps=5):
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.distributed.optim import ZeroRedundancyOptimizer
    X, y = make_data(64, 0)
    lo, hi = rank * 64 // ws, (rank + 1) * 64 // ws

    def state_bytes(optim):
        return sum(v.numel() * v.element_size() for s in optim.state.values() for v in s.values()
                   if torch.is_tensor(v) and v.ndim > 0)

    res = {}
    models = {}
    for name in ("adam", "zero1"):
        m = DDP(make_model(0))
        if name == "adam":
            opt = torch.optim.Adam(m.parameters(), lr=1e-3)
            inner = opt
        else:
            opt = ZeroRedundancyOptimizer(m.parameters(), optimizer_class=torch.optim.Adam, lr=1e-3)
            inner = opt.optim
        for _ in range(steps):
            opt.zero_grad()
            F.cross_entropy(m(X[lo:hi]), y[lo:hi]).backward()
            opt.step()
        res[name + "_state_bytes"] = state_bytes(inner)
        models[name] = flat_params(m)
    res["n_params"] = models["adam"].numel()
    res["param_diff_zero1_vs_adam"] = (models["adam"] - models["zero1"]).abs().max().item()
    return res


def fsdp(rank, ws):
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.device_mesh import init_device_mesh
    import torch.nn as nn
    res = {"default_error": None}
    X, y = make_data(64, 0)
    lo, hi = rank * 64 // ws, (rank + 1) * 64 // ws

    def shard_model(mesh=None):
        m = make_model(0)
        kw = {} if mesh is None else {"mesh": mesh}
        for layer in m:
            if isinstance(layer, nn.Linear):
                fully_shard(layer, **kw)
        fully_shard(m, **kw)
        return m

    try:  # first the call as the documentation shows it: no device given
        m = shard_model()
        m(X[lo:hi]).sum().backward()
        res["default"] = "worked"
    except Exception as e:
        res["default_error"] = (type(e).__name__ + ": " + str(e))[:300]
    mesh = init_device_mesh("cpu", (ws,))      # say explicitly that the shards live on the CPU
    m = shard_model(mesh)
    loss = F.cross_entropy(m(X[lo:hi]), y[lo:hi])
    loss.backward()
    ref = make_model(0)
    F.cross_entropy(ref(X), y).backward()
    diffs = [(p.grad.full_tensor() - q.grad).abs().max().item() for p, q in zip(m.parameters(), ref.parameters())]
    res["grad_max_abs_diff"] = max(diffs)
    res["local_params"] = sum(p.to_local().numel() for p in m.parameters())
    res["total_params"] = sum(q.numel() for q in ref.parameters())
    res["local_shape_first_weight"] = list(next(iter(m.parameters())).to_local().shape)
    return res


# ---------------------------------------------------------------- tensor parallel
COMM = {"fwd_allreduce": 0, "bwd_allreduce": 0, "fwd_bytes": 0, "bwd_bytes": 0}


class CopyToTP(torch.autograd.Function):
    """Megatron's f: identity in the forward pass, all-reduce in the backward pass."""
    @staticmethod
    def forward(ctx, x):
        return x.clone()

    @staticmethod
    def backward(ctx, g):
        g = g.clone().contiguous()
        dist.all_reduce(g)
        COMM["bwd_allreduce"] += 1
        COMM["bwd_bytes"] += g.numel() * g.element_size()
        return g


class ReduceFromTP(torch.autograd.Function):
    """Megatron's g: all-reduce in the forward pass, identity in the backward pass."""
    @staticmethod
    def forward(ctx, x):
        x = x.clone().contiguous()
        dist.all_reduce(x)
        COMM["fwd_allreduce"] += 1
        COMM["fwd_bytes"] += x.numel() * x.element_size()
        return x

    @staticmethod
    def backward(ctx, g):
        return g


def tp_mlp(rank, ws, d=64, h=256, backward_allreduce=True):
    torch.manual_seed(0)
    A, bA = torch.randn(d, h) / d ** 0.5, torch.randn(h) * 0.1       # first matrix: [d, h]
    B, bB = torch.randn(h, d) / h ** 0.5, torch.randn(d) * 0.1       # second matrix: [h, d]
    X = torch.randn(4, 8, d)                                          # [batch, seq, d]
    # unsplit reference
    Xr, Ar, bAr, Br, bBr = [t.clone().requires_grad_() for t in (X, A, bA, B, bB)]
    Yr = torch.nn.functional.gelu(Xr @ Ar + bAr) @ Br + bBr
    Yr.pow(2).mean().backward()
    # split: rank r owns columns [r*h/ws, (r+1)*h/ws) of A and bA, and the same rows of B
    c = h // ws
    sl = slice(rank * c, (rank + 1) * c)
    x = X.clone().requires_grad_()
    a, ba = A[:, sl].clone().requires_grad_(), bA[sl].clone().requires_grad_()
    b, bb = B[sl, :].clone().requires_grad_(), bB.clone().requires_grad_()
    for k in COMM:
        COMM[k] = 0
    x_in = CopyToTP.apply(x) if backward_allreduce else x
    hidden = torch.nn.functional.gelu(x_in @ a + ba)                 # [4, 8, h/ws]: no communication
    y_partial = hidden @ b                                            # [4, 8, d]: a partial sum
    y = ReduceFromTP.apply(y_partial) + bb                            # all-reduce adds the partial sums
    y.pow(2).mean().backward()
    err = lambda u, v: (u - v).abs().max().item()
    return {"forward_diff": err(y, Yr), "input_grad_diff": err(x.grad, Xr.grad),
            "A_shard_grad_diff": err(a.grad, Ar.grad[:, sl]), "B_shard_grad_diff": err(b.grad, Br.grad[sl, :]),
            "bA_shard_grad_diff": err(ba.grad, bAr.grad[sl]), "bB_grad_diff": err(bb.grad, bBr.grad),
            "params_per_rank": a.numel() + ba.numel() + b.numel() + bb.numel(),
            "params_unsplit": A.numel() + bA.numel() + B.numel() + bB.numel(), **COMM}


# ---------------------------------------------------------------- failure playgrounds
def fail_seeds(rank, ws, mode):
    from torch.nn.parallel import DistributedDataParallel as DDP
    X, y = make_data(256, 0)
    Xe, ye = make_data(512, 99)
    seed = 100 + rank if mode.startswith("diff") else 0
    model = make_model(seed)
    if mode == "diff_seed_ddp":
        model = DDP(model)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    per = 256 // ws
    for step in range(50):
        opt.zero_grad()
        lo = rank * per
        F.cross_entropy(model(X[lo:lo + per]), y[lo:lo + per]).backward()
        if mode != "diff_seed_ddp":             # by hand: average the gradients, nothing else
            for p in model.parameters():
                dist.all_reduce(p.grad)
                p.grad /= ws
        opt.step()
    mine = flat_params(model)
    gathered = [torch.zeros_like(mine) for _ in range(ws)]
    dist.all_gather(gathered, mine)
    spread = max((g - gathered[0]).abs().max().item() for g in gathered)
    with torch.no_grad():
        eval_loss = F.cross_entropy(model(Xe), ye).item()
    losses = [torch.zeros(1) for _ in range(ws)]
    dist.all_gather(losses, torch.tensor([eval_loss]))
    return {"param_spread": spread, "eval_loss_per_rank": [round(l.item(), 4) for l in losses]}


def fail_shard(rank, ws, shard, steps=40, per_rank=32, n_train=2048):
    from torch.nn.parallel import DistributedDataParallel as DDP
    X, y = make_data(n_train, 0)
    Xe, ye = make_data(512, 99)
    perm = torch.randperm(n_train, generator=torch.Generator().manual_seed(7))   # same shuffle on every rank
    model = DDP(make_model(0))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    seen, per_step_unique = set(), []
    for s in range(steps):
        start = s * ws * per_rank + rank * per_rank if shard else s * per_rank   # the whole bug is this line
        idx = perm[(start + torch.arange(per_rank)) % n_train]      # wrap around at the end of the data
        opt.zero_grad()
        F.cross_entropy(model(X[idx]), y[idx]).backward()
        opt.step()
        mine = torch.zeros(n_train)
        mine[idx] = 1
        total = mine.clone()
        dist.all_reduce(total)
        per_step_unique.append(int((total > 0).sum().item()))
        seen |= set(torch.nonzero(total).flatten().tolist())
    with torch.no_grad():
        logits = model(Xe)
        loss, acc = F.cross_entropy(logits, ye).item(), (logits.argmax(1) == ye).float().mean().item()
    steps_per_epoch = n_train // (per_rank * ws) if shard else n_train // per_rank
    return {"unique_samples_per_step": per_step_unique[0], "unique_samples_total": len(seen), "eval_loss": loss,
            "eval_acc": acc, "steps_per_epoch": steps_per_epoch}


def fail_deadlock(rank, ws, fixed):
    t0 = time.time()
    loss = torch.tensor([float(rank + 1)])           # pretend: this rank's training loss
    if fixed:
        dist.all_reduce(loss)                         # every rank calls the collective
        loss /= ws
        return {"mean_loss": loss.item(), "seconds": round(time.time() - t0, 1)}
    if rank == 0:                                     # "only rank 0 logs the average loss"
        try:
            dist.all_reduce(loss)
            loss /= ws
        except Exception as e:
            return {"error": (type(e).__name__ + ": " + str(e))[:250], "seconds_stuck": round(time.time() - t0, 1)}
        return {"mean_loss": loss.item()}
    time.sleep(8)                                     # the other ranks carry on with their own work
    return {"skipped_the_collective": True}
'''

WORK = pathlib.Path(tempfile.gettempdir()) / "lab53_helpers"
WORK.mkdir(exist_ok=True)
(WORK / "lab53_helpers.py").write_text(HELPERS)
sys.path.insert(0, str(WORK))
import lab53_helpers as H

print("helper module written to", WORK / "lab53_helpers.py")
model_probe = H.make_model(0)
N_PARAMS = sum(p.numel() for p in model_probe.parameters())
print(f"the lab's MLP: {N_PARAMS:,} parameters = {N_PARAMS * 4 / 1e6:.2f} MB of float32 gradients per step")

# %% [markdown]
# ## 3 · Ring all-reduce, by hand
#
# **All-reduce** means: every worker holds a vector, and when the call returns every worker holds the
# *sum* of all the vectors. The naive way sends everything to one worker, which adds and sends the
# answer back, so that one worker's link carries the whole load. The **ring** way arranges the `N`
# workers in a circle and cuts each vector into `N` chunks. Phase 1, *reduce-scatter*: for `N-1`
# steps every worker sends one chunk to its right neighbour, which adds it to its own copy of that
# chunk; afterwards each worker holds one chunk that is the complete sum. Phase 2, *all-gather*: for
# `N-1` more steps every worker forwards a finished chunk to its right neighbour, which overwrites
# its copy. The cell below does exactly that on plain Python lists, with one number per chunk, and
# counts what each worker sends.

# %%
def ring_allreduce(vectors, verbose=True):
    n = len(vectors)
    data = [list(v) for v in vectors]          # data[worker][chunk]
    sent = [0] * n                             # chunks sent by each worker
    if verbose:
        print("start               ", data)
    for phase in ("reduce-scatter", "all-gather"):
        for s in range(n - 1):
            if phase == "reduce-scatter":      # worker i sends chunk (i - s) mod n to the right, who ADDS it
                msgs = [(i, (i - s) % n, data[i][(i - s) % n]) for i in range(n)]
            else:                              # worker i sends chunk (i + 1 - s) mod n to the right, who OVERWRITES
                msgs = [(i, (i + 1 - s) % n, data[i][(i + 1 - s) % n]) for i in range(n)]
            for i, c, val in msgs:             # all messages of a step happen "at the same time"
                dst = (i + 1) % n
                data[dst][c] = data[dst][c] + val if phase == "reduce-scatter" else val
                sent[i] += 1
            if verbose:
                print(f"{phase:14s} step {s + 1}", data)
    return data, sent


N = 4
vectors = [[i * N + c + 1 for c in range(N)] for i in range(N)]     # worker 0: [1,2,3,4] ... worker 3: [13,14,15,16]
result, sent = ring_allreduce(vectors)
expected = [sum(v[c] for v in vectors) for c in range(N)]
print("\nexpected sum per chunk:", expected)
print("every worker holds it:  ", all(row == expected for row in result))
print(f"chunks sent per worker: {sent}  = 2(N-1) = {2 * (N - 1)} chunks of size S/N")
print(f"in units of S: {sent[0] / N:.2f}  vs formula 2(N-1)/N = {2 * (N - 1) / N:.2f}")
print(f"naive 'send everything to worker 0': worker 0 receives {(N - 1)} S, then sends {(N - 1)} S back -> "
      f"{2 * (N - 1)} S of link time; a ring worker sends {2 * (N - 1) / N:.2f} S and receives {2 * (N - 1) / N:.2f} S at the same time "
      f"-> {2 * (N - 1) / N:.2f} S of link time")

# %%
rows = [(n, 2 * (n - 1) / n) for n in (2, 4, 8, 64, 1024)]
print("  N   2(N-1)/N  (in units of S, per worker)")
for n, f in rows:
    print(f"{n:5d}   {f:.4f}")
save_csv("ring-cost.csv", ["workers_N", "per_worker_traffic_in_units_of_S"], [(n, round(f, 6)) for n, f in rows])

# %% [markdown]
# ## 4 · What a real all-reduce costs on this machine
#
# Now the real thing: `dist.all_reduce` between processes over `gloo`. Time it for messages from 1 KiB
# to 64 MiB (`2^24` float32 numbers = 67,108,864 bytes = 67.1 MB). Small messages are dominated by a fixed *latency* per call; large ones by *bandwidth*.
# **The bandwidth here is localhost sockets between CPU processes, not a GPU link.** We report the
# "bus bandwidth" `2(N-1)/N · bytes / time`, the number NCCL's benchmarks also use.

# %%
LOG2 = list(range(8, 25, 2))      # 256 floats (1 KiB) ... 16 M floats (64 MiB = 67.1 MB)
rows = []
for w in (2, 4):
    res = H.ok_results(H.launch("allreduce_sizes", w, (LOG2,)))
    for nbytes, ms in res[0]:
        bus = 2 * (w - 1) / w * nbytes / (ms / 1000) / 1e9
        rows.append((w, nbytes, round(ms, 4), round(bus, 3)))
print(f"{'procs':>5} {'bytes':>12} {'ms':>10} {'bus GB/s':>9}")
for w, nb, ms, bus in rows:
    print(f"{w:5d} {nb:12,d} {ms:10.3f} {bus:9.2f}")
save_csv("allreduce-size.csv", ["processes", "message_bytes", "median_ms", "bus_bandwidth_GBps"], rows)

# %% [markdown]
# ## 5 · Data parallelism: do the gradients match one process?
#
# `DistributedDataParallel` (DDP) wraps a model so that `loss.backward()` also all-reduces the
# gradients (averaged). The claim to test: 2 or 4 processes, each on its own slice of a batch of 64,
# give the **same gradient** as one process on all 64 examples, because the mean of equal-sized means
# is the overall mean. Check it in float32 and float64, then check that 20 SGD steps end at the same
# weights and that all replicas stay identical to each other.

# %%
rows = []
print(f"{'dtype':8} {'procs':>5} {'max |grad diff|':>16} {'max |grad|':>11} {'weights after 20 steps':>24} {'replica spread':>15}")
for dtype_name in ("float32", "float64"):
    for w in (1, 2, 4):
        r = H.ok_results(H.launch("ddp_equiv", w, (dtype_name,)))[0]
        rows.append((dtype_name, w, r["grad_max_abs_diff"], r["grad_max_abs"], r["param_diff_after_steps"], r["replica_spread"]))
        print(f"{dtype_name:8} {w:5d} {r['grad_max_abs_diff']:16.3e} {r['grad_max_abs']:11.3e} "
              f"{r['param_diff_after_steps']:24.3e} {r['replica_spread']:15.3e}")
save_csv("ddp-equivalence.csv",
         ["dtype", "processes", "grad_max_abs_diff", "grad_max_abs", "weight_max_abs_diff_after_20_steps", "replica_spread"],
         [(a, b, f"{c:.4e}", f"{d:.4e}", f"{e:.4e}", f"{f:.4e}") for a, b, c, d, e, f in rows])

# %% [markdown]
# ## 6 · Step time and the all-reduce share, with 1, 2 and 4 processes
#
# **CPU processes on an Apple-silicon laptop, not GPUs.** Two experiments, each with 1, 2 and 4
# processes, 4 repeats (interleaved), median step of 30 after 5 warm-up steps, and the fastest repeat is reported
# (the one the rest of your machine disturbed least; the load average is saved with every run):
#
# - **strong scaling:** the *global* batch stays 256, so each process gets `256 / N` examples. A
#   perfect system would be `N` times faster.
# - **weak scaling:** each process keeps 64 examples, so the global batch grows with `N`. A perfect
#   system keeps the step time constant and processes `N` times more data per second.
#
# In the *manual* version each step is timed in four parts: forward + backward (**compute**), a
# `barrier` (**wait** for the slowest process), the gradient averaging (**all-reduce**: copy all gradients
# into one flat tensor, `dist.all_reduce`, divide, copy back, timed as one block, so it includes local
# copying; `data/lab-5-3-parallel/reruns/step_breakdown.py` times the lines separately), and the optimizer (**opt**). A third run uses real DDP, which starts all-reduces
# while the backward pass is still running (overlap), and only its total step time is measured.

# %%
GLOBAL, PER_RANK, REPS, WORLDS = 256, 64, 4, (1, 2, 4)
CONFIGS = [(sc, w) for sc in ("strong", "weak", "strong-ddp") for w in WORLDS]
rows = []          # scenario, procs, global, per-rank, repeat, compute, wait, allreduce, opt, step, load average
t_start = time.time()
for rep in range(REPS):                      # repeats are interleaved, so slow drifts of the machine hit every config alike
    for scenario, w in CONFIGS:
        per = PER_RANK if scenario == "weak" else GLOBAL // w
        mode = "ddp" if scenario.endswith("ddp") else "manual"
        load = __import__("os").getloadavg()[0]
        res = H.ok_results(H.launch("step_time", w, (mode, per)))
        m = {k: statistics.mean(r[k] for r in res) for k in res[0]}
        rows.append([scenario, w, per * w, per, rep, m["compute"], m["wait"], m["allreduce"], m["opt"], m["step"], load])
print(f"measured {len(rows)} runs in {time.time() - t_start:.0f} s; "
      f"machine load average (1 min) before the runs: min {min(r[10] for r in rows):.1f}, max {max(r[10] for r in rows):.1f} "
      f"({__import__('os').cpu_count()} logical cores)")

# %%
def best(scenario, w):
    """The repeat with the smallest step time: the run the machine disturbed least."""
    return min((r for r in rows if r[0] == scenario and r[1] == w), key=lambda r: r[9])


def med(scenario, w, col):
    return statistics.median(r[col] for r in rows if r[0] == scenario and r[1] == w)


COLS = {"compute": 5, "wait": 6, "allreduce": 7, "opt": 8, "step": 9}
print("CPU processes on", MACHINE)
print("each line: the fastest of", REPS, "repeats (median of 30 steps inside each repeat); all repeats are in scaling.csv\n")
print(f"{'scenario':11} {'procs':>5} {'global':>6} {'per-rank':>8} {'compute':>8} {'wait':>6} {'allred':>7} {'opt':>6} {'step ms':>8} "
      f"{'allreduce share':>16} {'samples/s':>10} {'median step':>12}")
csv_rows, summary = [], {}
for scenario, w in CONFIGS:
    r = best(scenario, w)
    gb, pr, c, wt, ar, op, st = r[2], r[3], r[5], r[6], r[7], r[8], r[9]
    share = ar / st if scenario != "strong-ddp" else float("nan")
    thr = gb / (st / 1000)
    summary[(scenario, w)] = (st, thr)
    sh = f"{100 * share:15.1f}%" if share == share else f"{'(overlapped)':>16}"
    print(f"{scenario:11} {w:5d} {gb:6d} {pr:8d} {c:8.1f} {wt:6.1f} {ar:7.1f} {op:6.1f} {st:8.1f} {sh} {thr:10.0f} {med(scenario, w, 9):12.1f}")
for r in rows:
    scenario, w, gb, pr, rep, c, wt, ar, op, st, load = r
    share = "" if scenario.endswith("ddp") else f"{ar / st:.4f}"
    csv_rows.append([scenario, w, gb, pr, rep, f"{c:.3f}", f"{wt:.3f}", f"{ar:.3f}", f"{op:.3f}", f"{st:.3f}", share,
                     f"{gb / (st / 1000):.1f}", f"{load:.1f}"])
save_csv("scaling.csv",
         ["scenario", "processes", "global_batch", "per_rank_batch", "repeat", "compute_ms", "wait_ms", "allreduce_ms",
          "opt_ms", "step_ms", "allreduce_share_of_step", "samples_per_s", "machine_load_avg_1min"], csv_rows)

print("\nstrong scaling speed-up (manual) vs 1 process:",
      {w: round(summary[("strong", 1)][0] / summary[("strong", w)][0], 2) for w in WORLDS})
print("strong scaling speed-up (DDP)    vs 1 process:",
      {w: round(summary[("strong-ddp", 1)][0] / summary[("strong-ddp", w)][0], 2) for w in WORLDS})
print("weak scaling throughput vs 1 process (ideal = N):",
      {w: round(summary[("weak", w)][1] / summary[("weak", 1)][1], 2) for w in WORLDS})
print("spread of the step time over repeats (max/min):",
      {f"{sc} N={w}": round(max(r[9] for r in rows if r[0] == sc and r[1] == w) / min(r[9] for r in rows if r[0] == sc and r[1] == w), 2)
       for sc, w in CONFIGS})

# %%
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    bottoms = [0] * len(WORLDS)
    for k, lab in (("compute", "forward+backward"), ("wait", "wait"), ("allreduce", "all-reduce"), ("opt", "optimizer")):
        vals = [best("strong", w)[COLS[k]] for w in WORLDS]
        ax[0].bar([str(w) for w in WORLDS], vals, bottom=bottoms, label=lab)
        bottoms = [b + v for b, v in zip(bottoms, vals)]
    ax[0].set_title("strong scaling, global batch 256\n(CPU processes)")
    ax[0].set_xlabel("processes")
    ax[0].set_ylabel("ms per step")
    ax[0].legend()
    ax[1].plot(WORLDS, [summary[("weak", w)][1] for w in WORLDS], "o-", label="weak (per-process batch 64)")
    ax[1].plot(WORLDS, [summary[("strong", w)][1] for w in WORLDS], "s-", label="strong (global batch 256)")
    ax[1].set_xlabel("processes")
    ax[1].set_ylabel("samples per second")
    ax[1].set_xticks(list(WORLDS))
    ax[1].legend()
    plt.tight_layout()
    plt.show()
except ImportError:
    print("matplotlib not installed: skipping the plot")

# %% [markdown]
# ## 7 · Sharding the optimizer: ZeRO, in arithmetic and for real
#
# **The arithmetic.** In mixed-precision training with Adam every parameter costs 16 bytes (Ch 5.1):
# 2 for the fp16/bf16 weight, 2 for its gradient, and `K = 12` for the optimizer's fp32 master copy
# (4), momentum (4) and variance (4). ZeRO removes the redundancy of keeping all of that on every
# worker: stage 1 shards the `K` part across the `N` workers, stage 2 also the gradients, stage 3
# also the weights. Memory per worker, for `Ψ` parameters:
#
# | Stage | Formula (bytes per worker) |
# | --- | --- |
# | plain data parallel | `(2 + 2 + K) Ψ` |
# | ZeRO-1 | `(2 + 2 + K/N) Ψ` |
# | ZeRO-2 | `(2 + (2 + K)/N) Ψ` |
# | ZeRO-3 | `(2 + 2 + K) Ψ / N` |
#
# (Activations, temporary buffers and fragmentation are not included.)

# %%
def zero_gb(psi, n, k=12):
    return {"plain data parallel": (2 + 2 + k) * psi / 1e9,
            "ZeRO-1": (2 + 2 + k / n) * psi / 1e9,
            "ZeRO-2": (2 + (2 + k) / n) * psi / 1e9,
            "ZeRO-3": (2 + 2 + k) * psi / n / 1e9}


rows = []
for label, psi, n in (("7 B on 8 GPUs", 7e9, 8), ("7.5 B on 64 GPUs (the ZeRO paper's example)", 7.5e9, 64), ("7 B on 1 GPU", 7e9, 1)):
    print(f"\n{label}  (GB = 10^9 bytes; weights + gradients + optimizer state only)")
    for stage, gb in zero_gb(psi, n).items():
        bpp = gb * 1e9 / psi
        print(f"  {stage:20s} {bpp:6.3f} bytes/param  ->  {gb:7.2f} GB per GPU")
        rows.append((label, psi, n, stage, round(bpp, 4), round(gb, 3)))
save_csv("zero-memory.csv", ["case", "parameters", "gpus", "stage", "bytes_per_param", "GB_per_gpu"], rows)

print("\nstep-by-step for 7 B on 8 GPUs:")
psi, n = 7e9, 8
print(f"  plain : 16 B x 7e9 = {16 * psi / 1e9:.0f} GB")
print(f"  ZeRO-1: (2 + 2 + 12/8) = {2 + 2 + 12 / 8} B x 7e9 = {(4 + 12 / 8) * psi / 1e9:.1f} GB")
print(f"  ZeRO-2: (2 + 14/8)     = {2 + 14 / 8} B x 7e9 = {(2 + 14 / 8) * psi / 1e9:.2f} GB")
print(f"  ZeRO-3: 16/8           = {16 / 8} B x 7e9 = {16 / 8 * psi / 1e9:.0f} GB")

# %% [markdown]
# **The real thing.** PyTorch ships ZeRO stage 1 as `ZeroRedundancyOptimizer`: each rank keeps Adam's
# state only for its own slice of the parameters and broadcasts the updated slice afterwards. The
# cell trains the same model with plain Adam and with `ZeroRedundancyOptimizer(Adam)` on 1, 2 and 4
# processes, counts the optimizer-state bytes each rank really holds, and checks both end at the same
# weights.

# %%
rows = []
print(f"{'procs':>5} {'plain Adam state/rank':>22} {'ZeRO-1 state/rank (rank 0 .. last)':>40} {'weights diff':>13}")
for w in (1, 2, 4):
    res = H.ok_results(H.launch("zero1", w))
    adam_b = res[0]["adam_state_bytes"]
    z_b = [r["zero1_state_bytes"] for r in res]
    diff = max(r["param_diff_zero1_vs_adam"] for r in res)
    print(f"{w:5d} {adam_b / 1e6:19.2f} MB {', '.join(f'{b / 1e6:.2f}' for b in z_b):>34} MB {diff:13.2e}")
    for r_i, b in enumerate(z_b):
        rows.append((w, r_i, adam_b, b, f"{diff:.3e}"))
print(f"\nmodel: {res[0]['n_params']:,} parameters; Adam keeps 2 float32 numbers per parameter = {res[0]['n_params'] * 8 / 1e6:.2f} MB")
save_csv("zero1-measured.csv", ["processes", "rank", "plain_adam_state_bytes", "zero1_state_bytes_on_this_rank", "weight_max_abs_diff"], rows)

# %% [markdown]
# ## 8 · FSDP on the CPU
#
# FSDP (fully sharded data parallel) is ZeRO stage 3 in PyTorch: every parameter lives sharded over
# the processes; before a layer runs, an all-gather assembles its full weights, and after use they are
# freed again; gradients are reduce-scattered. The cell uses the current API, `fully_shard`, once as
# the documentation shows it (no device given) and, if that fails on your machine, again with an
# explicit CPU device mesh. It then compares the all-gathered gradients with the single-process
# gradients and reports how many parameters each rank really stores.

# %%
res = H.launch("fsdp", 2)
if all(r["ok"] for r in res):
    r0 = res[0]["result"]
    print("first attempt, default device:", r0.get("default", "FAILED"))
    if r0["default_error"]:
        print("   error on this machine:", r0["default_error"])
    print("second attempt, explicit CPU mesh: worked")
else:
    print("FSDP failed on this PyTorch build:", res[0]["error"])
rows = []
for w in (2, 4):
    res = H.launch("fsdp", w)
    if all(r["ok"] for r in res):
        rs = [r["result"] for r in res]
        local = [r["local_params"] for r in rs]
        print(f"{w} processes: params stored per rank {local} of {rs[0]['total_params']:,}; "
              f"first weight shard shape {rs[0]['local_shape_first_weight']} of [1024, 256]; "
              f"max |gradient - single-process gradient| = {max(r['grad_max_abs_diff'] for r in rs):.2e}")
        rows.append((w, rs[0]["total_params"], max(local), f"{max(r['grad_max_abs_diff'] for r in rs):.3e}"))
    else:
        print(f"{w} processes: FSDP not supported here ->", res[0]["error"])
if rows:
    save_csv("fsdp-check.csv", ["processes", "total_params", "max_params_stored_on_one_rank", "grad_max_abs_diff"], rows)

# %% [markdown]
# ## 9 · Tensor parallelism by hand: one MLP split over two processes
#
# An MLP block computes `Y = GELU(X A) B`. Split `A` by **columns** and `B` by **rows**:
# process `r` owns `A_r` (`[d, h/N]`) and `B_r` (`[h/N, d]`). Each computes `H_r = GELU(X A_r)`
# (every column of `A` makes one column of `H`, so no communication is needed) and `Y_r = H_r B_r`,
# a *partial sum* of `Y`. One all-reduce adds the partial sums. In the backward pass the gradient
# with respect to `X` is also a sum over processes, so there is one more all-reduce. Those two are
# Megatron-LM's `g` and `f` operators; `CopyToTP` and `ReduceFromTP` in the helper module write them
# as `autograd.Function`s. Check everything against the unsplit layer, then break the backward
# all-reduce on purpose.

# %%
rows = []
for w in (2, 4):
    res = H.ok_results(H.launch("tp_mlp", w))
    r = res[0]
    worst = {k: max(x[k] for x in res) for k in r if k.endswith("_diff")}
    print(f"{w}-way split: parameters per rank {r['params_per_rank']:,} of {r['params_unsplit']:,}; "
          f"all-reduces: forward {r['fwd_allreduce']} ({r['fwd_bytes']:,} bytes), backward {r['bwd_allreduce']} ({r['bwd_bytes']:,} bytes)")
    for k, v in worst.items():
        print(f"    max |split - unsplit| {k:22s} {v:.2e}")
    rows.append((w, r["params_per_rank"], r["params_unsplit"], r["fwd_allreduce"], r["bwd_allreduce"], r["fwd_bytes"],
                 f"{max(worst.values()):.3e}"))
res = H.ok_results(H.launch("tp_mlp", 2, (64, 256, False)))
print("\nbackward all-reduce removed (2-way):", {k: f"{max(x[k] for x in res):.2e}" for k in ("forward_diff", "input_grad_diff", "A_shard_grad_diff")})
save_csv("tensor-parallel-check.csv",
         ["ways", "params_per_rank", "params_unsplit", "forward_allreduces", "backward_allreduces", "bytes_per_forward_allreduce",
          "worst_max_abs_diff"], rows)

# %% [markdown]
# ## 10 · Pipeline parallelism: the bubble
#
# Pipeline parallelism cuts the model into `p` consecutive *stages* on `p` workers, and cuts each batch
# into `m` *micro-batches* that flow through like items on a conveyor belt. At the start the last
# stages have nothing to do, and at the end the first stages are finished: that idle time is the
# **bubble**. The cell draws the forward schedule of a GPipe-style pipeline on a grid (rows = stages,
# columns = time slots, digits = which micro-batch is being processed, `.` = idle) and counts the idle
# slots, then compares with the formula `(p-1) / (m+p-1)`. (This is a schedule simulation: no processes
# are involved, and nothing about its timing is measured.)

# %%
def gpipe_grid(p, m):
    T = m + p - 1
    grid = [["."] * T for _ in range(p)]
    for s in range(p):
        for j in range(m):
            grid[s][s + j] = str(j % 10)
    idle = sum(row.count(".") for row in grid)
    return grid, idle / (p * T)


grid, frac = gpipe_grid(4, 4)
print("4 stages, 4 micro-batches (forward pass only):")
for s, row in enumerate(grid):
    print(f"  stage {s}: {' '.join(row)}")
print(f"  idle fraction counted: {frac:.4f}; formula (p-1)/(m+p-1) = {3 / 7:.4f}\n")
rows = []
print(f"{'stages p':>8} {'micro-batches m':>16} {'bubble (counted)':>17} {'(p-1)/(m+p-1)':>14}")
for p in (2, 4, 8):
    for m in (1, 4, 8, 16, 32, 64):
        _, f = gpipe_grid(p, m)
        formula = (p - 1) / (m + p - 1)
        assert abs(f - formula) < 1e-12
        rows.append((p, m, round(f, 6), round(formula, 6)))
        print(f"{p:8d} {m:16d} {f:17.4f} {formula:14.4f}")
save_csv("pipeline-bubble.csv", ["stages_p", "micro_batches_m", "idle_fraction_counted", "formula_p_minus_1_over_m_plus_p_minus_1"], rows)

# %% [markdown]
# ## 11 · Checkpoint
#
# Compare with your own run (the numbers that depend on your machine are the times; the differences
# and the memory counts should agree to the order of magnitude shown in Lab 5.3's page).

# %%
ddp = [r for r in csv.DictReader(open(out_dir() / "ddp-equivalence.csv"))]
print("DDP vs one process on the full batch (max abs gradient difference):")
for r in ddp:
    print(f"  {r['dtype']:8s} {r['processes']} process(es): {r['grad_max_abs_diff']}")
print("ring all-reduce: every worker sent", sent[0], "chunks = 2(N-1) for N =", N)
print("ZeRO-1/2/3 for 7 B on 8 GPUs (GB per GPU):", [round(v, 2) for k, v in zero_gb(7e9, 8).items() if k != "plain data parallel"])
print("pipeline bubble, p = 4: m = 4 ->", round(3 / 7, 4), "; m = 16 ->", round(3 / 19, 4))

# %% [markdown]
# ## 12 · Explore
#
# Change one knob at a time and write one sentence on what changed and why.
#
# | Knob | Try | Question |
# | --- | --- | --- |
# | message size | in section 4 add `2**26` floats (256 MB) | Does the bus bandwidth keep rising, flatten, or fall once the message no longer fits in the CPU cache? |
# | model size | in `helpers.make_model` set `HIDDEN = 256`, then `2048`, and rerun section 6 | When does the all-reduce share grow, and when does it vanish? What does that say about small models on many GPUs? |
# | batch size | strong scaling with a global batch of `64` and of `1024` | Why does a small per-process batch hurt scaling? |
# | processes | rerun section 6 with 8 processes | The M1 has 4 fast and 4 slow cores: what happens to compute time per process once the slow cores are used? |
# | ZeRO | add `torch.optim.SGD` (no state) to section 7 | How many bytes of optimizer state remain, and what does that tell you about why Adam's `K = 12` matters? |
# | tensor parallelism | try a 4-way split with `h = 250` | What error do you get, and which rule of the split does it break? |
# | pipeline | add the backward pass to the grid (assume it takes twice as long as the forward) | Does the bubble fraction change? What does the *memory* of the micro-batches waiting for their backward pass cost? |

# %%
# your experiments here

# %% [markdown]
# ## 13 · Failure playground
#
# Three distributed-training bugs. For each: run it, read the symptom, find the cause, fix it. Hints
# are in Review 5.3; answers are not. Every launch has a hard timeout, so the notebook cannot hang.

# %% [markdown]
# ### 13a · The replicas that never agree
#
# A colleague writes the all-reduce by hand (average the gradients, step) and builds the model on
# each rank with `seed = 100 + rank`, "so the ranks are independent".

# %%
rows = []
for mode in ("diff_seed_manual", "same_seed_manual", "diff_seed_ddp"):
    res = H.ok_results(H.launch("fail_seeds", 2, (mode,)))
    r = res[0]
    print(f"13a {mode:18s} spread of weights between rank 0 and 1 after 50 steps = {r['param_spread']:.3e}; "
          f"held-out loss per rank = {r['eval_loss_per_rank']}")
    rows.append((mode, f"{r['param_spread']:.4e}", r["eval_loss_per_rank"][0], r["eval_loss_per_rank"][1]))
save_csv("failure-seeds.csv", ["mode", "weight_spread_between_ranks", "eval_loss_rank0", "eval_loss_rank1"], rows)

# %% [markdown]
# Symptom: the ranks hold different weights at the end and report different held-out losses, although
# every step averaged the gradients correctly. How far apart were the weights before the first step
# (rebuild the two models and measure)? Why does averaging gradients not bring the replicas
# together? Compare the losses with the chance loss `ln 10 = 2.3026` before you call any rank good. Why does the third line (real DDP, same different seeds) come out different from the first?
# (Hint: look at what DDP does when you wrap the model.)

# %% [markdown]
# ### 13b · Every rank sees the same batch
#
# A colleague gives every rank the same shuffle and forgets to offset by the rank (`start = step * per_rank`
# instead of `step * world * per_rank + rank * per_rank`).

# %%
rows = []
for shard in (False, True):
    res = H.ok_results(H.launch("fail_shard", 4, (shard,)))
    r = res[0]
    label = "sharded" if shard else "NOT sharded"
    print(f"13b {label:12s} unique examples per step = {r['unique_samples_per_step']:3d}; unique examples in 40 steps = "
          f"{r['unique_samples_total']:4d}; steps per epoch = {r['steps_per_epoch']:3d}; held-out loss {r['eval_loss']:.4f}, accuracy {100 * r['eval_acc']:.1f}%")
    rows.append((label, r["unique_samples_per_step"], r["unique_samples_total"], r["steps_per_epoch"], round(r["eval_loss"], 4), round(r["eval_acc"], 4)))
save_csv("failure-shard.csv", ["data", "unique_examples_per_step", "unique_examples_in_40_steps", "steps_per_epoch", "eval_loss", "eval_acc"], rows)

# %% [markdown]
# Symptom: 4 processes, no error, same step time as the sharded run, but the model learned less. How many
# distinct examples did 4 processes see per step, versus what you paid for? What does an "epoch" mean
# in the unsharded case, and how much work is repeated?

# %% [markdown]
# ### 13c · A collective that only some ranks call
#
# A colleague logs the average loss with `if rank == 0: dist.all_reduce(loss)`. The process group has a
# 5-second timeout here (in real jobs the default is much longer, and a stuck job can burn GPU-hours).

# %%
t0 = time.time()
res = H.launch("fail_deadlock", 2, (False,), collective_timeout=5, hard_timeout=60)
print(f"13c wall time {time.time() - t0:.1f} s")
for r_i, r in enumerate(res):
    print(f"   rank {r_i}:", r["result"] if r["ok"] else r["error"])

# %% [markdown]
# Symptom: nothing happens for a while, then an error mentions a timeout. Which rank was waiting, and for
# whom? Why did no other rank report anything? Fix it, then run the cell below.

# %%
res = H.launch("fail_deadlock", 2, (True,), collective_timeout=5, hard_timeout=60)
for r_i, r in enumerate(res):
    print(f"13c fixed, rank {r_i}:", r["result"] if r["ok"] else r["error"])

# %%
print(
    "Versions tested:",
    f"Python {platform.python_version()},",
    f"PyTorch {torch.__version__},",
    end=" ",
)
try:
    import matplotlib
    print(f"matplotlib {matplotlib.__version__},", end=" ")
except ImportError:
    pass
print(f"{platform.system()} {platform.machine()} (gloo, {__import__('os').cpu_count()} logical cores, CPU processes, launcher: torch.multiprocessing.start_processes with spawn)")
