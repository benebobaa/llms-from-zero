# Lab 5.3 · Many GPUs

**Goal:** run real distributed-training code as several CPU processes on your laptop: do a ring all-reduce by hand, check that data-parallel gradients equal a single process on the whole batch, measure step time and the all-reduce share with 1, 2 and 4 processes, shard the optimizer state (ZeRO-1) and the model (FSDP), split an MLP across two processes by hand (tensor parallelism), count the pipeline bubble, and break distributed training three ways.

**Time:** about 3 hours. **Runs on:** any laptop with 4 or more CPU cores, no GPU needed (macOS, Linux, Colab, Kaggle). Every worker is a **CPU process using the `gloo` backend**: the communication is real, but it is not NVLink or InfiniBand and the timings say nothing about GPU clusters. Tensor parallelism is run for correctness only; pipeline parallelism is a counted schedule. On a laptop, run it with `uv run --with torch --with matplotlib jupyter lab`.

**Versions tested:** Python 3.12.10, PyTorch 2.15.0, matplotlib 3.11.2 on Apple M1 (macOS arm64, 8 logical cores), `gloo` backend, workers started with `torch.multiprocessing.start_processes(start_method="spawn")` from inside the notebook (not `torchrun`). Executed headless on 2026-11-30.

{{diagram lab-5-3-01.jsx | What you will build}}

{{notebook notebooks/lab-5-3-parallel.ipynb | Lab 5.3 · Many GPUs}}

## Steps

The notebook walks through each step with code you run and change. In outline:

1. **Predict first.** Write down how far DDP's gradient will be from the single-process one, how many numbers each worker sends in a 4-worker ring all-reduce, the speed-up you expect with 4 processes, ZeRO's memory for a 7 B model on 8 GPUs, and the pipeline bubble for 4 stages.
2. **A helper module.** One cell writes the worker functions to a file so that spawned processes can import them (a notebook cell cannot be pickled to a child). Read it: each function is a few lines. Every worker uses one CPU thread.
3. **Ring all-reduce by hand.** Plain Python lists, 4 workers, the exact table of the chapter; count what each worker sends. Save `ring-cost.csv`.
4. **A real all-reduce.** Time `dist.all_reduce` for 1 KiB to 64 MiB (`2^24` float32 numbers, 67.1 MB) between 2 and 4 processes; save `allreduce-size.csv`.
5. **DDP against one process.** Compare gradients (float32 and float64), 20 SGD steps, and the spread between replicas; save `ddp-equivalence.csv`.
6. **Step time, 1, 2 and 4 processes.** Strong scaling (global batch 256), weak scaling (64 per process) and real DDP, with the step split into compute, wait, all-reduce and optimizer (the all-reduce block includes copying the gradients in and out of one flat tensor); 4 interleaved repeats; save `scaling.csv` (with the machine load average of every run).
7. **ZeRO.** The memory arithmetic for stages 1 to 3 (7 B on 8 GPUs, and the ZeRO paper's example), then `ZeroRedundancyOptimizer` on real processes; save `zero-memory.csv`, `zero1-measured.csv`.
8. **FSDP on the CPU.** `fully_shard`, first with defaults (which fails on a Mac: read the error), then with an explicit CPU device mesh; compare gradients and count parameters per rank; save `fsdp-check.csv`.
9. **Tensor parallelism.** A 2-way (and 4-way) column-then-row split of an MLP with Megatron's two operators as `autograd.Function`s; check output and every gradient against the unsplit layer, then remove the backward all-reduce; save `tensor-parallel-check.csv`.
10. **Pipeline bubble.** Draw the schedule grid for 4 stages and 4 micro-batches, count idle slots for 18 combinations and compare with `(p-1)/(m+p-1)`; save `pipeline-bubble.csv`.
11. **Checkpoint, Explore, Failure playground** (below), then a last cell that prints the versions that ran.

## Checkpoint

The notebook prints these lines (the last digit may differ across PyTorch versions; times depend on your machine and its load).

The ring and the real thing:

```text
chunks sent per worker: [6, 6, 6, 6]  = 2(N-1) = 6 chunks of size S/N
in units of S: 1.50  vs formula 2(N-1)/N = 1.50
```

DDP against one process on the full batch (largest absolute gradient difference):

```text
float32  2 process(es): 5.5879e-09
float32  4 process(es): 7.4506e-09
float64  2 process(es): 1.0408e-17
float64  4 process(es): 1.0408e-17
```

Step times, CPU processes on an Apple M1 (the fastest of 4 repeats; these are not GPU numbers):

```text
scenario    procs global per-rank  compute   wait  allred    opt  step ms  allreduce share  samples/s
strong          1    256      256      5.7    0.0     0.0    4.4     10.0             0.0%      25615
strong          2    256      128      4.2    3.0     8.5    8.6     24.1            35.5%      10642
strong          4    256       64     10.9    0.6    19.3   15.1     46.2            41.8%       5543
weak            2    128       64      3.3    2.7     8.5    7.8     22.5            37.9%       5697
strong-ddp      4    256       64     25.1    0.0     0.0   15.2     40.2     (overlapped)       6374
```

Memory per GPU for a 7 B model on 8 GPUs, and the optimizer state really held by each process:

```text
plain data parallel  16.000 bytes/param  ->   112.00 GB per GPU
ZeRO-1                5.500 bytes/param  ->    38.50 GB per GPU
ZeRO-2                3.750 bytes/param  ->    26.25 GB per GPU
ZeRO-3                2.000 bytes/param  ->    14.00 GB per GPU
    4               18.98 MB             8.39, 8.39, 2.10, 0.11 MB      0.00e+00
```

FSDP, tensor parallelism and the pipeline:

```text
first attempt, default device: FAILED
   error on this machine: AttributeError: module 'torch.mps' has no attribute 'is_initialized'
2 processes: params stored per rank [1186309, 1186309] of 2,372,618; ... max |gradient - single-process gradient| = 5.59e-09
2-way split: parameters per rank 16,576 of 33,088; all-reduces: forward 1 (8,192 bytes), backward 1 (8,192 bytes)
    max |split - unsplit| forward_diff           1.19e-06
backward all-reduce removed (2-way): {'forward_diff': '1.19e-06', 'input_grad_diff': '1.89e-03', ...}
  idle fraction counted: 0.4286; formula (p-1)/(m+p-1) = 0.4286
```

You are done with the build part when:

- the ring ends with `[28, 32, 36, 40]` on every worker and `6` chunks sent per worker;
- DDP's gradients differ from the single process by rounding noise only (about `1e-8` in float32, `1e-17` in float64) and the replicas are identical;
- you can explain, with your own step-time table, why 4 processes are *slower* than one for this model (the all-reduce block is as large as the compute it saves, and on a shared laptop the processes also slow each other down: look at how the optimizer time grows);
- the ZeRO table and the tensor-parallel and pipeline checks agree with the lines above. On Linux the FSDP default call may work without the error; if it does, say so in your notes.

## Explore

The notebook's Explore table has seven knobs: the all-reduce message size (up to 256 MB), the model width (`HIDDEN` 256 and 2048), the global batch (64 and 1024), 8 processes on a machine with 4 fast and 4 slow cores, an optimizer without state (SGD) for the ZeRO count, a 4-way tensor split with `h = 250`, and the backward pass in the pipeline grid. For each, write one sentence: *what changed, and why*. Two connect forward: why a fast wire moves the break-even point (Vol 7's multi-GPU serving), and why Adam's `K = 12` bytes matter so much (Ch 5.1).

## Failure playground

| | Break | Symptom you will see | What you are learning |
| --- | --- | --- | --- |
| 13a | model built on each rank with `seed = 100 + rank`, gradients averaged by hand | after 50 steps the weights differ between ranks by `1.248e-01`, the gap they started with (it is `1.2482e-01` before step 0 too), and the held-out losses are `2.3254` and `2.3114`; with the same seed or with DDP the spread is `0` and the losses `2.2896` and `2.2911`. All of these are close to the chance loss `ln 10 = 2.3026`: 50 steps on 256 examples is short, so read the spread, not the loss | averaging gradients keeps replicas in step but never pulls them together (identical gradients cannot change the gap); DDP hides this bug by broadcasting rank 0's weights at wrap time |
| 13b | every rank reads the same indices (no rank offset in the data loader) | no error; `32` distinct examples per step instead of `128`, `1,280` seen in 40 steps instead of `2,048`, held-out loss `1.9926` against `1.4860` | data parallelism's gain comes from different data per rank; an "epoch" per rank is then `64` steps instead of `16`, with all the work repeated |
| 13c | `if rank == 0: dist.all_reduce(loss)` | rank 0 waits `5.0` s and raises `Timed out waiting 5000ms for recv operation to complete`; rank 1 reports nothing | a collective needs every rank; a stuck job fails only because a timeout was set; put the call outside the `if` |

Diagnose each one in writing before you fix it: the symptom, the cause, the evidence that convinced you, the fix. Review 5.3 has hints. The printed numbers of 13a and 13c and of the tensor-parallel checks are saved again in `data/lab-5-3-parallel/reruns/printed_outputs-output.txt`.
