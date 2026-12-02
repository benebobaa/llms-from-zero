# Review 5.3 · Many GPUs

Answer in writing, in your own words. Hints are below each question; answers are in the Instructor Companion, not here. Questions marked **(lab)** need your Lab 5.3 notebook.

## Questions

**1. Concept.** Data parallelism splits the batch over `N` workers and averages their gradients. Explain in three or four sentences why the averaged gradient equals the gradient of the whole batch, which assumption about the slices you need, and why data parallelism alone does not let a bigger model fit.

> Hint: write the whole-batch gradient as an average over examples, then group the examples by worker. What happens to the formula if the slices have different sizes? Then count the bytes per parameter each worker still stores (Ch 5.1).

**2. Trace.** Four workers hold `[1, 2, 3, 4]`, `[5, 6, 7, 8]`, `[9, 10, 11, 12]` and `[13, 14, 15, 16]`. Run the first reduce-scatter step of a ring all-reduce by hand: which chunk does each worker send, to whom, and what does each worker's vector look like afterwards? Then say how many chunks each worker will have sent when the whole all-reduce is finished, and what fraction of one full vector that is.

> Hint: in step `s` of the reduce-scatter, worker `i` sends chunk `(i - s) mod N` to worker `i + 1`, which adds it to its own copy. The total is `2(N-1)` chunks of size `S/N`.

**3. Read this diagram.** In the ZeRO diagram (`ch-5-3-04`), find the 7 B-on-8-GPUs bars. Which segment shrinks between plain data parallelism and ZeRO-1, which between ZeRO-1 and ZeRO-2, and which between ZeRO-2 and ZeRO-3? Does any bar get under the "12 GB" line? How many GPUs would ZeRO-3 need for the 112 GB to drop below 12 GB, before any activations are added? Say what the diagram leaves out.

> Hint: read the footnote under the diagram. Each stage divides one more kind of state by `N = 8`; the three kinds are weights (2 B/param), gradients (2 B/param) and optimizer state (12 B/param).

**4. Trace.** A 13-billion-parameter model is trained with Adam in mixed precision (16 bytes per parameter) on 16 GPUs. Compute, with your working shown, the memory per GPU for weights, gradients and optimizer state under plain data parallelism, ZeRO-1, ZeRO-2 and ZeRO-3. Which of the four fits an 80 GB GPU before activations?

> Hint: use the formulas `(2+2+K)Ψ`, `(2+2+K/N)Ψ`, `(2+(2+K)/N)Ψ`, `(2+2+K)Ψ/N` with `K = 12`, `Ψ = 13 × 10^9`, `N = 16`.

**5. Trace.** A tensor-parallel MLP has `d = 1024` and `h = 4096`, split over 4 workers, with input `[batch, seq, d] = [8, 512, 1024]`. Give the shape of `A_r`, `H_r`, `B_r` and `Y_r` on one worker, and the size in bytes of the tensor that one forward all-reduce moves (float32).

> Hint: `A` is `[d, h]` and is cut by columns, `B` is `[h, d]` and is cut by rows. The all-reduce is over the partial results `Y_r`, whose shape does not depend on how many workers there are.

**6. Debug (lab).** In failure playground 13a the replicas end with different weights although every step averaged the gradients correctly, and the held-out loss differs between ranks. Explain why averaging gradients cannot bring different replicas together. Then explain why the third case (real DDP, the same different seeds) comes out identical, and what that implies for a hand-written training loop.

> Hint: compare the update `w ← w − lr · g` on two ranks that use the same `g` but start at different `w`. What does the difference between the weights do over time (compare the spread before the first step with the spread after 50)? Read what DDP does at the moment you wrap a model. Compare the held-out losses with the chance loss `ln 10 = 2.3026` before you say who "converged".

**7. Debug (lab).** In 13b four processes ran without an error, yet the model learned less than the sharded run after the same number of steps. Compute how many distinct examples the four processes processed per step, how many they should have, and what "one epoch" means for each rank in the unsharded case. Name the single line of the data loader that must contain the rank.

> Hint: the number of distinct examples per step is printed by the notebook. Ask what four ranks that read identical indices do: how many gradients are different? Where does `rank` enter the index in the fixed version?

**8. Design.** You must train a 30 B-parameter model on a cluster of servers with 8 GPUs each, with NVLink inside a server and a slower network between servers. Propose how to place tensor, pipeline and data parallelism (and sharding), and justify each placement from how often and how much each strategy communicates. Then say what you would measure first to see whether the plan works.

> Hint: use the table in part 6 of the chapter. Which strategy sends inside every layer? Which sends once per step and can overlap with the backward pass? Remember the pipeline bubble `(p-1)/(m+p-1)` when you choose the number of stages and micro-batches, and the `wait` column of the lab as a model of stragglers.

## Checkable lab outputs

Compare these with your notebook before you move on (times depend on your machine; the rest should match closely):

- ring all-reduce, 4 workers (`[1,2,3,4]` ... `[13,14,15,16]`): every worker ends with `[28, 32, 36, 40]` and has sent `6` chunks, `1.50 S`
- DDP against one process on a batch of 64, largest gradient difference: float32 `5.59e-09` (2 processes) and `7.45e-09` (4); float64 `1.04e-17` (both); replica spread `0`; the largest gradient entry is `5.50e-02`
- step time (CPU processes on an Apple M1, global batch 256, fastest of 4 repeats): 1 process `10.0 ms`; 2 processes `24.1 ms` with the all-reduce block `35.5 %` of the step; 4 processes `46.2 ms`, `41.8 %` (the block includes copying the gradients; the collective alone is about two thirds to three quarters of it). Your times will differ with your machine and its load; the *pattern* (all-reduce share rising, no speed-up for this small model) should not
- 7 B on 8 GPUs, GB per GPU: plain `112`, ZeRO-1 `38.5`, ZeRO-2 `26.25`, ZeRO-3 `14`; the ZeRO paper's 7.5 B on 64 GPUs example: `120`, `31.41`, `16.64`, `1.88`
- `ZeroRedundancyOptimizer`: plain Adam state `18.98 MB`; with 4 processes `8.39, 8.39, 2.10, 0.11 MB` per rank; weights equal plain Adam's (difference `0`)
- FSDP on the CPU: parameters per rank `1,186,309` of `2,372,618` (2 processes); gradient difference `5.59e-09`
- tensor-parallel MLP, 2-way: output difference `1.19e-06`, input-gradient difference `1.40e-09`, one forward and one backward all-reduce of `8,192` bytes; with the backward all-reduce removed the input gradient is off by `1.89e-03`
- pipeline bubble: `p = 4`: `m = 4` gives `0.4286` (`3/7`), `m = 16` gives `0.1579` (`3/19`)
- 13a: weight spread between ranks `1.248e-01` with different seeds and a hand-written loop (the same as before step 0), `0` with the same seed, `0` with DDP
- 13b: distinct examples per step `32` unsharded and `128` sharded; held-out loss after 40 steps `1.9926` and `1.4860`
- 13c: rank 0 raises `Timed out waiting 5000ms for recv operation to complete` after `5.0` s; with every rank calling the collective the mean loss is `1.5`
