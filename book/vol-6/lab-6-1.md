# Lab 6.1 · Write the Generation Loop and Measure the KV Cache

**Goal:** write the text-generation loop by hand for a real open model, with and without a KV cache; measure time per token against position, time to first token against prompt length, decode speed against the memory-bandwidth ceiling, and the cache's bytes against the formula; then break the loop three ways.

**Time:** about 3 hours. **Runs on:** an NVIDIA GPU with at least 8 GB (a free Kaggle or Colab T4, or any card). Without a GPU every cell still runs on the CPU with the 0.5 B sibling of the model, float32 and much smaller sizes, so you can read the code and the printed tables; the bandwidth and launch-overhead measurements are a GPU story. The first run downloads about 3 GB of weights from Hugging Face, no login needed.

**Versions tested:** the book's numbers come from the `ai` machine: NVIDIA GeForce RTX 3060 12 GB (compute capability 8.6, driver 580.178.04), Python 3.12.3, PyTorch 2.15.0+cu132 (CUDA runtime 13.2), transformers 5.24.1, Linux, model `Qwen/Qwen2.5-1.5B-Instruct` at revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` in float16, executed headless on 2026-11-30. The CPU path (GPU-only cells skipped, `Qwen/Qwen2.5-0.5B-Instruct` at `7ae557604adf67be50417f59c2c2f167def9a775`, float32) was also executed on an Apple M1 laptop, Python 3.12.10, PyTorch 2.15.0, transformers 5.24.1. Not run here: a T4, so no T4 numbers appear in this book. The CUDA-graph cell needs the static-cache layout of transformers 5.x; with an older version it prints "graph decode skipped" and the rest runs.

{{diagram lab-6-1-01.jsx | What you will build}}

{{notebook notebooks/lab-6-1-kvcache.ipynb | Lab 6.1 · The generation loop and the KV cache}}

## Steps

The notebook walks through each step with code you run and change. In outline:

1. **Predict first.** Before running anything, write down the decode ceiling in tokens per second, the number of positions each loop processes, the cache bytes per token, how the first token of a 4,096-token prompt compares with a later one, and whether decode gets slower with the context.
2. **Load the model and read its shape.** Layers, query and key-value heads, head size, parameters and weight bytes, all from the configuration and the loaded model; then the cache formula as a function.
3. **Build the loop by hand.** Take the last hidden vector yourself and multiply it by the output matrix (`model.lm_head`) instead of scoring every position. Write loop A (the whole sequence every step) and loop B (one prefill step, then one token per step with the cache and explicit position ids). Check they write identical tokens.
4. **Measure**, each step saving a CSV in `data/lab-6-1-kvcache/`:
   - **a.** time per token against position, with and without the cache (`time-per-token.csv`);
   - **b.** time to first token against prompt length, from 1 to 16,384 tokens, next to the compute floor and the weight-read floor (`ttft.csv`);
   - **c.** decode per token against context, three ways: the Python loop, the GPU's busy time from the profiler, and a CUDA-graph replay; next to the ceiling `(model bytes + cache bytes) / bandwidth` (`decode-vs-context.csv`, `decode-kernels.csv`);
   - **d.** the cache's bytes from `torch.cuda.memory_allocated()` against the formula, and the bytes each decode step adds (`kv-bytes.csv`).
5. **Check** your Predict answers against the printed numbers.

## Checkpoint

On the RTX 3060 the notebook printed these lines (yours differ in the timings; the bytes and the shapes of the curves must match; the issue time is measured with the profiler recording, which slows Python down):

```text
layers 28 | query heads 12 | key/value heads 2 | head_dim 128 | d_model 1536 | vocab 151,936
parameters 1,543,714,304 (1.544 B) | of which embedding matrix 233,373,696
weights in memory 3,087,428,608 bytes = 3.087 GB = 2.875 GiB
KV cache per token: 28,672 bytes = 28.00 KiB (if every query head had its own key/value: 172,032 bytes, 6x more)
identical tokens: True (24 new tokens)
positions processed, no cache : 147,200
positions processed, cache    : 543  (271x fewer)
total time for 512 tokens: no cache 24.98 s | cache 10.28 s | cache is 2.4x faster overall
decode only (steps 1..): median cache step 20.00 ms = 50.0 tokens/s
weight read floor: 9.18 ms -> ceiling 108.9 tokens/s at 336.2 GB/s
L =   4096  TTFT    607.49 ms  prefill    6742.5 tok/s  compute floor 458.337  weight-read floor 9.183
context   4096 | eager  21.71 ms/token =  46.1 tok/s | ceiling 9.53 ms = 104.9 tok/s | eager is 43.9 % of it
context     16 | graph  11.68 ms/token =  85.6 tok/s (same tokens as eager: True) | 78.6 % of the ceiling
context     16 | 1170 kernels | GPU busy  11.71 ms | Python issue  18.18 ms
    1    4096    117,440,512    117,440,512  1.0000        704,643,072
bytes added per decode step: [28672, 28672, 28672, 28672, 28672, 28672] | formula for one token: 28672
```

You are done with the build part when:

- the two loops write identical tokens and you can say why the cache is safe (which numbers never change);
- measured cache bytes equal the formula exactly, for every batch and length you try;
- the uncached step rises with the position and the cached one does not, and you can say what sets the 20 ms floor you see at short contexts on your machine;
- your TTFT curve is flat for short prompts and then rises in proportion to the prompt, and your longest prefill lands near the compute floor you computed;
- the loop's decode speed is a fraction of the ceiling, and the profiler's numbers (kernel count, GPU busy time, issue time) tell you which fraction is the GPU's and which is Python's.

## Explore

The notebook's Explore table has six knobs: the prompt length and number of new tokens, the number format (`float32`), the batch size in the decode step, the number of key-value heads in the formula, longer prompts in the TTFT sweep, and the prompt text itself. For each, write one sentence: *what changed, and why*. Two of the answers connect straight to Ch 6.2: what happens to tokens per second when the weights are read once for many sequences, and which part of the step grows with the batch.

## Failure playground

| | Break | Symptom you will see | What you are learning |
| --- | --- | --- | --- |
| 7a | each decode step is given a copy of the cache | 12 different tokens in 40 and a tail that repeats `heavedaved…`, instead of 30 different tokens | what the model sees when the cache is not kept, and how to prove it with the cache length |
| 7b | position ids restart at 0 for the generated tokens | no error; the first generated token is right, the second differs, only 2 of 60 tokens equal the correct run | why a cached key carries its position, and how a bug can be fluent |
| 7c | a batch of sequences, and a prompt scored at every position | `OutOfMemoryError`, from the cache at 78 sequences of 4,096 tokens (74 fit) and from a score table at 32,768 tokens (16,384 fits) | predicting a memory limit from the formula before running, and finding the second consumer |

Diagnose each one in writing before you fix it: the symptom, the cause, the evidence that convinced you, the fix. Review 6.1 has hints.
