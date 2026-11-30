# Lab 6.2 · Batch Decode Steps, Build a Paged Cache, and Measure a Serving Engine

**Goal:** batch decode steps by hand and measure what a larger batch does to step time; see static batching waste slots; build a paged KV cache (blocks, page table, sharing, copy on write) and check it against ordinary attention; then serve the same model with vLLM, measure throughput and per-request latency for 1 to 64 concurrent users, and break the server three ways.

**Time:** about 3 hours. **Runs on:** an NVIDIA GPU with at least 12 GB for the numbers in the book (the RTX 3060 12 GB); a free 16 GB Kaggle or Colab T4 should also run it because the memory settings are fractions of the card, but this book did not run a T4. The paging build (section 5) runs on any machine. The notebook starts vLLM as a child process bound to `127.0.0.1` and stops it again; it needs about 3 GB of free disk for the weights and several GB for vLLM and its PyTorch.

**Versions tested:** the book's numbers come from the `ai` machine: NVIDIA GeForce RTX 3060 12 GB (compute capability 8.6, driver 580.178.04), Python 3.12.3, **vLLM 0.34.0** with the PyTorch it pins, 2.14.0+cu130 (CUDA runtime 13.0), transformers 5.22.2, httpx 0.29.0, Linux, model `Qwen/Qwen2.5-1.5B-Instruct` at revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` in float16, executed headless on 2026-11-30 inside one `uv` virtual environment (`uv venv --python 3.12`, then `uv pip install vllm nbconvert ipykernel`). Lab 6.1 ran with PyTorch 2.15.0+cu132 and transformers 5.24.1 in another environment, so tiny differences between the two labs' hand loops are possible. Not run here: a T4, and vLLM on any other version; vLLM's defaults (block size, token budget, extensible KV cache) change between versions, and the notebook prints what your version chose.

{{diagram lab-6-2-01.jsx | What you will build}}

{{notebook notebooks/lab-6-2-batching.ipynb | Lab 6.2 · Batching, scheduling and PagedAttention}}

## Steps

The notebook walks through each step with code you run and change. In outline:

1. **Predict first.** Before running anything, write down: the batch size at which a decode step stops being limited by the weight read, and the tokens per second at batch 1, 8 and 64; whether a user at 64 concurrent users waits 64 times as long per token; the share of useful slot-steps in a static batch of mixed lengths; how many tokens of KV cache a server with 80 % of the card holds; how long an 8,192-token prompt freezes the other users.
2. **Load the model and measure the two machine numbers.** The matrix speed from one large float16 multiply, the bandwidth from Ch 4.1; then the roofline step time `max(memory, compute)` for batches 1 to 128.
3. **Build batched decode by hand.** The loop of Lab 6.1 with a batch dimension (equal-length prompts, so no padding); check that user 0 writes the same tokens alone and in a batch of 8; time one step for batch 1 to 64 (`hand-loop-batch.csv`).
4. **Static batching.** 32 requests with seeded output lengths from 16 to 512 tokens, run in four static batches of 8; count the slot-steps that produce a wanted token.
5. **Build a paged cache.** A `PagedCache` class with a free list, page tables, reference counts and copy on write; attention through the page table against contiguous attention; fork a request and watch the block count; then the arithmetic of three layouts on the mixed workload (`paging-waste.csv`).
6. **Serve with vLLM and measure** (`vllm serve`, loopback only), each step saving a CSV in `data/lab-6-2-batching/`:
   - **a.** start the server and read how it split the memory (`server-startup.csv`);
   - **b.** a closed-loop load generator with 1 to 64 users: throughput, TTFT and TPOT (`concurrency.csv`, `requests-raw.csv`);
   - **c.** the same 32 mixed requests with 8 users, continuous against waves that wait for the slowest (`static-vs-continuous.csv`);
   - **d.** prefix caching, cold against warm (`prefix-cache.csv`);
   - **e.** a request longer than `--max-model-len`, and the server's refusal.
7. **Check** your Predict answers against the printed numbers.

## Checkpoint

On the RTX 3060 the notebook printed these lines (yours differ in the timings; the arithmetic, the paging results and the shapes of the curves must match):

```text
parameters 1,543,714,304 | weights 3,087,428,608 bytes | KV cache 28,672 bytes per token
fp16 matmul speed: 26.65 TFLOP/s | weight read: 9.18 ms at 336.2 GB/s
the weight read equals the arithmetic at about B = 79 users (cache read ignored)
user 0 alone vs in a batch of 8: 24 of 24 tokens identical
  1    18.75      53            53.3         9.21             109
 64    22.69    2821            44.1        10.71            5975
batch 64 against batch 1: step x1.21, throughput x52.9
32 requests, output tokens: mean 106.0, median 64.0, max 512, total 3,392
useful tokens 3,392 of 9,216 slot-steps = 36.8 % of the slots do useful work
hand loop, static batches of 8: 23.46 s -> 144.6 useful tokens/s
A: 53 tokens, block size 16 | page table [0, 1, 2, 3] | blocks used 4
paged attention equals contiguous attention, max difference: 0.0
B appends one token: blocks used 5 | A's table [0, 1, 2, 3] | B's table [0, 1, 2, 4] | refcounts [2, 2, 2, 1]
A's keys unchanged by B's write: True
reserve 2048 tokens per request      reserved  65,536 slots =   1792.0 MiB,  88.6 % wasted | requests that fit in 8 GiB: 146
the server holds 190,464 tokens of KV cache = 5.09 GiB at 28,672 bytes per token
  1      94      38.3      38.6     10.54     10.54    2.73       108            87%
 64    2703     735.9    1769.7     20.72     22.49    6.03      5674            48%
vLLM, continuous (8 in flight)                7.34 s ->   462.2 useful tokens/s
vLLM, waves of 8 (wait for the slowest)      12.92 s ->   262.4 useful tokens/s
continuous is 1.76x the waves' throughput
cold: different prefix every time    TTFT first   269.8 ms | later (median of 7)   269.5 ms | tokens queried 16,640, from cache 0 (0.0 %)
warm: same 2,048-token prefix        TTFT first   270.4 ms | later (median of 7)    19.8 ms | tokens queried 16,640, from cache 14,336 (86.2 %)
20,000-token prompt against --max-model-len 16384 -> 400
```

The block size and cache size in the line "the server holds ..." are what vLLM 0.34.0 chose on this card; another version or card will print other values, and that is part of the lesson. You are done with the build part when:

- you can say why the batched step is barely slower than the single step, and which of the two limits (memory, compute) the roofline model says binds at your largest batch;
- the page-table attention equals the contiguous attention exactly, and the forked request copied only one block;
- the waves lose to continuous batching on the same engine, and you can say what the engine's step time was doing in each case;
- throughput rises with users, time per token rises, and TTFT rises fastest; you can read from your own table the number of users at which each user still gets 75 tokens per second;
- the warm prefix is much faster than the cold one, and the server's counters say how many prompt tokens it did not recompute.

## Explore

The notebook's Explore table has eight knobs: the concurrency sweep (add 96 and 128), the prompt and output lengths (1,024 in and 64 out, 32 in and 1,024 out), `--max-num-seqs`, `--gpu-memory-utilization`, `--block-size`, `--no-enable-prefix-caching`, the length mix of the static-batching workload (all 256), and the block size of the toy `PagedCache`. For each, write one sentence: *what changed, and why*. The long-prompt and `--max-model-len` answers are in the failure playground.

## Failure playground

| | Break | Symptom you will see | What you are learning |
| --- | --- | --- | --- |
| 9a | `--gpu-memory-utilization` too high: 0.99 on an empty card; 0.80 with another program holding 3 GiB; the same with `--disable-extensible-kv-cache` | the first two start (KV cache 229,376 and 116,736 tokens; 190,464 at the ordinary 0.80); the third refuses with "Free memory on device cuda:0 (8.31/11.63 GiB) on startup is less than desired GPU memory utilization (0.8, 9.3 GiB)" | what the setting is a fraction of, when it is checked against free memory, and what a high value costs when nothing crashes |
| 9b | `--max-model-len 32768` with a KV cache of 300 MiB | the server exits: "To serve at least one request with the model's max seq len (32768), (0.88 GiB KV cache is needed, which is larger than the available KV cache memory (0.29 GiB) ... the estimated maximum model length is 10880" | checking a refusal's numbers against 28,672 bytes per token, and two fixes (shorter context or a bigger budget) |
| 9c | an 8,192-token prompt arrives while four users stream, and short requests follow; token budgets 16,384, 2,048 (default) and 512 | the longest gap in a running stream is 1,174 to 1,176 ms, 344 to 345 ms and 107 ms; the short requests' median TTFT is 637 to 659 ms (907 to 910 ms with 512) against 38 to 48 ms without the long prompt | what chunked prefill protects (running streams) and what it does not (newcomers behind a first-come-first-served queue) |

Diagnose each one in writing before you fix it: the symptom, the cause, the evidence that convinced you, the fix. Review 6.2 has hints.
