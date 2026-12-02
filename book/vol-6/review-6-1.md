# Review 6.1 · Prefill, Decode and the KV Cache

Answer in writing, in your own words. Hints are below each question; answers are in the Instructor Companion, not here. Questions marked **(lab)** need your Lab 6.1 notebook.

## Questions

**1. Concept.** Define TTFT and TPOT, and write the formula for the total time of a request that produces `n` tokens. A request has a 4,096-token prompt and asks for 256 tokens, and another has a 64-token prompt and asks for 2,048. Which phase dominates each, and why does it matter which one a user complains about?

> Hint: use the chapter's measured TTFT and TPOT for this model. Which of the two phases is compute-bound and which memory-bound?

**2. Concept.** Why can a decoder cache the key and value of every earlier token but not their queries, and why does appending a new token never invalidate what is already in the cache?

> Hint: ask which tokens a hidden vector at position `i` may depend on (the causal mask), and who uses the query of position `i`.

**3. Trace.** Apply the cache formula to the 0.5 B sibling in `data/models.json` (24 layers, 2 key-value heads, head size 64) in 16 bits. How many bytes per token, how many for one 8,192-token sequence, and how many if the cache is stored in 32-bit floats?

> Hint: `2 × layers × kv_heads × head_dim × bytes`. Say which factor you changed for the last part and which you did not.

**4. Read this diagram.** In the "time per generated token" chart, find the context length at which the uncached curve first rises clearly above the cached one (a gap of more than 5 ms). What is the cached curve's value, and what does the flat part of both curves at short contexts tell you about what limits a decode step there?

> Hint: compare the value with the weight-read floor (model bytes ÷ bandwidth). Is the step as short as that floor? Then look at the profiler numbers of part 7.

**5. Debug (lab).** In failure playground 7b the first generated token equals the correct run's and the second does not. Why is the first one right? Name the number in the call that was wrong, and explain why a cache of keys computed with the right positions makes the wrong position visible only now.

> Hint: where does the first generated token come from (which step produced it), and what position ids did that step use?

**6. Debug (lab).** Your loop does 50 tokens per second, the profiler says the GPU was busy for 11.7 ms of each 20 ms step, and the ceiling is 9.18 ms. Assign each of the three numbers to what limits it (Python, the GPU's kernels, the memory bus). Which change makes the largest difference, and what does it cost you?

> Hint: count kernels per step; compare issue time with busy time. What does a CUDA graph need that a growing cache does not give?

**7. Design.** A service must give 64 users a 4,096-token context each, on a 12 GB card, using this model. Compute the cache it needs (the lab measured 69, 74, 78 and 84 users; 64 is for you to work out), whether the weights and cache fit with the free memory your lab run printed, and what you would change if the target were 128 users: name two options and the price each one pays.

> Hint: bytes per token × tokens × users. Options include fewer key-value heads (a different model), a cache in fewer bits, a shorter context, and a bigger GPU.

**8. Design (lab).** From your own run, predict how many 4,096-token sequences a free 16 GB T4 could hold with this model, using its free memory after loading the weights (a T4 has about 15 GB usable, so your free figure will differ from the 3060's 8.39 GiB). Then explain why prefilling a 32,768-token prompt can fail even when its cache fits, and what you change in the call to avoid it.

> Hint: the free-memory line printed in playground 7c; the arithmetic of a `[tokens, vocab]` table; the argument that keeps only the last position.

## Checkable lab outputs

Compare these with your notebook before you move on (the timings depend on your GPU and CPU; the bytes do not):

- parameters `1,543,714,304`, weights in 16 bits `3,087,428,608` bytes, cache per token `28,672` bytes
- cache for 1 sequence of 4,096 tokens: `117,440,512` bytes, equal to the formula; each decode step adds `28,672` bytes
- positions processed after a 32-token prompt and 512 new tokens: `147,200` without a cache, `543` with one
- the two loops write identical tokens for 24 new tokens
- on the RTX 3060: ceiling `108.9` tokens/s (9.18 ms at 336.2 GB/s); cached decode about 20 ms per token in a Python loop; a 4,096-token TTFT of about 607 ms
