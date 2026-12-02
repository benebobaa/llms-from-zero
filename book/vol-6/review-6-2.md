# Review 6.2 · Batching, Scheduling and PagedAttention

Answer in writing, in your own words. Hints are below each question; answers are in the Instructor Companion, not here. Questions marked **(lab)** need your Lab 6.2 notebook.

## Questions

**1. Concept.** Explain in four sentences why a batch of 64 users costs a decode step only a little more than one user, and what *does* grow with the batch. Name the two limits whose larger value sets the step time.

> Hint: what is read once per step whatever the batch, and what is read or computed once per user? Use the weight read, the arithmetic per token and the cache per token.

**2. Concept.** What is the difference between static batching and continuous (iteration-level) batching? Say what the scheduler decides after each step in the second one, and why a request that finishes early is a problem only in the first.

> Hint: think of the batch as a set of slots. Which slots are idle in a static batch while the longest request finishes, and what does a decode step cost with fewer requests in it?

**3. Trace.** A static batch of four requests wants 40, 40, 80 and 200 new tokens. How many slot-steps does the batch run, how many produce a wanted token, and what share is that? Then redo it for two batches, one of the two 40-token requests with the 80, and one of the other 40 with the 200: does the share go up or down?

> Hint: slot-steps = batch size × steps of the longest request. Count wanted tokens as the sum of the lengths.

**4. Read this diagram.** In the chart of throughput and time per token against the number of users, find the point where each user still gets at least 75 tokens per second. What is the total throughput there, and what happens to the time to first token as you move right? For each of the two curves, throughput and time per token, by what factor does the roofline model miss the measurement at 64 users, and why?

> Hint: read the per-user speed from the time per token (`1000 ÷ TPOT`). The model counts decode only; what else is the server doing when 64 users each send a new prompt?

**5. Trace.** A request has 53 tokens and the block size is 16. How many blocks does it hold, how many tokens does its last block use, and what are the contents of its page table if the pool hands out blocks 0, 1, 2, 3? A second request is forked from it and writes one token: which block is copied, and how many blocks are in use before and after?

> Hint: 53 = 3 × 16 + 5. A block is copied only if its reference count is above 1 when someone writes into it.

**6. Debug (lab).** A colleague starts the server with `--max-model-len 32768` and a KV cache budget of 300 MiB, and it exits at startup. Using only 28,672 bytes per token, compute how many bytes one maximum-length request needs and how many tokens the budget holds, and say which two settings you could change. Why does the message suggest a maximum length of 10,880 and not 10,971?

> Hint: the block size of the build you ran (see the `server-startup.csv` your notebook wrote). How many whole blocks fit in the budget?

**7. Debug (lab).** With your server running, four users are streaming and an 8,192-token prompt arrives. With a token budget of 16,384 the streams freeze for over a second; with 512 they freeze for about a tenth of a second, but the short requests that arrive behind the long prompt still wait about as long. Explain both halves, and say what a server could change to also help the newcomers.

> Hint: what does the scheduler put into a step first, and in what order does it admit waiting requests? Your `long-prompt-stall.csv` has the long prompt's own TTFT for each budget.

**8. Design.** A product sends every request with the same 3,000-token set of instructions followed by a user message of about 100 tokens, and the p95 TTFT target is 300 ms. Using your measured TTFT for a 2,048-token cold prefill and the warm result, say what you would change in the request layout and the server settings, what you would measure to prove it worked, and one way it can silently stop working.

> Hint: which tokens must be identical, and in which positions? What invalidates every block after the first changed token?

## Checkable lab outputs

Compare these with your notebook before you move on (the timings depend on your GPU and CPU; the arithmetic and the paging results do not):

- weights `3,087,428,608` bytes, KV cache per token `28,672` bytes; the weight read equals the arithmetic at about `B = 79` users
- the mixed workload: 32 requests, 3,392 output tokens, static batches of 8 run `9,216` slot-steps, `36.8 %` useful
- the paged toy: 53 tokens in blocks of 16 use `4` blocks; attention through the page table has maximum difference `0.0`; a forked request writing one token uses `5` blocks in all (8 without sharing)
- the three layouts of the mixed workload reserve `65,536`, `20,480` and `7,488` token slots (strip of 2,048, strip of prompt + 512, paged 16)
- on the RTX 3060 with vLLM 0.34.0: 1 user about `94` tokens/s at about `10.5` ms per token; 64 users about `2,700` tokens/s at about `20.7` ms per token; continuous batching about `1.76` times the waves' throughput; a warm 2,048-token prefix serves `14,336` of `16,640` prompt tokens from the cache
- a `20,000`-token prompt to a server with `--max-model-len 16384` returns HTTP `400`
