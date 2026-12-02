# Review 7.2 · Capacity and Cost per Token

Answer in writing, in your own words. Hints are below each question; answers are in the Instructor Companion, not here. Questions marked **(lab)** need your Lab 7.2 notebook.

## Questions

**1. Concept.** Lab 7.1 found a knee at 20 requests per second. Explain why "the capacity of this server" is not one number, and what you must state before you can give one. Use the words *target*, *percentile* and *headroom*.

> Hint: in the capacity table, which two p95 targets gave the same capacity, and which two did not? What does a request rate just above the knee do to a percentile, and what does that say about running a service exactly at its capacity?

**2. Trace.** A GPU costs 0.60 dollars an hour. On the workload of the lab it produces 1,500 output tokens per second at the target you chose. Compute the cost of a million output tokens. Then the same card serves a quarter of that load for the whole hour and costs the same: what does a million tokens cost now? Finally the hour's electricity is 0.02 dollars of the 0.60: what share of the cost per million tokens is energy, at either load?

> Hint: tokens per hour is 3,600 times tokens per second. The hourly price does not depend on the load; the number of tokens does. Write each step as one line of arithmetic with its units.

**3. Concept.** One output token costs the GPU more time than one input token on a busy server. Explain why, using what a prefill step and a decode step each do with the weights (Ch 6.1 and 6.2), and say what batching does to the cost of each kind of token.

> Hint: which of the two kinds of token can share a read of the weights with thousands of others in one step, and which has to wait for the previous token before it can start? Compare the cost of an output token at one user and at many users in `concurrency-power.csv`.

**4. Read this diagram.** In the chart of energy per output token against the number of users in flight, find the value at 1 user and the value where the curve flattens. How many times smaller is the second? Then find the power in watts at both points. Which of the two quantities, power or throughput, explains almost all of the change in energy per token, and what does that say about when a GPU is cheap to run?

> Hint: energy per token is power divided by tokens per second. Compare how far each of the two moved between the two points.

**5. Debug (lab).** A colleague reports "a million tokens cost X dollars" using the server's peak throughput. The service then runs a day of office-hours traffic and the bill divided by the tokens served is several times X. In `day-summary.csv`, find the two numbers, and compute the mean utilisation from its `mean_output_tokens_per_s` and the sweep's ceiling of 2,469.6 tokens per second. Which input of the cost formula did the report get wrong, and what two things would you measure before quoting a cost for a service whose traffic you do not know yet?

> Hint: utilisation is a ratio of the tokens actually served to the tokens the card could have produced in the same hour. How much of the hourly cost is there at 3 in the morning?

**6. Debug (lab).** A plan for a customer whose requests have 1,024 prompt tokens and 128 output tokens uses the capacity measured with 128 tokens in and 128 out. Using `prefill-ignored.csv` and `shapes.csv`, say by how much the plan is wrong in requests per second and in joules per request, and where the time went. Why does the server still report 128 output tokens per request?

> Hint: divide the prompt tokens per second by Ch 6.1's prefill speed. How many seconds of prefill does one request of each shape need, and how many seconds of decode?

**7. Debug (lab).** A price list charges the same amount for every request, set from the 128-in / 128-out request plus a margin. In `per-request-vs-per-token.csv`, find the shape that loses the most money per request and the shape that earns the most. Why do ranking the shapes by cost per request and by cost per output token give different orders? Why is neither enough to compare customers, and what is?

> Hint: two shapes have a single output token. What happens to "cost per output token" for a request that is almost all prefill, and what does that say about pricing output tokens alone?

**8. Design.** You will sell this model by the token with two prices, one for input tokens and one for output tokens. Using the fit of the lab (`token-cost-coefficients.csv`), your own hourly cost and the utilisation you can honestly expect, say how you would set the two prices, what margin you would add and for which kinds of traffic you would expect to lose money. Say which number in your answer is measured, which is assumed and which you would still have to measure.

> Hint: one million input tokens need a million times the GPU time of one, so their cost is the hourly price times that time in hours (the file gives milliseconds, and an hour is 3,600,000 ms); the same for output. A price list that sets output at a fixed multiple of input is a model of the traffic, not of the GPU: which traffic is it fair to?

## Checkable lab outputs

Compare these with your notebook before you move on (watts and tokens per second depend on your card and driver; the arithmetic and the shapes do not):

- the capacity table from Lab 7.1's sweep: `12` requests per second at a p95 TTFT of 100 ms, `18` at 200 ms, `20` at 500 ms and at 1,000 ms; with one request a minute per user (an assumption) that is `720`, `1,080` and `1,200` users
- the formula by hand: a made-up 0.20 dollars an hour at 2,469.6 tokens per second is `0.0225` dollars per million tokens, at 10 % utilisation `0.2250`
- the three prices of the price list are each `5.0` times larger for output than for input (a quoted list, fetched 2026-11-30)
- the card at rest with the model loaded: about `20.6` W after a minute (`20.5` W with no server); under steady traffic `154` to `164` W (`164.1` W at 18 requests per second); the highest reading `170.45` W against a limit of `170` W
- the closed loop: `1.7458` J per output token at 1 user, `0.0455` J at 256 users (about `38` times less), for `164.9` W and `167.2` W
- the fit: an input token `0.123` ms, an output token `0.226` ms plus `0.196` ms per thousand cached tokens it reads; an output token at a context of 192 tokens is `2.1` times an input token, at 1,088 tokens `3.6` times; one user alone: `10.58` ms per output token
- the calculator at 100 % of the capacity at p95 200 ms: `0.0034` dollars per million tokens for the owned card at the assumed $300, 3 years and $0.10 per kWh, and about `9` times that at 10 % utilisation (`0.0306`)
- the playgrounds: the day costs `0.0088` dollars per million tokens against a report of `0.0031`; the 1,024 / 128 request does `4.85` requests per second against a plan of `20.66`; five of seven shapes lose money under a flat price per request
