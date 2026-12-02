# Lab 7.2 · Measure the Power, Price a Token, and Break the Cost

**Goal:** turn Lab 7.1's sweep into a capacity at a latency target and a cost per million tokens: write the formula by hand; start vLLM and a power meter (`nvidia-smi --query-gpu=power.draw`); measure the card's power and the server's throughput at 13 request rates, at 9 concurrencies and for 7 request shapes; fit what an input token and an output token each cost the GPU; build a cost calculator whose prices are parameters; then get three wrong costs from right numbers on purpose.

**Time:** about 2 hours, of which about 30 minutes are the notebook running (one server start of about 35 seconds, then runs of 30 to 170 seconds each). **Runs on:** the capacity table, the calculator and the three playgrounds (sections 2, 5, 6 and 9) run on any machine with Python and NumPy, from the CSV files of the book (set `LAB_REUSE_DIR` to the folder `data/lab-7-2-cost/`). The measurements (sections 3 and 4) need an NVIDIA GPU with at least 12 GB and vLLM, as Lab 7.1; the book's numbers are from an RTX 3060 12 GB. The notebook starts `vllm serve` as a child process bound to `127.0.0.1`, reads the power with a second child process (`nvidia-smi -lms 200`), and stops both again by their own process handles. The power it reads is the **board power of the GPU only**.

**What is measured, what is assumed, what is not run here.** Measured: throughput, latency, board power, energy. Assumed (parameters at the top of section 2): the time between two requests of one user, the card's price and life, the price of electricity, the host's power (zero by default). Quoted, each with its URL and the date fetched (2026-11-30): two Runpod RTX 3090 prices from https://www.runpod.io/pricing and a token price list from https://platform.claude.com/docs/en/about-claude/pricing. Not run here: any GPU other than the 3060 (so a cloud price is a stand-in, not a statement about that card), wall-socket power, several GPUs.

**Versions tested:** the book's measurements come from the `ai` machine: NVIDIA GeForce RTX 3060 12 GB (compute capability 8.6, driver 580.178.04, power limit 170 W), Python 3.12.3, **vLLM 0.34.0** with PyTorch 2.14.0, transformers 5.22.2, httpx 0.29.0, NumPy 2.3.5, Linux, model `Qwen/Qwen2.5-1.5B-Instruct` at revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` in float16, `--max-model-len 4096 --gpu-memory-utilization 0.80`, in the virtual environment of Lab 6.2, executed headless on 2026-12-01 with `jupyter nbconvert --execute`. The steady-window flag in the table of playground 9c was added to the notebook after that run, and sections 5 to 9 were then rerun from the saved CSV files on a Mac (Python 3.9.6, NumPy 2.0.2) with `LAB_REUSE_DIR`; the files written by that rerun are byte-identical to the ones the GPU run wrote, except that `per-request-vs-per-token.csv` has one more column. A first full run on the same machine, with 30-second runs and a window from second 10, showed that the batch was still filling in that window near and above the knee; its numbers are not used. Not run here: other GPUs, other vLLM versions, wall-socket power measurement, cloud machines.

{{diagram lab-7-2-01.jsx | What you will build}}

{{notebook notebooks/lab-7-2-cost.ipynb | Lab 7.2 · Capacity and cost per token}}

## Steps

The notebook walks through each step with code you run and change. In outline:

1. **Predict first.** Before running anything, write down: the card's power with the model loaded and no request, and at full load; the kilowatt-hours a million output tokens take at the ceiling; how much more a million tokens cost at 10 % utilisation; how much more GPU time an output token costs than an input token; how the capacity changes when the prompt grows from 128 to 1,024 tokens; how many users the card carries at a p95 TTFT of 200 ms.
2. **Build the capacity table and the formula by hand** (`capacity.csv`). From Lab 7.1's sweep (copied into the notebook and checked against the CSV), the highest measured rate that meets each p95 TTFT target; users from `rate × think time`; cost per million tokens from `H ÷ (3600 × T) × 10⁶`.
3. **Start the server and the meter.** Read the idle power of the card with nothing on it, then with the model loaded, 0 to 30 s and 30 to 60 s after the last request (`idle-power.csv`).
4. **Measure under load** (`power-sweep.csv`, `concurrency-power.csv`, `shapes.csv`, `power-trace.csv`).
   - **a.** the open-loop sweep of Lab 7.1 (128 tokens in and out) at 0.1, 0.3, 1, 2, 4, 8, 12, 16, 18, 20, 22, 24 and 32 requests per second, 45 s each (60 s below 1 per second), with throughput from the server's own counters and power read over a steady window;
   - **b.** a closed loop of 1, 2, 4, 8, 16, 32, 64, 128 and 256 users: what batching does to the energy per token;
   - **c.** seven request shapes at saturation, from 1,024 tokens in and 1 out to 16 in and 512 out, with the requests per second counted three ways so you can see whether the window was steady.
5. **Fit the cost of an input token and an output token** (`token-cost-fit.csv`, `token-cost-coefficients.csv`): in a busy window the GPU spends one second per second on prompt tokens, output tokens and reading the KV cache; a least-squares fit finds each price.
6. **Build the calculator** (`cost-per-mtok.csv`, `assumptions-and-prices.csv`): three hourly prices (owned card, quoted cloud prices) against the utilisation of the capacity at your target, with the power interpolated from your own sweep.
7. **Check** your Predict answers against the printed numbers.
8. **Break the cost three ways** (`day-profile.csv`, `day-summary.csv`, `prefill-ignored.csv`, `per-request-vs-per-token.csv`).

## Checkpoint

On the RTX 3060 the notebook printed these lines (yours differ in the watts and the tokens per second; the shapes must match: an idle floor near 20 W, power that stops rising while throughput keeps rising, energy per token that falls with concurrency, a capacity that drops with prompt length, and an output token that costs 2 to 4 times an input token on a busy server):

```text
 p95 TTFT target  capacity req/s  p95 there  tokens/s  users at THINK_S  share of ceiling
          100 ms              12     95.9 ms      1495               720              61%
          200 ms              18    186.9 ms      2240             1,080              91%
          500 ms              20    293.3 ms      2360             1,200              96%
         1000 ms              20    293.3 ms      2360             1,200              96%
  utilisation 100%:  2469.6 tokens/s ->   8.89 M tokens/hour -> $0.0225 per million tokens
  utilisation  10%:   247.0 tokens/s ->   0.89 M tokens/hour -> $0.2250 per million tokens
server 'cost' ready after 33 s
  gpu idle, no server process                               20.5 W (min 20.42, max 20.65)  util 0.0 %  SM 210 MHz  mem used 1 MiB  pstates P8
  server up, no request, 0 to 30 s after the last one       39.1 W (min 20.63, max 147.3)  util 1.3 %  SM 1133 MHz  mem used 9221 MiB  pstates P2/P8
  server up, no request, 30 to 60 s after the last one      20.6 W (min 20.43, max 20.73)  util 0.0 %  SM 210 MHz  mem used 9221 MiB  pstates P8
              open 0.1/s   0.13 req/s       17 in/s      17 out/s    59.9 W  util    14%  J/out-tok  3.5014  TTFT p50/p95    24.5/   49.0 ms  run 2 wait 0
              open 4/s   4.26 req/s      562 in/s     555 out/s   153.6 W  util   100%  J/out-tok  0.2768  TTFT p50/p95    49.0/   69.0 ms  run 16 wait 0
             open 18/s  17.21 req/s     2255 in/s    2234 out/s   164.1 W  util   100%  J/out-tok  0.0734  TTFT p50/p95    91.8/  160.1 ms  run 108 wait 0
             open 22/s  16.14 req/s     2406 in/s    2308 out/s   159.8 W  util   100%  J/out-tok  0.0692  TTFT p50/p95   287.8/ 3429.3 ms  run 256 wait 116
             open 32/s  19.16 req/s     2448 in/s    2451 out/s   160.7 W  util   100%  J/out-tok  0.0656  TTFT p50/p95  5912.0/10686.9 ms  run 256 wait 522
               1 users   0.72 req/s       93 in/s      94 out/s   164.9 W  util   100%  J/out-tok  1.7458  TTFT p50/p95        /        ms  run 1 wait 0
             256 users  22.88 req/s     2712 in/s    3674 out/s   167.2 W  util   100%  J/out-tok  0.0455  TTFT p50/p95        /        ms  run 256 wait 207
       1024 in / 1 out   8.32 req/s     8517 in/s       8 out/s   169.3 W  util   100%  J/out-tok 20.3542  TTFT p50/p95 16139.7/27309.9 ms  run 2 wait 405
     1024 in / 128 out   4.85 req/s     4920 in/s     592 out/s   169.7 W  util   100%  J/out-tok  0.2864  TTFT p50/p95  9724.2/19651.0 ms  run 175 wait 495
                       requests/s three ways: completions 4.85, output tokens / n_out 4.63, prompt tokens / n_in 4.80
GPU time: input token 0.1234 ms (= 8,102 input tokens/s) | output token 0.2264 ms | reading the cache 0.1962 ms per thousand cached tokens
  context   192 tokens: output token 0.264 ms = 2.1 x an input token
  context  1088 tokens: output token 0.440 ms = 3.6 x an input token
  1 user: 94.5 output tokens/s -> 10.58 ms per output token, 1.7458 J per output token; at 256 users: 3673.9 tokens/s -> 0.27 ms, 0.0455 J
 utilisation  tokens/s   watts  owned $/h  owned $/M  energy only $/M  cloud sec. $/M  cloud comm. $/M
        100%    2239.6   163.8     0.0278     0.0034           0.0020          0.0620           0.0273
         10%     224.0   132.3     0.0246     0.0306           0.0164          0.6202           0.2729
          1%      22.4    64.6     0.0179     0.2217           0.0801          6.2015           2.7287
price list: Claude Opus 5.5: input 4.0 / output 20.0 USD per million tokens, output = 5.0 x input
  the day: $0.594 for 67.3 M output tokens -> $0.0088 per million tokens | mean utilisation of the ceiling 31.5%
  the plan is 4.26 times too optimistic; cost per request is 4.26 times the plan
```

You are done with the build part when:

- your capacity table has a tight target that costs capacity and two loose ones that give the same number, and you can say why (the wall after the knee);
- the card's power with the model loaded and no request is near 20 W after a minute of rest, near 150 to 165 W once there is steady traffic, and your throughput rises by several times between those two while the power barely moves;
- your closed loop shows the energy per token falling about 38 times from 1 user to 256, and you can explain it from the bytes of the weights (Ch 6.1);
- the fit gives an input token a fraction of a millisecond, an output token about twice to four times that on a busy server, and you can say which of your seven shapes it predicts worst;
- the calculator reproduces the table of the chapter with your own prices and a cost per token that rises about 9 times from 100 % to 10 % utilisation.

## Explore

The notebook's Explore table has eight knobs: `THINK_S` (10, 60, 600 seconds), `P_TARGET_MS` (100, 500, 5,000), the card's price and life, the price of electricity and the host's watts, the cloud price (the community price, or a price you fetch yourself), the list of request shapes (4,096 in and 1 out; 64 in and 1,024 out), the concurrencies (add 3, 6, 12) and the run length. For each, write one sentence: *what changed, and why*. Two to try first: the electricity price at which the energy cost per token equals the card's price per token, and the hourly cloud price at which renting beats owning at 10 % utilisation.

## Failure playground

| | Break | Symptom you will see | What you are learning |
| --- | --- | --- | --- |
| 9a | a cost per million tokens computed at the ceiling of 2,469.6 tokens per second, then billed for a day of office-hours traffic | the report says $0.0031; the day cost $0.594 for 67.3 million output tokens, $0.0088 per million, 2.8 times the report, at a mean utilisation of 31.5 % | the hourly price does not move with the load; `T` in the formula is the traffic, not the capacity |
| 9b | a capacity plan for 1,024 tokens in and 128 out made from the 128-in / 128-out measurement | the plan says 20.66 requests per second; the server did 4.85 (4.26 times fewer) and 34.95 joules per request against 7.89, and still reported 128 output tokens per request | ignoring prefill: the prompt is 69 % of the GPU time of the long request, and at a given request rate a dashboard of output tokens per second looks the same |
| 9c | one price per request, set from the 128 / 128 request plus 20 % | five of seven shapes lose 52 % to 77 %; 16 in / 128 out earns 67.5 %; the 1,024 / 1 request is the third cheapest per request and the second dearest per output token | per-request and per-token numbers do not rank customers the same way; which one to compare across shapes |

Diagnose each one in writing before you fix it: the symptom, the cause, the evidence that convinced you, the fix. Review 7.2 has hints.
