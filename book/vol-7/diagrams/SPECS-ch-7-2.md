# Diagram specs: Ch 7.2 and Lab 7.2

The illustrator draws only what is written here. Every number comes from `book/vol-7/ch-7-2.md`, `lab-7-2.md`, `data/lab-7-2-cost/*.csv` or `data/lab-7-1-serve/sweep-main.csv`
(executed on the RTX 3060 on 2026-12-01: vLLM 0.34.0, PyTorch 2.14.0, driver 580.178.04, model Qwen2.5-1.5B-Instruct at revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, float16,
`--max-model-len 4096 --gpu-memory-utilization 0.80`; workload 128 random prompt tokens in and exactly 128 tokens out unless a diagram says otherwise).
House style as `book/vol-7/diagrams/SPECS-ch-7-1.md`: one `<svg viewBox="0 0 760 H">`, `var(--cds-*)` colours only, series told apart by tone, marker, dash and direct labels (never colour alone),
a plain-text `aria-label` / `<title>` stating each diagram's one point. Chart diagrams read a `*.props.json` generated from the CSV by `data/make-props.py` (never typed by hand).
Three kinds of number must look different in every diagram: **measured** (solid, label "measured"), **assumed** (dashed outline, label "assumed: change it in the calculator") and **quoted** (label "quoted, 2026-11-30" and the source). Arithmetic from stated inputs is labelled "arithmetic".

Fixed numbers: capacity at p95 TTFT of 100 / 200 / 500 / 1,000 ms = 12 / 18 / 20 / 20 requests/s (Lab 7.1 sweep); ceiling 19.29 requests/s = 2,469.6 output tokens/s (Lab 7.1);
power limit 170 W; idle 20.5 W (no server) and 20.6 W (model loaded, 30 to 60 s after the last request); assumptions: card 300 dollars, 3 years, 0.10 dollars per kWh, think time 60 s, host 0 W.

## ch-7-2-01 · Ch 7.2 at a glance (concept map)
Point: capacity and cost per token are two divisions of the same measured sweep, plus a power meter.
Left to right: **Lab 7.1 sweep** (box; "p95 TTFT and throughput per offered rate", `sweep-main.csv`) -> **Capacity at a target** ("highest measured rate with p95 TTFT <= target; users = rate x think time", tag "think time: assumed 60 s") -> **Users**.
Below: **GPU power meter** (box; "nvidia-smi power.draw every 200 ms, board only", tag "measured") -> **Energy per token** ("J per token = W / tokens per s") -> **Cost per million tokens** ("H / (3600 x T) x 10^6").
Into the cost box three arrows labelled by kind: "H: card + electricity (assumed) or a cloud price (quoted)", "T: capacity x utilisation (measured x assumed)", "measured watts".
A right-hand box **Input vs output token** ("prefill: compute-bound; decode: memory-bound, shared by the batch") with the tags "output token = 2.1 to 3.6 x input token on a busy server (measured fit)" and "provider list: output = 5 x input (quoted)".
Along the bottom three failure tags: "cost at peak, served at 31.5 %", "prefill ignored: 4.26 x too optimistic", "per request vs per token". Tags "part 1 ... part 6" pointing to the chapter sections.
A dashed side box "not run here: other GPUs, wall power, several GPUs".

## ch-7-2-02 · The throughput-latency trade-off with a target line
Point: each p95 target cuts the latency curve at a different rate, and past the knee loosening the target buys nothing.
Chart, data `data/lab-7-1-serve/sweep-main.csv` (measured, Lab 7.1): x = offered rate (2, 4, 8, 12, 16, 18, 20, 22, 24, 28, 32 requests/s, linear), y = `ttft_ms_p95` on a log axis from 10 ms to 20,000 ms (52.1 at 2 ... 186.9 at 18, 293.3 at 20, 2,924.4 at 22, 15,038.7 at 32), one solid line with markers.
Four horizontal dotted lines at 100, 200, 500 and 1,000 ms, each labelled "target 100 ms" etc.; at each crossing a vertical drop line to the x axis with the capacity written on the axis: "12", "18", "20", "20" (the last two drop at the same point; draw them as one drop labelled "500 ms and 1,000 ms: 20").
Mark the gap between the last passing and first failing measured rate with a light band between 20 and 22 labelled "no measured rate here: 293.3 ms at 20, 2,924.4 ms at 22".
Second, thinner series from `data/lab-7-2-cost/power-sweep.csv` (measured, Lab 7.2 repeat; `label`, `ttft_ms_p95` for the rates 2 to 32), dashed, labelled "Lab 7.2 repeat" (16: 113.4, 18: 160.1, 20: 330.1, 22: 3,429.3, 24: 3,544.0; lower bounds above the knee because requests with no first token are counted at the time they had waited).
Caption "open loop, Poisson arrivals, 128 tokens in and out; vLLM 0.34.0 on an RTX 3060".

## ch-7-2-03 · Capacity chart: requests per second and users at each target
Point: a tight target costs capacity, a loose one buys almost nothing, and users depend on an assumed think time.
Data `data/lab-7-2-cost/capacity.csv` (rows `p95_ttft_target_ms` 100, 200, 500, 1000; `capacity_req_per_s` 12, 18, 20, 20; `users_at_think_s` 720, 1,080, 1,200, 1,200; `share_of_ceiling` 0.606, 0.907, 0.956, 0.956).
Bars, one per target, height = capacity in requests/s (12, 18, 20, 20), a dotted horizontal at the ceiling "19.3 requests/s ceiling (Lab 7.1)" -- note the 20 is the offered rate, the ceiling is completed throughput; label this in a footnote "offered rate that met the target".
Above each bar the users at 60 s think time (720, 1,080, 1,200, 1,200) in a dashed-outline tag labelled "assumed: one request a minute per user".
A small side strip "same capacity, other think times" (arithmetic): at the 18 requests/s bar, 10 s -> 180 users, 60 s -> 1,080 users, 600 s -> 10,800 users.
Under each bar the next measured rate and its p95 (`next_rate_measured_req_per_s`): 100 ms -> 16 (118.9 ms), 200 ms -> 20 (293.3 ms), 500 ms and 1,000 ms -> 22 (2,924.4 ms).

## ch-7-2-04 · The cost formula taken apart
Point: cost per million tokens is H over tokens per hour, and every input is measured, assumed or quoted.
A big formula in the middle: `cost per million tokens = H / (3600 x T) x 1,000,000`.
Left, under H, three alternative boxes joined by "or": **owned card** (`card price / (years x 8,760) + kWh price x watts`; "card 300 dollars, 3 years, 0.10 dollars per kWh: assumed"; "watts: measured, 163.8 W at the capacity at p95 200 ms"; result "0.0114 + 0.0164 = 0.0278 dollars per hour", arithmetic); **cloud GPU by the hour** ("Runpod RTX 3090 24 GB: 0.50 dollars per hour (Secure Cloud), 0.22 (Community Cloud); quoted, https://www.runpod.io/pricing, 2026-11-30; not this card"); **your invoice**.
Right, under T, a box "T = utilisation x capacity" with "capacity 2,239.6 output tokens/s at p95 200 ms: measured" and "utilisation: assumed (your traffic)".
Below, a worked result strip: "owned: 0.0034 dollars per million tokens at 100 %"; "cloud stand-in at 0.50: 0.0620"; "at 0.22: 0.0273" (all arithmetic on the numbers above; from `cost-per-mtok.csv`).
A banner "not in H: the host, the network, the building, the person".

## ch-7-2-05 · Measured: energy per output token
Point: the GPU draws about the same power at 1 user as at 256, so energy per token falls almost as fast as throughput rises.
Two panels sharing a log y axis in joules per output token (0.04 to 4).
Left panel "closed loop, users in flight", data `data/lab-7-2-cost/concurrency-power.csv` (`label` 1 ... 256 users, `output_tokens_per_s`, `j_per_output_token`, `power_w_mean`): x = output tokens per second (94.5 ... 3,673.9, log), y = `j_per_output_token` (1.7458 at 1 user, 0.8681, 0.4509, 0.2457, 0.1416, 0.0904, 0.0589, 0.0536, 0.0455 at 256 users), line with markers labelled by users; a secondary strip below the x axis with `power_w_mean` as a thin line (164.9, 153.3, 155.1, 157.2, 161.0, 167.5, 168.4, 168.6, 167.2 W) and a dotted line at the 170 W limit.
Right panel "open loop, offered rate", data `data/lab-7-2-cost/power-sweep.csv` (`label` open 0.1/s ... 32/s, `output_tokens_per_s`, `j_per_output_token`, `power_w_mean`): x = output tokens/s (17.1 at 0.1/s ... 2,450.6 at 32/s, log), y = `j_per_output_token` (3.5014, 2.1924, 1.1884, 0.5864, 0.2768, 0.1713, 0.0969, 0.0846, 0.0734, 0.0723, 0.0692, 0.0663, 0.0656); watts as the thin line beneath (59.9, 75.0, 114.4, 132.6, 153.6, 157.3, 162.6, 163.7, 164.1, 161.0, 159.8, 160.4, 160.7).
Annotations: "1 -> 256 users: 39 x the tokens (3,673.9 / 94.5), 1.01 x the power (167.2 / 164.9), 38 x less energy per token" (arithmetic); a horizontal reference band at the bottom "idle: 20.6 W". Mark the 4 to 18 requests/s span "throughput 4.0 x, power 1.07 x" (554.9 -> 2,234.2 tokens/s; 153.6 -> 164.1 W).
Direct labels (no legend); a footnote "board power from nvidia-smi, one-second average; the host is not included; closed loops fix the concurrency on purpose and are not a latency test".

## ch-7-2-06 · Input tokens and output tokens: where one request's GPU time goes
Point: a long prompt costs prefill time, a long answer costs decode time, and the two kinds of token cost different amounts.
Top: a stacked horizontal bar per measured shape, length = GPU milliseconds per request from the fit (arithmetic: `a x n_in` for the prompt, `b x n_out` for output tokens, `d x n_out x (n_in + n_out/2) / 1000` for reading the cache), with `a` = 0.1234 ms, `b` = 0.2264 ms, `d` = 0.1962 ms per thousand cached tokens (`token-cost-coefficients.csv`, row "gpu time"). Five shapes: 128 in / 128 out (49.6 ms, prompt 31.9 %), 1,024 in / 128 out (182.7 ms, prompt 69.2 %), 16 in / 512 out, 512 in / 256 out, 1,024 in / 1 out (one bar almost entirely prompt). Data `token-cost-fit.csv` and `prefill-ignored.csv` (the 49.6 and 182.69 ms and the shares 0.319 and 0.692 are rows of the latter).
Between the two 128-out bars a bracket "3.68 x the GPU time" and a measured tag "measured: 20.66 vs 4.85 requests/s = 4.26 x" (`prefill-ignored.csv`).
Bottom: three small boxes "cost of one token on a busy server (measured fit)": "input token 0.123 ms, 20.8 mJ", "output token, context 192: 0.264 ms = 2.1 x input", "output token, context 1,088: 0.440 ms = 3.6 x input"; and a fourth box "one user alone: 10.58 ms per output token = 86 x an input token" (arithmetic from `concurrency-power.csv`, 94.5 tokens/s).
A side note in a dashed outline "quoted price list, 2026-11-30, https://platform.claude.com/docs/en/about-claude/pricing: output = 5 x input in every row shown (Opus 5.5 4 and 20, Sonnet 5.5 2 and 10, Haiku 5.5 0.10 and 0.50 dollars per million tokens)".
Draw a two-phase mini sketch under the bars: prefill "one big step: weights read once, thousands of tokens" and decode "one step per token: weights read once, one token per user".

## lab-7-2-01 · What you will build
Point: the capacity table and the formula by hand, a server with a power meter, three kinds of load, a fit, a calculator, and three wrong costs.
A left-to-right pipeline of six boxes: **1 Capacity and formula by hand** (Lab 7.1 sweep -> `capacity.csv`) -> **2 `vllm serve` + power meter** (127.0.0.1; `nvidia-smi -lms 200`; `idle-power.csv`, `power-trace.csv`) -> **3 Measure under load** (open-loop sweep `power-sweep.csv`; closed loops `concurrency-power.csv`; seven request shapes `shapes.csv`) -> **4 Fit the token costs** (`token-cost-fit.csv`, `token-cost-coefficients.csv`) -> **5 Cost calculator** (`cost-per-mtok.csv`, `assumptions-and-prices.csv`; three hourly prices) -> **6 Failure playground** (9a cost at peak: `day-profile.csv`, `day-summary.csv`; 9b prefill ignored: `prefill-ignored.csv`; 9c per request vs per token: `per-request-vs-per-token.csv`).
Under boxes 2 and 3 a small sketch: notebook (load generator + meter reader) -> HTTP -> `vllm serve` -> GPU, with the meter reading the GPU board directly (a second arrow from the GPU to the notebook labelled "board power"). A strip along the bottom: "Versions tested: vLLM 0.34.0, PyTorch 2.14.0, RTX 3060 (driver 580.178.04, limit 170 W)"; a dashed note "reads CSV files without a GPU: LAB_REUSE_DIR".
