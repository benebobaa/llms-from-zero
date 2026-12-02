# Lab 6.3 · Quantize a Matrix, Load the Model in 4 Bits, Write Speculative Decoding

**Goal:** quantize one weight matrix by hand and measure the error; load the serving model in 16, 8 and 4 bits and measure weight memory, decode speed and perplexity on a fixed text; write speculative decoding by hand with a 0.5 B draft model and measure its acceptance rate and speed-up; then break each of the three ideas once.

**Time:** about 4 hours. **Runs on:** an NVIDIA GPU with at least 12 GB for everything the book measured (a free 16 GB Kaggle or Colab T4 runs it too, without the 7 B cell: set `LAB_7B=0`; its speeds will differ from the book's). Without a GPU the by-hand sections, the perplexity comparison of quantization schemes, the activation-outlier section, the sampling-rule check and the perplexity failure playground run on the CPU with the 0.5 B sibling of the model, a short text and float32; every cell that needs a GPU (the real 8-bit and 4-bit loads, the matrix-vector benchmark, speculative decoding) prints "skipped". The first run downloads about 3 GB of weights, about 1 GB for the draft model, WikiText-2 (a few MB) and, for the 7 B cell, 15 GB; no login needed.

**Versions tested:** the book's numbers come from the `ai` machine: NVIDIA GeForce RTX 3060 12 GB (compute capability 8.6, driver 580.178.04), Python 3.12.3, PyTorch 2.15.0+cu132 (CUDA runtime 13.2), transformers 5.24.1, bitsandbytes 0.50.2, Linux. Models `Qwen/Qwen2.5-1.5B-Instruct` at revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` (float16), `Qwen/Qwen2.5-0.5B-Instruct` at `7ae557604adf67be50417f59c2c2f167def9a775` (the draft) and `Qwen/Qwen2.5-7B-Instruct` at `a09a35458c702b33eeacc393d103063234e8bc28` (4-bit), and the WikiText-2 raw test split (`Salesforce/wikitext`, snapshot `b08601e0`), executed headless on 2026-11-30. The CPU path (GPU-only cells skipped, 0.5 B model, float32, 4 windows of 256 tokens) was also executed on an Apple M1 laptop, Python 3.12, PyTorch 2.15.0, transformers 5.24.1. Not run here: a T4, GPTQ and AWQ checkpoints, FP8.

{{diagram lab-6-3-01.jsx | What you will build}}

{{notebook notebooks/lab-6-3-quant.ipynb | Lab 6.3 · Quantization and speculative decoding}}

## Steps

The notebook walks through each step with code you run and change. In outline:

1. **Predict first.** Before running anything, write down the bytes of the model in 8 and 4 bits, the 4-bit decode ceiling, which of one scale or groups hurts more with an outlier, how much perplexity rises at 8 and 4 bits, the tokens per round and the speed-up of a worked speculative example, and whether greedy speculative decoding writes the same tokens.
2. **Quantize by hand.** Write `quantize(w, bits, group, sym)` with a scale and an optional zero point. Run it on eight numbers, then on two real weight matrices read one tensor at a time from the model's file (a scan of all 196 linear layers gives the ratio of the largest weight to a typical one), measuring the error of the output `W x`. Then fake-quantize every linear layer in turn and measure perplexity (`weight-scan.csv`, `quant-error.csv`, `scheme-perplexity.csv`).
3. **Load the real thing.** `BitsAndBytesConfig` for 8 bits (LLM.int8) and 4 bits (NF4): weights in memory from `torch.cuda.memory_allocated`, perplexity on 65,472 tokens, decode speed with the hand loop of Lab 6.1 and with a CUDA graph, 14 quick questions, and the 7 B model in 4 bits, after its 16-bit load fails (`formats.csv`). Time one matrix-vector product three ways: 16-bit, our own packed 4-bit unpacked in PyTorch, and the library's fused kernel (`dequant-microbench.csv`).
4. **Activations.** Record the largest value per input channel of every linear layer, then compute one layer's output four ways to see why activations need LLM.int8()'s split (`activation-outliers.csv`, `w8a8-error.csv`).
5. **Speculative decoding.** Check the accept/reject rule on a toy distribution with 2,000,000 draws (`spec-sampling-exact.csv`); write the greedy loop by hand with two runners (an eager one and a CUDA-graph one); measure what one pass over `n` tokens costs (`verify-cost.csv`); run six prompts at `k` from 1 to 8 against the 0.5 B draft, and a 4-bit target, comparing with the formula (`spec-decode.csv`, `acceptance-by-position.csv`); look at every run whose tokens differ from plain decoding (`spec-differences.csv`); compare with `generate(assistant_model=…)` (`spec-library.csv`).
6. **Profile** one decode step per format (`decode-profile.csv`) and check your Predict answers.

## Checkpoint

On the RTX 3060 the notebook printed these lines (yours differ in the timings, and in the Python issue times and the eager-loop speed-ups with the load on your CPU; the issue times are measured with the profiler recording, and run about 1.4 times the loop's unprofiled time; the bytes, the errors and the perplexities must match, the acceptance rates and token counts per round too):

```text
int4 per-tensor        scale [0.2286] zero [0]
                       q      [1, -1, 0, 1, 0, 1, -1, 7]
                       back   [0.229, -0.229, 0.0, 0.229, -0.0, 0.229, -0.229, 1.6]  max error 0.109  mean error 0.051
196 linear weight matrices | max/std: min 5.2, median 15.4, max 102.8
int4 per-tensor         60.59%        60.27%        4.000
int4 group 128          12.09%        12.00%        4.125
text: WikiText-2 raw, test split (Salesforce/wikitext, snapshot b08601e043)
1,294,336 characters = 1,296,370 bytes = 299,078 tokens; used: 64 windows of 1024 tokens = 65,536 tokens
16-bit (original)    perplexity     10.884  (   +0.00 % vs 16-bit)
int4 group 128       perplexity     13.052  (  +19.93 % vs 16-bit)
16-bit float       weights  3.087 GB | ppl   10.884 | eager  20.50 ms | graph 11.94 ms | ceiling 9.18 ms | tasks 12/14 | same tokens as 16-bit for 96/96
8-bit (LLM.int8)   weights  1.784 GB | ppl   10.962 | eager  89.64 ms | graph  ms | ceiling 5.31 ms | tasks 12/14 | same tokens as 16-bit for 26/96
4-bit (NF4)        weights  1.214 GB | ppl   11.855 | eager  28.88 ms | graph 7.75 ms | ceiling 3.61 ms | tasks 13/14 | same tokens as 16-bit for 3/96
7 B in 16 bits: OutOfMemoryError - CUDA out of memory. Tried to allocate 130.00 MiB. GPU 0 has a total capacity of 11.63 GiB ...
{'format': '7B 4-bit (NF4)', ... 'weight_bytes': 5853116416, ... 'ppl': 8.756, ...
16-bit F.linear                              stored  27.53 MB |    85.7 us |  321.3 GB/s of stored bytes | output error 0.00 %
bitsandbytes NF4 fused kernel                stored   7.74 MB |    43.5 us |  178.0 GB/s of stored bytes | output error 9.36 %
weights int8 per row, activations int8 per tensor                      output error    5.466 %
largest |empirical - p|: 0.00028  (draft alone: 0.29952)
acceptance chance sum(min(p, q)) = 0.650; measured 0.6500
[1.5B 16-bit] graph : one target step 13.53 ms | one draft step 6.53 ms | c = 0.48
1.5B 16-bit       graph   4  0.804 |                     3.44     3.44 |             1.17x    1.05x
6 of 84 runs differ from plain decoding
{'path': 'transformers generate(assistant_model=...), k=4, prompt 0, greedy', 'plain_s': 3.604, 'assisted_s': 5.282, 'speedup': 0.682, ...
16-bit float        1169 kernels | GPU busy  11.98 ms | Python issue  28.47 ms
4-bit (NF4)         1141 kernels | GPU busy   7.95 ms | Python issue  40.57 ms
```

You are done with the build part when:

- you can compute by hand the scale, the integers and the error of the eight-number example, for one scale and for two groups;
- the measured weight bytes of the three formats are the ones printed, and you can say why 4-bit is 2.5 times smaller, not 4 times;
- the perplexity of int4 with one scale is absurd and with groups of 128 is about 13, and you can say which numbers of the scan predicted it;
- your 4-bit hand loop is *slower* than the 16-bit one, your CUDA-graph replay is faster, and the profiler's three numbers (kernels, GPU busy, Python issue) tell you why;
- the tokens per round of your speculative runs match the formula `(1 − α^(k+1)) ÷ (1 − α)`, and you can say what makes the speed-up smaller than the formula's.

## Explore

The notebook's Explore table has eight knobs: the group size (256, 16, 8), the bit width (int3, int2), symmetric against asymmetric rounding, the text and window used for perplexity, the number of draft tokens `k` (1 to 16), the prompt type, a 4-bit draft and sampling instead of greedy decoding. For each, write one sentence: *what changed, and why*. Two of the answers connect to Vol 7: when the draft's cost ratio `c` is low enough for speculation to pay, and what a quantized KV cache would do to the capacity numbers of Ch 6.1.

## Failure playground

| | Break | Symptom you will see | What you are learning |
| --- | --- | --- | --- |
| 7a | one scale for a whole matrix, in 4 bits, with one weight 40 standard deviations out | the layer's output is wrong by 96 %; 98.9 % of the weights are stored as the integer 0 | how one outlier sets the step for everything, and which number of the weight scan warns you |
| 7b | "GPT-2 has perplexity 31.2 and Qwen2.5-0.5B 16.2, so Qwen is about 2 times better"; "model B has perplexity 23.7 and model A 16.2, so B is 46 % worse" | the same Qwen model scores 23.7 or 16.2 on the same text depending on the window; the two models split the text into different numbers of tokens, so they score slightly different stretches of it (290,306 and 278,241 bytes) | what a perplexity compares, and what must be held fixed (text, window, tokenizer) or replaced (bits per byte) |
| 7c | a 124 M GPT-2 used as the draft for the 1.5 B model | first an `IndexError`; after ids are clamped, no error, an acceptance rate of 0.03 and 0.46 times the speed; the library refuses with a tokenizer error | why a draft must share the target's tokenizer, and which logged number shows the problem |

Diagnose each one in writing before you fix it: the symptom, the cause, the evidence that convinced you, the fix. Review 6.3 has hints.
