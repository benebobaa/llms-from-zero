# Vol 7 · Serving at Scale

Vol 6 made one GPU serve many users at once and measured what each of them pays for it. This volume turns that engine into a service: a model behind a network port that people call, whose speed you can promise, whose cost you can state, and whose quality you can check. It asks what it takes to run the model so that a stranger's request gets an answer, how many such requests one card can carry, what a million tokens cost to produce, and how you would know on a bad day that something has gone wrong.

## What you will be able to do

- Call an open model through the OpenAI-compatible HTTP API, read the raw stream of events it sends back, and say which parts of that exchange the server's settings control.
- Write a load generator whose arrivals do not wait for the server, measure time to first token and inter-token latency as percentiles, and find the rate where latency stops being flat.
- Read a server's metrics (queue length, cache usage, latency histograms) and say which resource is the one running out.
- Tell a measurement that can be trusted from one that cannot: a closed loop sold as a rate, an average that hides the tail, a percentile taken past the knee.

## Chapters

| Chapter | The question it answers | Lab |
| --- | --- | --- |
| **7.1 · Serving a Real Model** | What does it take to run a model as a service many people can call, and how do you know it is healthy? | serve the model with vLLM on the loopback address; write an open-loop load generator; find the knee of the latency curve; read the server's metrics; break the measurement three ways |
| **7.2 · Capacity and Cost per Token** | How many users can one GPU serve, and what does a million tokens cost you to produce? | read capacity at a latency target from the sweep; measure the card's power under load; fit the cost of an input and an output token; build a cost calculator; break the cost three ways |
| **7.3 · Observability and Model Evals** | The server is up and fast; is the model any good, and will you notice when it gets worse? | perplexity and bits per byte on held-out text; multiple choice by log-likelihood; bootstrap intervals; a regression check on 4-bit; contamination; alerts from measured serving numbers |

## Prerequisites

- Vol 6, Ch 6.1 and 6.2 (prefill and decode, the KV cache, batching and PagedAttention, the vLLM measurements this volume builds on) and Python with `asyncio`.
- An NVIDIA GPU with at least 12 GB for the numbers in the book; a free 16 GB Kaggle or Colab T4 should also run Lab 7.1 because its memory settings are fractions of the card, but this book did not run one. Without a GPU the first build step of Lab 7.1 (a queue by hand) still runs.

## The serving model

Every measurement in Vols 6 and 7 uses one open model, **Qwen2.5-1.5B-Instruct** (Apache-2.0, no login), pinned to one revision so everybody loads the same weights; its shape is in `data/models.json` and in Ch 6.1.

## Versions

Lab 7.1 was run on an RTX 3060 12 GB (driver 580, CUDA 13.0) with vLLM 0.34.0 in float16; its "Versions tested" line gives the exact versions. Anything this volume says about several GPUs working together is labelled *not run here*: the book has one GPU.
