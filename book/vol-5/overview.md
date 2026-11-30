# Vol 5 · Training at Scale

Vol 3 trained a tiny GPT on one GPU in minutes. Real language models are trained the same way, with the same loop, but at a size where nothing fits: not the memory, not the compute, not the number of GPUs one machine holds. This volume is about what changes when you scale the loop up: where training memory goes and how to shrink it, how to choose a model size for a compute budget before you spend it, how the work is split across many GPUs, and how a model that only continues text is trained into an assistant that answers.

## What you will be able to do

- Account for every byte of training memory (weights, gradients, optimizer state, activations) and cut it with mixed precision, gradient accumulation and activation checkpointing, measuring the cost of each.
- Fit a scaling law to your own training runs, predict the loss of a model you have not trained yet, and check the prediction.
- Explain data, tensor and pipeline parallelism and the ZeRO stages, and run each of them as real processes on a laptop.
- Explain how instruction tuning and preference training turn a predictor into an assistant, and fine-tune a model with LoRA on one small GPU.

## Chapters

| Chapter | The question it answers | Lab |
| --- | --- | --- |
| **5.1 · The Training Loop at Scale** | A model that fits for inference often cannot be trained on the same GPU. Where does the memory go, and what makes it fit? | measure static memory and activations; compare fp32, bf16, accumulation and checkpointing; find the largest batch |
| **5.2 · Scaling Laws** | With a fixed compute budget, should you train a bigger model on less data or a smaller one on more? | train six sizes, fit a line, predict a held-back size, count FLOPs |
| **5.3 · Many GPUs** | A frontier model fits on no single GPU. How is the work split across thousands? | a ring all-reduce by hand, DDP, ZeRO-1, FSDP and tensor parallelism as CPU processes |
| 5.4 · From Predictor to Assistant *(coming)* | What training turns a text predictor into an assistant, and how do you fine-tune on one small GPU? | instruction tuning and LoRA |

## Prerequisites

- Vol 1 (gradients and the training loop), Vol 3 (the Transformer and the tiny GPT you trained) and Vol 4, Ch 4.1 (compute against memory bandwidth).
- Labs 5.1 and 5.2 want an NVIDIA GPU: a free Kaggle or Colab T4 is enough, and each lab has a smaller setting for a laptop. Lab 5.3 runs on any laptop with four or more CPU cores.

## Versions

Labs 5.1 and 5.2 were run on an RTX 3060 12 GB with Python 3.12 and PyTorch 2.15.0+cu132; Lab 5.3 ran as CPU processes on an Apple M1. Each lab states its exact "Versions tested" line. Anything this hardware cannot do (FP8 training, NVLink, a real multi-GPU cluster) is marked *not run here* with its source.
