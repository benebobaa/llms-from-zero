# Vol 4 · Why GPUs

Lab 0.1 showed a GPU multiplying matrices fifty times faster than a CPU and losing on tiny ones. This volume finds out why. It goes down to the hardware: what a GPU is made of, why most of the work in a language model is limited by memory rather than arithmetic, how to write code that runs on the GPU yourself, and how FlashAttention computes attention without ever storing the huge attention matrix.

## What you will be able to do

- Place any operation on a roofline and say whether compute or memory bandwidth limits it, using numbers you measured.
- Explain the GPU's organisation: streaming multiprocessors, warps, and the memory hierarchy from registers to GPU memory.
- Write, launch and time your own CUDA kernels, and explain why a naive matrix multiply is slow and a tiled one is fast.
- Explain how operator fusion and FlashAttention reduce the bytes moved, and measure the difference.

## Chapters

| Chapter | The question it answers | Lab |
| --- | --- | --- |
| **4.1 · Why GPUs: Compute, Memory and the Roofline** | What decides how fast a piece of GPU code can possibly run? | measure bandwidth, FLOP/s, launch cost and fusion; draw your GPU's roofline |
| 4.2 · Your First CUDA Kernels *(coming)* | What does GPU code look like, and why is a naive matrix multiply so slow? | vector add, naive and tiled matmul kernels against cuBLAS |
| 4.3 · Triton and FlashAttention *(coming)* | How can attention avoid writing its T×T matrix to memory? | a fused softmax in Triton; naive attention against FlashAttention |

## Prerequisites

- Vol 0 (the memory hierarchy and Lab 0.1's measurements) and Vol 3, Ch 3.1 (attention).
- An NVIDIA GPU: a free Kaggle or Colab notebook is enough. The book's numbers come from an RTX 3060; yours will differ, and the labs show you how to read them.

## Versions

The labs in this volume were run on an RTX 3060 (driver 580, CUDA 13.0) with Python 3.12 and PyTorch 2.15.0+cu132. Each lab states its exact "Versions tested" line.
