# Serving on several GPUs

## What and why

Tensor parallelism cuts every weight matrix into `N` slices, one per GPU, so each card reads only `1/N` of the weights per decode step. Not run here: the book has one GPU, so every number on this card is arithmetic from published model configurations. Each GPU computes its slice for every token, then the GPUs add their partial results with an **all-reduce** (every GPU ends up holding the sum), twice per layer. So the weight-read time shrinks about `N`-fold, but each layer pays for communication, and the link between the cards decides how much of the gain survives. `N` must divide the number of **query heads**, the attention heads that ask the questions.

## Diagram

{{diagram ../../vol-7/diagrams/ch-7-1-01.jsx | Ch 7.1 at a glance: a service is a queue in front of a GPU, with tensor parallelism across GPUs marked as not run here}}

## Minimal example

Arithmetic from `data/lab-7-1-serve/tp-arithmetic.csv` (Llama-3-70B: `80` layers, hidden size `8192`):

```python
weights_per_gpu_gb = 141.11 / N                  # float16: parameters x 2 bytes
# N = 8  ->  17.64 GB per GPU
allreduce_bytes = 2 * 80 * 64 * 8192 * 2         # 2 per layer x layers x 64 tokens x hidden x 2 bytes
# = 167.8 MB per 64-token step
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `1.54 GB` | Qwen2.5-1.5B weights per GPU at `N = 2` (float16) | Ch 7.1, `data/lab-7-1-serve/tp-arithmetic.csv` |
| `14,336 B` | its KV cache per token per GPU at `N = 2` | Ch 7.1, `data/lab-7-1-serve/tp-arithmetic.csv` |
| `35.28 GB` / `17.64 GB` | Llama-3-70B weights per GPU at `N = 4` / `N = 8` | Ch 7.1, `data/lab-7-1-serve/tp-arithmetic.csv` |
| `81,920 B` / `40,960 B` | Llama-3-70B KV cache per token per GPU at `N = 4` / `N = 8` | Ch 7.1, `data/lab-7-1-serve/tp-arithmetic.csv` |
| `167.8 MB` | all-reduce payload per 64-token step for Llama-3-70B | Ch 7.1, `data/lab-7-1-serve/tp-arithmetic.csv` |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| `N = 8` is refused for Qwen2.5-1.5B | It has `12` query heads, and `12` does not divide by `8` | Pick an `N` that divides the query heads |
| Less speed-up than `N`-fold | Every layer pays an all-reduce, and the link between the cards decides the cost | Measure on your link; this book did not run it |
| KV cache per token does not shrink past `N = 2`: `14,336 B` at `N = 4` too | `N` exceeds the `2` KV heads, so each GPU keeps a copy of a head | Do not expect memory savings beyond `N` equal to the KV heads |

## Related

- [Tensor and pipeline parallelism](tensor-and-pipeline-parallelism.html)
- [The KV cache](the-kv-cache.html)
- [Batching and continuous batching](batching-and-continuous-batching.html)
- [Ch 7.1 · Serving a Real Model](../vol-7/ch-7-1.html)
- [Lab 7.1](../vol-7/lab-7-1.html)
