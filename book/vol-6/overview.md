# Vol 6 · Inference

Vol 4 showed that a GPU spends most of its time waiting for memory, not doing arithmetic. This volume applies that to the thing the whole book has been heading for: a trained model answering a request. It follows one request from the first token to the last, finds what the model has to remember between steps, and works out how many users one GPU can serve before its memory runs out, with numbers you measure on a real open model.

## What you will be able to do

- Say why the first token of a request and every later token are slow for different reasons, and predict both from the model's size and the GPU's bandwidth.
- Write the text-generation loop by hand, with and without a KV cache, and show that they produce the same tokens.
- Compute the size of a model's KV cache from its configuration, and predict how many sequences fit in a given amount of GPU memory before you run anything.
- Read a profile of one decode step and say which part is the GPU's work and which is the Python loop's.

## Chapters

| Chapter | The question it answers | Lab |
| --- | --- | --- |
| **6.1 · Prefill, Decode and the KV Cache** | Why is the first token slow, what does the model remember between steps, and why does a server run out of memory with fewer than eighty conversations of 4,096 tokens? | write the generation loop by hand; measure time per token, time to first token, decode against the bandwidth ceiling, and the cache's bytes against the formula |
| **6.2 · Batching, Scheduling and PagedAttention** | How can one GPU serve hundreds of users when each carries its own cache? | batch the hand loop; build a paged cache; measure vLLM against the number of users, then break it |
| **6.3 · Quantization and Speculative Decoding** | How can the same model use fewer bytes per number, and produce more than one token per pass over the weights? | quantize a matrix by hand; load the model in 16, 8 and 4 bits and measure memory, perplexity and speed; write speculative decoding with a real draft and target |

## Prerequisites

- Vol 4, Ch 4.1 (arithmetic intensity, the roofline and the bandwidth and FLOP/s measurements this volume reuses) and Vol 3, Ch 3.1 (attention: queries, keys and values).
- An NVIDIA GPU with at least 8 GB: a free Kaggle or Colab T4 is enough. Without a GPU the lab's code still runs on the CPU with the 0.5 B sibling of the model and small sizes; the bandwidth and launch-overhead measurements are a GPU story.

## The serving model

Every measurement in Vols 6 and 7 uses one open model, **Qwen2.5-1.5B-Instruct** (Apache-2.0, no login), pinned to one revision so everybody loads the same weights. Its shape and the revisions of the larger models used in the arithmetic are listed in the chapter.

## Versions

Lab 6.1 was run on an RTX 3060 12 GB (driver 580, CUDA 13.0) with Python 3.12, PyTorch 2.15.0+cu132 and transformers 5.24.1, in float16. Its "Versions tested" line gives the exact versions. The book did not run a T4: where a T4 is mentioned, it is a published specification, labelled as such.
