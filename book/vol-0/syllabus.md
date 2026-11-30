# Syllabus

One chapter is one teaching week: about 2 hours of theory, 3 to 4 hours of lab, and 1 hour of review. The whole book is about 24 weeks. A one-semester course can take Vol 0 to 4 and Vol 6, and leave Vol 5 and 7 for self-study.

Chapters not yet written are marked *(coming)*; the list may still change while the book is written.

| Week | Chapter | You will build | Runs on |
| --- | --- | --- | --- |
| 1 | 0.1 · From Silicon to a Chat Reply | a notebook that measures your processors | laptop, optional free GPU |
| 2 | 1.1 · A Single Neuron | a neuron that learns, and three ways to break it | laptop |
| 3 | 1.2 · Gradients and Backpropagation *(coming)* | a tiny automatic-differentiation engine | laptop |
| 4 | 1.3 · Layers and PyTorch *(coming)* | a network that solves the pattern one neuron cannot | laptop |
| 5 | 2.1 · Tokens *(coming)* | a byte-pair tokenizer; why Indonesian costs more tokens | laptop |
| 6 | 2.2 · Embeddings *(coming)* | word vectors and a map of their meanings | laptop |
| 7 | 2.3 · Softmax, Cross-Entropy and Sampling *(coming)* | a next-token predictor with temperature | laptop |
| 8 | 3.1 · Attention *(coming)* | attention by hand, then as matrices | laptop |
| 9 | 3.2 · The Transformer Block *(coming)* | a full block with residuals and normalisation | laptop |
| 10 | 3.3 · A Tiny GPT *(coming)* | a GPT trained on TinyStories | laptop |
| 11 | 3.4 · What Did the Model Learn? *(coming)* | probes and attention maps of your own model | laptop |
| 12 | 4.1 · Why GPUs *(coming)* | the roofline of your GPU | free GPU |
| 13 | 4.2 · CUDA *(coming)* | your first GPU kernel | free GPU |
| 14 | 4.3 · Triton and FlashAttention *(coming)* | a fused kernel, measured against PyTorch | free GPU |
| 15 | 5.1 · The Training Loop at Scale *(coming)* | mixed precision, gradient accumulation, checkpointing | free GPU |
| 16 | 5.2 · Scaling Laws *(coming)* | your own small scaling curve | laptop / free GPU |
| 17 | 5.3 · Many GPUs *(coming)* | data parallel training as several processes | laptop |
| 18 | 5.4 · From Predictor to Assistant *(coming)* | instruction tuning and LoRA on a small model | free GPU |
| 19 | 6.1 · Prefill, Decode and the KV Cache *(coming)* | a KV cache, and its memory measured | free GPU |
| 20 | 6.2 · Batching and PagedAttention *(coming)* | throughput versus batch size | free GPU |
| 21 | 6.3 · Quantization and Speculative Decoding *(coming)* | a 4-bit model, quality and speed measured | free GPU |
| 22 | 7.1 · Serving a Real Model *(coming)* | vLLM serving an open model, load-tested | free GPU |
| 23 | 7.2 · Capacity and Cost *(coming)* | a cost-per-million-tokens calculation from measurements | free GPU |
| 24 | 7.3 · Observability and Evals *(coming)* | dashboards for TTFT and tokens/s; a model eval | free GPU |
