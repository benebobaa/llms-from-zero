# Glossary and References

Terms used in every volume, with the chapter that explains each one. The [Field Guide](../field-guide/index.html) gives every concept its own card.

| Term | Meaning | Where |
| --- | --- | --- |
| ablation | switching part of a trained model off to see what it was doing | Ch 3.4 |
| activation checkpointing | keeping only each block's input in the forward pass and recomputing the rest during backward | Ch 5.1 |
| activation function | the function applied to a neuron's weighted sum, such as the sigmoid (Ch 1.1) or ReLU | Ch 1.3 |
| AdamW | the optimizer most LLMs use: per-weight step sizes from running gradient averages, plus decoupled weight decay | Ch 3.3, Ch 5.1 |
| all-reduce | a collective operation that leaves the sum (or mean) of every worker's tensor on every worker | Ch 5.3 |
| arithmetic intensity | FLOP done per byte moved to or from memory; decides which roof limits a kernel | Ch 4.1 |
| attention | each token builds its output as a weighted average of earlier tokens' values, weighted by query-key match | Ch 3.1 |
| attention head | one of the parallel attention computations inside a multi-head attention layer | Ch 3.1, Ch 3.4 |
| backpropagation | the algorithm that computes every weight's gradient in one backward pass | Ch 1.2 |
| base model | a model after pretraining only: it continues text rather than answering | Ch 5.4 |
| bfloat16 (bf16) | a 16-bit float with float32's 8-bit exponent: the same range, less precision | Ch 5.1 |
| bias | the number added to a neuron's weighted sum, independent of the inputs | Ch 1.1 |
| binary cross-entropy | the loss for yes/no predictions: −[y·log p + (1−y)·log(1−p)], averaged | Ch 1.1 |
| bits per byte | a model's total surprise on a text in bits, divided by the text's bytes; comparable across tokenizers | Ch 7.3 |
| bootstrap | estimating an error bar by recomputing a score on many resamples, drawn with replacement, of your own results | Ch 7.3 |
| BPE (byte-pair encoding) | builds a tokenizer by repeatedly merging the most frequent pair of neighbouring tokens | Ch 2.1 |
| bytes per token | how much text one token covers on average; higher means shorter sequences | Ch 2.1 |
| capacity | the request rate a server sustains while meeting a latency target | Ch 7.2 |
| causal mask | sets scores for future positions to −∞ before softmax, so a token cannot see what comes after it | Ch 3.1 |
| chat template | the text format that marks system, user and assistant turns, with special tokens the model was trained on | Ch 5.4 |
| chunked prefill | splitting a long prompt's prefill into pieces mixed with other users' decode steps | Ch 6.2 |
| coalescing | neighbouring threads reading neighbouring addresses, so one memory transaction serves a whole warp | Ch 4.2 |
| compute-optimal (Chinchilla) | the split of a fixed compute budget between model size and tokens that gives the lowest loss | Ch 5.2 |
| contamination | test questions or answers that appear in the training data, so a score measures memory | Ch 7.3 |
| context window | the maximum number of tokens the model reads at once (T) | Ch 3.2, Ch 3.3 |
| continuous batching | adding and removing requests from the running batch at every decode step | Ch 6.2 |
| cosine similarity | the dot product of two vectors divided by both lengths: +1 same direction, 0 unrelated | Ch 2.2 |
| cost per million tokens | hourly price of the machine ÷ (3,600 × tokens per second) × 1,000,000 | Ch 7.2 |
| cross-entropy | the loss −log p of the true next token, averaged over predictions | Ch 2.3 |
| data parallelism (DDP) | every GPU holds the whole model and a slice of the batch; gradients are averaged with an all-reduce | Ch 5.3 |
| decision boundary | where a classifier is exactly undecided; a straight line for one neuron | Ch 1.1 |
| decode | the inference phase that produces the reply one token per step | Ch 0.1, Vol 6 |
| distributional hypothesis | words used in similar contexts get similar meanings (and similar embeddings) | Ch 2.2 |
| DPO | direct preference optimisation: a classification loss on chosen against rejected answers, no reward model | Ch 5.4 |
| embedding | the list of numbers that stands for a token inside the model | Ch 0.1, Vol 2 |
| embedding table | the [V, d] matrix with one learned row per token; lookup picks a row | Ch 2.2 |
| FlashAttention | exact attention computed in on-chip tiles, never writing the T × T score matrix to GPU memory | Ch 4.3 |
| FLOP | one floating-point operation (a multiply or an add); FLOP/s measures speed | Ch 0.1 |
| fusion | doing several operations in one kernel so intermediate results never go back to GPU memory | Ch 4.1, Ch 4.3 |
| GDDR, HBM | two kinds of GPU memory; HBM (stacked, on data-centre GPUs) has far more bandwidth | Ch 0.1 |
| graceful shutdown | stopping a server only after the requests in flight have finished | Ch 7.1 |
| gradient | how fast the loss changes when one weight changes, and in which direction | Ch 1.1 |
| gradient accumulation | summing gradients over several micro-batches before one optimizer step, to fit a large batch | Ch 5.1 |
| health check | an endpoint that says the process answers; it does not say users are served well | Ch 7.1 |
| hyperparameter | a setting you choose rather than one the model learns, such as the learning rate | Ch 1.1 |
| induction head | an attention head that finds an earlier copy of the current token and predicts what followed it | Ch 3.4 |
| inference | using a trained model to produce output; no weights change | Ch 0.1 |
| kernel | a function that runs on the GPU, launched over a grid of thread blocks | Ch 4.2 |
| knee | the request rate where latency stops rising slowly and starts rising steeply | Ch 7.1 |
| KV cache | the stored keys and values of earlier tokens, so decode computes only the new token's | Ch 6.1 |
| LayerNorm | rescales each token's vector to mean 0 and variance 1, then applies a learned scale and shift | Ch 3.2 |
| learning rate | how big a step each weight takes against its gradient | Ch 1.1 |
| logit | the raw score a model gives each possible next token, before softmax | Ch 0.1, Ch 2.3 |
| logit lens | applying the output layer to an intermediate layer to read the prediction as it forms | Ch 3.4 |
| LoRA | fine-tuning that freezes W and trains a low-rank add-on B·A, a few million numbers instead of all | Ch 5.4 |
| loss | one number measuring how wrong the model's predictions are | Ch 1.1 |
| loss mask | labels set to −100 so the loss ignores the prompt and learns only the answer | Ch 5.4 |
| loss scaling | multiplying the loss before backward so small float16 gradients do not round to zero | Ch 5.1 |
| master weights | a float32 copy of the weights that the optimizer updates, so tiny steps are not lost | Ch 5.1 |
| matrix multiplication | the core operation of neural networks; 2n³ FLOP for two n × n matrices | Ch 0.1 |
| merge | one BPE step: a frequent pair of tokens becomes a new token | Ch 2.1 |
| mixed precision | matrix multiplies and activations in 16 bits, master weights and sensitive sums in 32 bits | Ch 5.1 |
| MLP (feed-forward) | the two-layer network applied to each token separately inside every Transformer block | Ch 3.2 |
| multi-head attention | several attention computations side by side, each in a smaller space, outputs concatenated | Ch 3.1 |
| neuron | a weighted sum of inputs plus a bias, passed through an activation function | Ch 1.1 |
| one-hot vector | a vector of zeros with a single 1 at a token's index | Ch 2.2 |
| online softmax | softmax computed chunk by chunk with a running max and a rescaled running sum; exact | Ch 4.3 |
| open loop, closed loop | a load test whose arrivals follow a clock, against one whose users wait for each answer before sending again | Ch 7.1 |
| OpenAI-compatible API | the HTTP and JSON interface most model servers speak: /v1/completions and /v1/chat/completions | Ch 7.1 |
| PagedAttention | storing the KV cache in fixed-size blocks, like virtual-memory pages, so memory is not reserved in advance | Ch 6.2 |
| parameters, weights | the learned numbers of a model, saved as its weights file | Ch 0.1, Ch 1.1 |
| PCA | projects many-dimensional points onto the directions where they spread most, to draw them | Ch 2.2 |
| percentile (p50, p95, p99) | the value below which that share of requests falls; p99 is what the slowest 1 % wait for | Ch 7.1 |
| perplexity | e raised to the loss: how many tokens the model is effectively choosing between | Ch 2.3 |
| pipeline parallelism | putting different layers on different GPUs and passing activations along; idle time is the bubble | Ch 5.3 |
| positional embedding, RoPE | how the model knows token order: a learned vector per position, or rotating query and key by position | Ch 3.2 |
| prefill | the inference phase that processes the whole prompt in one pass | Ch 0.1, Vol 6 |
| prefix caching | reusing the KV cache of a prompt prefix that an earlier request already computed | Ch 6.2 |
| probe | a small classifier trained on a layer's activations to test what information they hold | Ch 3.4 |
| quantization | storing weights in fewer bits (8, 4) to save memory and bandwidth | Ch 0.1, Vol 6 |
| query, key, value | three vectors per token: the query asks, keys are matched against it, values are what gets averaged | Ch 3.1 |
| regression check | a rule run on every new build: compare with the baseline against a margin fixed in advance | Ch 7.3 |
| residual connection | adds a sublayer's input to its output, giving gradients a direct path through deep stacks | Ch 3.2 |
| RLHF | training on human preferences with a reward model and reinforcement learning (PPO) | Ch 5.4 |
| roofline | attainable FLOP/s = min(peak FLOP/s, intensity × bandwidth); the ridge point is where the two roofs meet | Ch 4.1 |
| sampling | choosing the next token at random according to the model's probabilities | Ch 0.1, Ch 2.3 |
| scaling law | a power law that predicts a model's loss from its size, its data and the compute spent | Ch 5.2 |
| server-sent events (SSE) | a stream of `data:` lines over one HTTP response; a server sends one per generated token | Ch 7.1 |
| shared memory | on-chip memory per SM that a kernel manages itself; fast, small (up to 100 KB per SM on the 3060) | Ch 4.1, Ch 4.2 |
| sigmoid | σ(z) = 1/(1 + e^−z); squashes any number into 0 … 1 | Ch 1.1 |
| SIMT | single instruction, multiple threads: the GPU runs one instruction across a warp's 32 threads | Ch 4.1 |
| SLO (service-level objective) | a latency or error target a service promises, such as p95 time to first token under 1 s | Ch 7.1, Ch 7.3 |
| SM (streaming multiprocessor) | one of a GPU's processor blocks; the RTX 3060 has 28, each with its own registers and shared memory | Ch 4.1 |
| softmax | turns a list of scores into probabilities that add up to 1 | Ch 0.1, Ch 2.3 |
| special token | a vocabulary entry no text produces by itself, such as end-of-text | Ch 2.1 |
| speculative decoding | a small draft model proposes several tokens and the big model checks them in one pass | Ch 6.3 |
| SRAM | the small, very fast memory next to a GPU's cores | Ch 0.1, Vol 4 |
| supervised fine-tuning (SFT) | training a pretrained model on prompt-answer pairs, with the loss on the answer tokens only | Ch 5.4 |
| synchronize | waiting until a GPU has finished the work queued for it | Lab 0.1 |
| temperature | divides the logits before softmax: below 1 sharpens, above 1 flattens | Ch 2.3 |
| tensor core | GPU hardware specialised for small matrix multiplies in low precision | Ch 0.1, Vol 4 |
| tensor parallelism | splitting each layer's weight matrices across GPUs, with an all-reduce inside every layer | Ch 5.3 |
| token | a piece of text (word, part of a word, punctuation) with an ID in the vocabulary | Ch 0.1, Vol 2 |
| top-k, top-p | sampling filters that keep the k most likely tokens, or the smallest set reaching probability p | Ch 2.3 |
| TPOT | time per output token: the average gap between tokens after the first | Ch 6.1 |
| training | adjusting a model's weights to lower its loss on example data | Ch 0.1, Vol 1, Vol 5 |
| transformer | the neural-network architecture behind today's language models | Ch 0.1, Vol 3 |
| Transformer block | LayerNorm → attention → residual add, then LayerNorm → MLP → residual add | Ch 3.2 |
| Triton | a Python language for writing GPU kernels one block of data at a time | Ch 4.3 |
| TTFT | time to first token: from the request arriving until the first token is ready; mostly the prefill | Ch 6.1 |
| UTF-8 | the standard encoding that turns each character into 1 to 4 bytes | Ch 2.1 |
| utilisation | the share of a machine's capacity that real traffic fills | Ch 7.2 |
| vocabulary | the fixed list of tokens a model knows; its size is set when the tokenizer is trained | Ch 2.1 |
| warp | a group of 32 GPU threads that execute the same instruction together | Ch 4.1, Ch 4.2 |
| ZeRO, FSDP | sharding optimizer state, gradients and finally the weights across data-parallel GPUs | Ch 5.3 |

## References

All links recommended in this volume and every other: **[Library](library.html)**.
