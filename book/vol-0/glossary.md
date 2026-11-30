# Glossary and References

Terms used in Vol 0 to Vol 2, with the chapter that explains each one. The Field Guide will give every concept its own card.

| Term | Meaning | Where |
| --- | --- | --- |
| activation function | the function applied to a neuron's weighted sum, such as the sigmoid | Ch 1.1 |
| backpropagation | the algorithm that computes every weight's gradient in one backward pass | Ch 1.2 |
| bias | the number added to a neuron's weighted sum, independent of the inputs | Ch 1.1 |
| binary cross-entropy | the loss for yes/no predictions: −[y·log p + (1−y)·log(1−p)], averaged | Ch 1.1 |
| BPE (byte-pair encoding) | builds a tokenizer by repeatedly merging the most frequent pair of neighbouring tokens | Ch 2.1 |
| bytes per token | how much text one token covers on average; higher means shorter sequences | Ch 2.1 |
| cosine similarity | the dot product of two vectors divided by both lengths: +1 same direction, 0 unrelated | Ch 2.2 |
| cross-entropy | the loss −log p of the true next token, averaged over predictions | Ch 2.3 |
| decision boundary | where a classifier is exactly undecided; a straight line for one neuron | Ch 1.1 |
| decode | the inference phase that produces the reply one token per step | Ch 0.1, Vol 6 |
| distributional hypothesis | words used in similar contexts get similar meanings (and similar embeddings) | Ch 2.2 |
| embedding | the list of numbers that stands for a token inside the model | Ch 0.1, Vol 2 |
| embedding table | the [V, d] matrix with one learned row per token; lookup picks a row | Ch 2.2 |
| FLOP | one floating-point operation (a multiply or an add); FLOP/s measures speed | Ch 0.1 |
| GDDR, HBM | two kinds of GPU memory; HBM (stacked, on data-centre GPUs) has far more bandwidth | Ch 0.1 |
| gradient | how fast the loss changes when one weight changes, and in which direction | Ch 1.1 |
| hyperparameter | a setting you choose rather than one the model learns, such as the learning rate | Ch 1.1 |
| inference | using a trained model to produce output; no weights change | Ch 0.1 |
| learning rate | how big a step each weight takes against its gradient | Ch 1.1 |
| logit | the raw score a model gives each possible next token, before softmax | Ch 0.1, Ch 2.3 |
| loss | one number measuring how wrong the model's predictions are | Ch 1.1 |
| matrix multiplication | the core operation of neural networks; 2n³ FLOP for two n × n matrices | Ch 0.1 |
| merge | one BPE step: a frequent pair of tokens becomes a new token | Ch 2.1 |
| neuron | a weighted sum of inputs plus a bias, passed through an activation function | Ch 1.1 |
| one-hot vector | a vector of zeros with a single 1 at a token's index | Ch 2.2 |
| parameters, weights | the learned numbers of a model, saved as its weights file | Ch 0.1, Ch 1.1 |
| PCA | projects many-dimensional points onto the directions where they spread most, to draw them | Ch 2.2 |
| perplexity | e raised to the loss: how many tokens the model is effectively choosing between | Ch 2.3 |
| prefill | the inference phase that processes the whole prompt in one pass | Ch 0.1, Vol 6 |
| quantization | storing weights in fewer bits (8, 4) to save memory and bandwidth | Ch 0.1, Vol 6 |
| sampling | choosing the next token at random according to the model's probabilities | Ch 0.1, Ch 2.3 |
| sigmoid | σ(z) = 1/(1 + e^−z); squashes any number into 0 … 1 | Ch 1.1 |
| softmax | turns a list of scores into probabilities that add up to 1 | Ch 0.1, Ch 2.3 |
| special token | a vocabulary entry no text produces by itself, such as end-of-text | Ch 2.1 |
| SRAM | the small, very fast memory next to a GPU's cores | Ch 0.1, Vol 4 |
| synchronize | waiting until a GPU has finished the work queued for it | Lab 0.1 |
| temperature | divides the logits before softmax: below 1 sharpens, above 1 flattens | Ch 2.3 |
| tensor core | GPU hardware specialised for small matrix multiplies in low precision | Ch 0.1, Vol 4 |
| token | a piece of text (word, part of a word, punctuation) with an ID in the vocabulary | Ch 0.1, Vol 2 |
| top-k, top-p | sampling filters that keep the k most likely tokens, or the smallest set reaching probability p | Ch 2.3 |
| training | adjusting a model's weights to lower its loss on example data | Ch 0.1, Vol 1, Vol 5 |
| transformer | the neural-network architecture behind today's language models | Ch 0.1, Vol 3 |
| UTF-8 | the standard encoding that turns each character into 1 to 4 bytes | Ch 2.1 |
| vocabulary | the fixed list of tokens a model knows; its size is set when the tokenizer is trained | Ch 2.1 |

## References

All links recommended in this volume and every other: **[Library](library.html)**.
