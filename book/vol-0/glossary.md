# Glossary and References

Terms used in Vol 0 and Vol 1, with the chapter that explains each one. The Field Guide will give every concept its own card.

| Term | Meaning | Where |
| --- | --- | --- |
| activation function | the function applied to a neuron's weighted sum, such as the sigmoid | Ch 1.1 |
| backpropagation | the algorithm that computes every weight's gradient in one backward pass | Ch 1.2 |
| bias | the number added to a neuron's weighted sum, independent of the inputs | Ch 1.1 |
| binary cross-entropy | the loss for yes/no predictions: −[y·log p + (1−y)·log(1−p)], averaged | Ch 1.1 |
| decision boundary | where a classifier is exactly undecided; a straight line for one neuron | Ch 1.1 |
| decode | the inference phase that produces the reply one token per step | Ch 0.1, Vol 6 |
| embedding | the list of numbers that stands for a token inside the model | Ch 0.1, Vol 2 |
| FLOP | one floating-point operation (a multiply or an add); FLOP/s measures speed | Ch 0.1 |
| GDDR, HBM | two kinds of GPU memory; HBM (stacked, on data-centre GPUs) has far more bandwidth | Ch 0.1 |
| gradient | how fast the loss changes when one weight changes, and in which direction | Ch 1.1 |
| hyperparameter | a setting you choose rather than one the model learns, such as the learning rate | Ch 1.1 |
| inference | using a trained model to produce output; no weights change | Ch 0.1 |
| learning rate | how big a step each weight takes against its gradient | Ch 1.1 |
| logit | the raw score a model gives each possible next token, before softmax | Ch 0.1, Ch 2.3 |
| loss | one number measuring how wrong the model's predictions are | Ch 1.1 |
| matrix multiplication | the core operation of neural networks; 2n³ FLOP for two n × n matrices | Ch 0.1 |
| neuron | a weighted sum of inputs plus a bias, passed through an activation function | Ch 1.1 |
| parameters, weights | the learned numbers of a model, saved as its weights file | Ch 0.1, Ch 1.1 |
| prefill | the inference phase that processes the whole prompt in one pass | Ch 0.1, Vol 6 |
| quantization | storing weights in fewer bits (8, 4) to save memory and bandwidth | Ch 0.1, Vol 6 |
| sampling | choosing the next token at random according to the model's probabilities | Ch 0.1, Ch 2.3 |
| sigmoid | σ(z) = 1/(1 + e^−z); squashes any number into 0 … 1 | Ch 1.1 |
| softmax | turns a list of scores into probabilities that add up to 1 | Ch 0.1, Ch 2.3 |
| SRAM | the small, very fast memory next to a GPU's cores | Ch 0.1, Vol 4 |
| synchronize | waiting until a GPU has finished the work queued for it | Lab 0.1 |
| tensor core | GPU hardware specialised for small matrix multiplies in low precision | Ch 0.1, Vol 4 |
| token | a piece of text (word, part of a word, punctuation) with an ID in the vocabulary | Ch 0.1, Vol 2 |
| training | adjusting a model's weights to lower its loss on example data | Ch 0.1, Vol 1, Vol 5 |
| transformer | the neural-network architecture behind today's language models | Ch 0.1, Vol 3 |

## References

All links recommended in this volume and every other: **[Library](library.html)**.
