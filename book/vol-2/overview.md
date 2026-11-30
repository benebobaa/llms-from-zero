# Vol 2 · Language as Numbers

Neural networks only multiply and add numbers, so every language model begins and ends at a boundary between text and arithmetic. This volume builds both ends: turning strings into token IDs and embedding vectors on the way in, and turning raw vocabulary scores back into probabilities, a training loss, and sampled text on the way out.

## What you will be able to do

- Build a byte-pair tokenizer from scratch and explain why some languages (such as Indonesian) cost more tokens per word than English.
- Explain how embedding tables turn token IDs into vectors whose geometry reflects usage, and inspect an embedding map yourself.
- Compute numerically stable softmax, log-softmax, cross-entropy loss, perplexity, and the `p − onehot` gradient by hand and match PyTorch's `F.cross_entropy`.
- Control next-token generation with temperature, top-k and top-p, and diagnose the classic vocabulary-layer failures (`float16` overflow, double softmax, repetition loops, and word salad).

## Chapters

| Chapter | The question it answers | Lab |
| --- | --- | --- |
| **2.1 · Tokens** | How does raw text become integers, and why does vocabulary size matter? | build a byte-pair tokenizer; measure Indonesian vs English token counts |
| **2.2 · Embeddings** | How does a token ID become a vector that carries meaning? | train word vectors and map their neighbours |
| **2.3 · Softmax, Cross-Entropy and Sampling** | How do 50,257 raw scores become a training loss and a chosen next token? | build stable softmax, cross-entropy and sampling; measure GPT-2's repetition loops |

## Prerequisites

- Vol 1: neurons, losses, gradients, backpropagation, and basic PyTorch tensors.
- Python: functions, loops, and NumPy or PyTorch arrays.
- Maths: exponentials and logarithms (`e^x`, natural `log`) and basic probability; everything beyond high-school maths is taught inside the chapters.

## Versions

Labs in this volume run on a laptop (CPU or Apple GPU) with Python 3.12, PyTorch 2.15 and `tiktoken`; Lab 2.3 also loads GPT-2 small. Each lab states its exact "Versions tested" line.
