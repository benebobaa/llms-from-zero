# Vol 3 · The Transformer

Vol 2 turned text into token IDs and vectors, and scores back into probabilities. This volume builds the machine in between: attention, the transformer block, and a complete GPT that you train yourself on children's stories. Then it opens the trained model up and asks what it actually learned.

## What you will be able to do

- Compute attention by hand, explain queries, keys and values, and say why the causal mask and the `√d_k` scaling are there.
- Build a transformer block from linear layers and explain what residual connections, layer normalisation and position information each fix.
- Train a small GPT end to end, read its train and validation curves, and generate text from it.
- Look inside a trained model with attention maps, ablations, probes and the logit lens, and tell what the evidence does and does not show.

## Chapters

| Chapter | The question it answers | Lab |
| --- | --- | --- |
| **3.1 · Attention** | How can each token look at every earlier token and decide, per sentence, which ones matter? | attention by hand, then as matrices; time and memory against sequence length |
| **3.2 · The Transformer Block** | What else does a block need so that dozens of them can be stacked and still train? | a block from linear layers; residuals and LayerNorm measured with depth |
| **3.3 · A Tiny GPT** | Can you train a GPT yourself that writes children's stories? | a 3.3 M-parameter GPT on TinyStories, on a laptop and on a GPU |
| **3.4 · What Did the Model Learn?** | What can we actually see inside the trained model? | attention patterns, an induction test, probes and the logit lens on your own GPT |

## Prerequisites

- Vol 1 (backpropagation, layers, PyTorch) and Vol 2 (tokens, embeddings, softmax and cross-entropy).
- A laptop is enough for every lab. Ch 3.3's longer reference run is faster on a free cloud GPU.

## Versions

Labs in this volume were run with Python 3.12 and PyTorch 2.15 on an Apple M1 laptop and, for Ch 3.3's reference run, on an RTX 3060. Each lab states its exact "Versions tested" line.
