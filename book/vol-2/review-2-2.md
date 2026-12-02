# Review 2.2 · Embeddings

Answer in writing, in your own words. Hints are below each question; answers are in the Instructor Companion, not here. Questions marked **(lab)** need your Lab 2.2 notebook.

## Questions

**1. Concept.** A colleague says "the token IDs 2576 (`" girl"`) and 2933 (`" boy"`) are close, so the model knows girls and boys are alike". What is wrong with that, and what do we feed the network instead?

> Hint: ask what multiplying an ID by a weight would mean for ID 5000 versus ID 2500, and whether the order of IDs was chosen by meaning.

**2. Trace.** A table `E` has shape `[3, 2]` with rows `a = [1, 0]`, `b = [0, 2]` and `c = [3, 4]`. Compute `onehot(c) · E` by writing out the sums, and say how many multiplications are by zero. Then compute the cosine similarity of `b` and `c`.

> Hint: for `c` the one-hot vector is `[0, 0, 1]`. The cosine needs `b · c`, `|b|` and `|c|`; the length of `c` is a classic 3-4-5 triangle.

**3. Read this diagram.** In the PCA picture of the 200 most frequent tokens, find the first names. Are they close together? Then read the axis labels or the caption: how much of the total spread do the two axes carry, and what does that tell you about how much the picture can be trusted?

> Hint: two directions out of 32 cannot show everything. A projection can only shrink distances, so two tokens far apart in the picture are at least as far apart in the full space. Can two tokens that are close in the picture be far apart in the full space?

**4. Concept.** One gradient step on a batch changes only some rows of the embedding table. Which rows, and why? What follows for a token that occurs only twice in the whole training text?

> Hint: think of the table as a layer whose input is a one-hot vector, and ask what the gradient is for a weight whose input is 0.

**5. Debug (lab).** In failure playground 14a the table is frozen at random and the loss still falls, to a worse value than with the learned table. Find the one thing in `train()` that makes the table frozen, say what the layers above the table can still learn, and what they cannot.

> Hint: look at the list of parameters handed to the optimiser. Compare `nearest(frozen, " girl")` with the "before training" list; what does it tell you about the rows?

**6. Debug (lab).** In 14b, `d = 1` trains without errors but ends at a higher loss. Using `d-sweep.csv`, name the `d` at which doubling the table stops paying for itself in your judgement, and justify it with numbers from the table. What does the gap between the train and validation columns do as `d` grows, and how much of it would you call overfitting? Check `gap-check.csv` before you answer.

> Hint: compute the improvement from each doubling (`d = 1 → 2`, `2 → 4`, ...) and compare it with the extra weights it costs. For the gap, ask which validation windows the reported loss uses, how the reported train loss is averaged, and what the gap becomes when both are measured on the final weights over all windows.

**7. Debug (lab).** In 14c, the neighbours by raw dot product look alike for different words. Say what a dot product measures that cosine does not, and use the printed correlation between a vector's length and the logarithm of its token's count (tokens seen at least 20 times) to explain why frequent tokens turn up.

> Hint: for fixed directions, doubling one vector doubles its dot product with everything. The cosine divides by both lengths; what is left?

**8. Design.** You need an embedding table for a vocabulary of 128,256 tokens with `d = 4,096`, stored in 16-bit numbers (2 bytes each). How many bytes is the table? Would you expect the output layer, which turns a vector of size 4,096 into 128,256 scores, to have the same number of weights, and what trick lets a model store them only once?

> Hint: multiply `V × d × 2`. The output matrix has shape `[d, V]`. Ask whether the two matrices could be the same one, and what each row would have to do in both jobs.

## Checkable lab outputs

Compare these with your notebook before you move on:

- one-hot distance between any two different words: `1.4142`; lookup versus matrix product: max difference `0.0`
- vocabulary used `V = 8,343`; unigram validation loss `5.9310`; `log V = 9.0292`
- one SGD step on a batch of 512 windows changes `539` of `8,343` rows (the number of distinct tokens in the batch)
- validation loss after 2,000 steps (`d = 32`, `k = 3`): `3.7812`
- frozen random table: validation loss `4.6270`; `d = 1`: `4.9386`
- PCA of the 200 most frequent tokens: the first two directions carry `16.8 %` of the variation
- analogies: `4` of `8` correct at rank 1 (`3` of `8` if the rows are not scaled to length 1 first)
- train-validation gap on the same footing (`gap-check.csv`): `-0.0434` at `d = 1`, `+0.1231` at `d = 32`, `+0.1684` at `d = 64`; the table's `0.4105` at `d = 64` is measured on the first 10,000 validation windows
