# Review 2.1 · Tokens

Answer in writing, in your own words. Hints are below each question; answers are in the Instructor Companion, not here. Questions marked **(lab)** need your Lab 2.1 notebook.

## Questions

**1. Concept.** The bytes of `é` in UTF-8 are `c3 a9`. Explain, using this example, why a tokenizer whose vocabulary contains the 256 byte values can encode any string, and what it costs for text that is mostly non-English characters.

> Hint: how many bytes do `a`, `é`, `日` and an emoji need? What does a tokenizer with 256 entries do when it has no merge for them?

**2. Trace.** Corpus: `hug` 10 times, `pug` 5 times, `pun` 12 times, `bun` 4 times, `hugs` 5 times, each word written as a list of bytes. Do the first three byte-pair merges by hand: which pair is merged, how often does it occur, and what is the new token? Then encode the unseen word `bugs`.

> Hint: count neighbouring pairs inside each word, multiplied by how often the word occurs. After a merge, rewrite every word before you count again. Encoding applies the merges in the order they were learned.

**3. Concept.** Why are `" the"`, `"the"` and `"The"` three different tokens, and what does a model lose or gain by treating them as unrelated IDs?

> Hint: look at how the pre-splitting pattern treats a space, and where a word without a leading space appears in real text.

**4. Read this diagram.** In the chart of tokens per word, English against Indonesian for five tokenizers, find the tokenizer with the smallest gap. Read off the two values and say what the ratio means for the price of the same content and for how much fits in a 4,096-token context window.

> Hint: the two texts say the same thing, so the price ratio is total Indonesian tokens ÷ total English tokens (the chapter's last column), not the ratio of the bars: Indonesian uses fewer, longer words, so tokens per word exaggerate the gap. For the window, divide 4,096 by tokens per word.

**5. Debug (lab).** In failure playground 13b, the streamed text contains `�` although decoding all IDs at once is exact. What is a token boundary allowed to cut? What must a streaming decoder do before showing text?

> Hint: print the bytes of each token with `decode_single_token_bytes` and try `bytes.decode("utf-8")` on each one alone, then on the concatenation. Python's `codecs.getincrementaldecoder` is one tool for the fix.

**6. Debug (lab).** In 13a the team's estimate was too low. Find where the rule of thumb of 1.3 tokens per word comes from, show with a measurement that it does not hold for the Indonesian sample, and write the three lines of code a team should run on a sample of their own documents before pricing a job.

> Hint: tokenize a sample and divide tokens by words. Repeat with `o200k_base` and compare. A sample is only useful if it looks like the real data.

**7. Design.** Model A reports a loss of 2.4 nats per token with a tokenizer that gives 3.2 bytes per token. Model B reports 2.9 nats per token with a tokenizer that gives 4.5 bytes per token. Which model predicts the text better, and how did you decide?

> Hint: put both on the same footing, nats per byte. Ch 2.3 will show that perplexities are only comparable across a shared tokenizer; this is the fix when they do not share one.

**8. Design (lab).** You are building a support assistant for Indonesian customers and may choose between a tokenizer trained on English text only, a large multilingual one, or training your own. Which numbers would you measure, on which text, before choosing? How would you estimate the monthly token volume for 5 million words?

> Hint: tokens per word on a sample of real customer messages for each candidate; vocabulary size (it sets the size of the embedding table and output layer); the context window in words, not tokens.

## Checkable lab outputs

Compare these with your notebook before you move on:

- UTF-8 bytes: `a` 1, `é` 2, `日` 3, 😀 4
- the 1,000 held-out stories: 797,839 bytes; the 500-merge tokenizer needs 277,779 tokens (2.87 bytes per token), the 2,000-merge one 215,722 (3.70), GPT-2 196,213 (4.07)
- round trip on the 1,000 held-out stories: 1,000 exact
- the toy corpus: first merge `e` + `s` with count 9, eighth merge `d` + `est` with count 3
- GPT-2 tokens per word: English 1.13, Indonesian 2.59 (a ratio of 2.06 in tokens)
- the special token of your 500-merge tokenizer: ID 756; in GPT-2: ID 50256
