# Lab 2.1 · Build a Tokenizer

**Goal:** build byte-pair encoding from scratch in plain Python, train it on a slice of TinyStories, prove that decoding returns the original text, compare it with the tokenizers real models use, measure what the same content costs in English and in Indonesian, and break a tokenizer three ways.

**Time:** about 2.5 hours. **Runs on:** any laptop, CPU only (training takes seconds); also Kaggle or Colab. Needs the `tiktoken` package; the notebook installs it if it is missing and downloads its own data (the first 3 MB of the TinyStories validation file from huggingface.co, cached after the first run).

**Versions tested:** Python 3.12.10, tiktoken 0.14.0, matplotlib 3.11.2, macOS arm64 (Apple M1), executed headless on 2026-11-30. The tokenizer itself uses only the Python standard library; `tiktoken` is used for the comparison.

{{diagram lab-2-1-01.jsx | What you will build}}

{{notebook notebooks/lab-2-1-tokens.ipynb | Lab 2.1 · A tokenizer from scratch}}

## Steps

The notebook walks through each step with code you run and change. In outline:

1. **Predict first.** Write down the UTF-8 byte counts of `a`, `é`, `日` and an emoji; the GPT-2 token count of a 100-word English and Indonesian paragraph; the bytes per token your tokenizer will reach; and whether 2,000 merges compress twice as well as 500.
2. **Bytes.** Print the code points and UTF-8 bytes of four characters.
3. **Three ways to cut text.** Count characters, words and unknown words on 2,500 training stories and 1,000 held-out stories.
4. **BPE by hand.** Write `train_bpe` and `encode_piece`; run them on the four-word toy corpus and print the merge table.
5. **Train on TinyStories.** Pre-split with a regular expression, train 2,000 merges, wrap them in a `BPE` class with `encode`, `decode` and an end-of-text token.
6. **Round trip.** `decode(encode(story)) == story` on 1,000 held-out stories, and on odd strings (emoji, Japanese, tabs, underscores).
7. **Compare with `tiktoken`.** Bytes per token for GPT-2, `cl100k_base` and `o200k_base` on the same stories; spaces, capitals and the special token; how letters and digits are cut.
8. **Measure tokens per word** for three English and three Indonesian passages with five tokenizers (`tokens-per-word.csv`).
9. **Measure compression against the number of merges** (`merges.csv`) and export the 500-merge table for the book's tokenizer explorer (`tokenizer-merges.json`).

## Checkpoint

The data is fixed, so your run prints these lines (only the training times differ):

```text
3686 stories in the slice; train 2500 stories (1,991,971 bytes), held out 1000 stories (797,839 bytes)
held out: 193,286 running words, 1,226 not in the vocabulary (0.63 %), 581 different unknown words
    1  'e' + 's'            9  256 = 'es'
    8  'd' + 'est'          3  263 = 'dest'
    1  'he'         'h' + 'e'                57,896
    6  ' the'       ' t' + 'he'              26,365
vocabulary: 256 bytes + 500 merges + 1 special token = 757 entries
round trip on 1000 held-out stories: 1000 exact, 0 different
lab BPE, 500 merges    vocab    757  tokens  277,779  bytes/token  2.87
lab BPE, 2000 merges   vocab  2,257  tokens  215,722  bytes/token  3.70
gpt2                   vocab 50,257  tokens  196,213  bytes/token  4.07
cl100k_base            vocab 100,277  tokens  192,424  bytes/token  4.15
o200k_base             vocab 200,019  tokens  191,054  bytes/token  4.18
gpt2                    342 (1.13)    706 (2.59)    ratio 2.06
```

(The last line is the GPT-2 row of the section 8 table: English tokens and tokens per word, Indonesian tokens and tokens per word, and the ratio of Indonesian to English tokens.)

The CSVs hold the tables. Numbers that the notebook only prints, such as the merge counts, the unknown-word count and the mixed-corpus results of Explore 1, are saved in `data/lab-2-1-tokens/reruns/printed-output.txt`, the printed output of a second full execution whose CSVs are identical to the committed ones.

You are done with the build part when:

- the round trip is exact on all 1,000 stories;
- your 500-merge tokenizer lands near 2.87 bytes per token;
- you can say in one sentence why the Indonesian passages cost about twice the tokens of the English ones under GPT-2.

## Explore

The notebook's Explore table has four knobs. For each, write one sentence: *what changed, and why*.

- **Number of merges.** Edit `K_LIST` (try 20 and 3000). Where does the gain per merge flatten, and does the Indonesian curve move as much as the English one?
- **Training corpus.** The notebook trains a second tokenizer on stories plus a small amount of Indonesian (a toy, 5.5 % of the training bytes). What happens to Indonesian, to English, and to the held-out stories?
- **Pre-splitting.** Train with and without the regular expression on a small slice. The compression is almost the same, so why does the regular expression matter? Look at which merged tokens each run contains.
- **The tie-break rule.** Change how ties between equally frequent pairs are broken. Do the merge counts change? Does the final compression?

Two of the answers connect straight to later chapters: why the vocabulary size also sets the size of the output layer (Ch 2.3), and why a tokenizer must be trained on the languages you intend to serve.

## Failure playground

| | Break | Symptom you will see | What you are learning |
| --- | --- | --- | --- |
| 13a | plan a translation job from an English tokens-per-word rule of thumb | the estimate for 1,000,000 Indonesian words is far below what the tokenizer really produces, and a 4,096-token window holds far fewer words than planned | tokens per word depends on the tokenizer *and* the language; measure on your own text before you price or size anything |
| 13b | decode a streamed answer one token at a time | `�` characters in the stream, while decoding all the IDs at once is perfect | a token boundary can cut a multi-byte character; text only exists after the bytes are joined |
| 13c | encode with one tokenizer, decode with another | garbage text in one direction, a `KeyError` in the other | token IDs mean nothing without their tokenizer, so it ships with the weights |

Diagnose each one in writing before you fix it: the symptom, the cause, the evidence that convinced you, the fix. Review 2.1 has hints.
