# Diagram and Explorer Specs — Chapter 2.1 (Tokens) and Lab 2.1

All numbers come from `book/vol-2/ch-2-1.md`, `lab-2-1.md`, and the lab run (`notebooks/src/lab-2-1-tokens.py`, outputs in `data/lab-2-1-tokens/`). Do not round them differently. Token strings keep their leading spaces inside quotes (`" time"`, `" a"`). House style as in `book/vol-1/diagrams/`: one `<svg viewBox="0 0 760 H">`, `var(--cds-*)` colours only, series told apart by tone, marker, dash and direct labels; one accent for the highlighted item, neutral grey for context. Charts (04, 05, 06) read a `.props.json` that `data/make-props.py` generates from the named CSV (add a builder per chart, as for the Vol 1 charts); never type the numbers into the `.jsx`.

---

## `ch-2-1-01.jsx` · Ch 2.1 at a glance

A left-to-right pipeline of four boxes with small notes below, then three "consequence" boxes under the pipeline.

- Boxes: `"text"` → `"UTF-8 bytes (256 possible values)"` → `"byte-pair merges (most frequent pair first)"` → `"token IDs (lab: 757 entries, GPT-2: 50,257)"` → arrow out to a dashed box `"Ch 2.2: ID → vector"`.
- Notes under the boxes: under bytes `"nothing is ever unknown"`; under merges `"vocabulary size = 256 + merges + 1 special token"`; under IDs `"frozen with the model"`.
- Three consequence boxes (a row below): `"Sequence length: more merges, shorter sequences, bigger vocabulary"`; `"Language: the same content costs 2.06× the tokens in Indonesian under GPT-2"`; `"Quirks: letters, digits and spaces are cut at token boundaries"`. Thin lines from each consequence to the part of the pipeline it comes from (length ← merges; language ← merges and training text; quirks ← IDs).

## `ch-2-1-02.jsx` · text → bytes → tokens → IDs

Four aligned rows, left to right, for the string `" a little girl"` (it starts with a space), then a short second block for `é`.

- Row 1 `text`: the 14 characters as boxes: `␣ a ␣ l i t t l e ␣ g i r l` (show the space as `␣`).
- Row 2 `UTF-8 bytes`: the 14 byte values in decimal: `32 97 32 108 105 116 116 108 101 32 103 105 114 108`, directly below their characters (one byte per character here).
- Row 3 `tokens` (lab tokenizer, 500 merges): three brackets spanning the bytes: `" a"` (bytes 1-2), `" little"` (bytes 3-9), `" girl"` (bytes 10-14).
- Row 4 `IDs`: `258`, `387`, `462` under the three brackets.
- Second block (small, below): `é` → bytes `195 169` (hex `c3 a9`) → two tokens `195`, `169` (no merge exists for them: they stay raw bytes). Label: `"1 character = 2 bytes = 2 tokens in this tokenizer"`.
- Footer line: `"decode = look up each token's bytes, join them, read as UTF-8"`.

## `ch-2-1-03.jsx` · BPE on the toy corpus

The four-word corpus `low` ×5, `lower` ×2, `newest` ×6, `widest` ×3 shown as a table of states, one column per step, one row per word (show counts at the left). Cells show the token list for that word; the part changed by the merge in each column is highlighted in the accent colour. Header of each column: the merge, its count and new token.

| Step | Header | `low` ×5 | `lower` ×2 | `newest` ×6 | `widest` ×3 |
| --- | --- | --- | --- | --- | --- |
| start | bytes | l o w | l o w e r | n e w e s t | w i d e s t |
| 1 | `e` + `s` → `es` (9) | l o w | l o w e r | n e w **es** t | w i d **es** t |
| 2 | `es` + `t` → `est` (9) | l o w | l o w e r | n e w **est** | w i d **est** |
| 3 | `l` + `o` → `lo` (7) | **lo** w | **lo** w e r | n e w est | w i d est |
| 4 | `lo` + `w` → `low` (7) | **low** | **low** e r | n e w est | w i d est |
| 5 | `e` + `w` → `ew` (6) | low | low e r | n **ew** est | w i d est |
| 6 | `n` + `ew` → `new` (6) | low | low e r | **new** est | w i d est |
| 7 | `new` + `est` → `newest` (6) | low | low e r | **newest** | w i d est |
| 8 | `d` + `est` → `dest` (3) | low | low e r | newest | w i **dest** |

Beneath the table, three encode examples with the merges applied in order: `lowest` → `low` `est` (IDs 259, 257); `newer` → `new` `e` `r` (IDs 261, 101, 114); `wider` → `w` `i` `d` `e` `r` (IDs 119, 105, 100, 101, 114; "no merge applies"). Footer: `"ties are broken by the smaller byte values: e (101) before s (115)"`. The token ID of each new token (256 … 263) appears small under the header.

## `ch-2-1-04.jsx` · vocabulary size against sequence length (chart)

Reads `data/lab-2-1-tokens/options.csv` (points) and `data/lab-2-1-tokens/merges.csv` (the BPE curve). Props: `{ options: [{option, vocab_size, tokens, unknown_tokens}], merges: [{merges, vocab_size, tokens}] }`.

- X axis: vocabulary size, **log scale**, from 100 to 300,000 (tick labels `256`, `1,000`, `10,000`, `100,000`). Y axis: tokens needed for the same 1,000 held-out stories, **log scale**, 100,000 to 1,000,000 (label `"tokens for 1,000 stories (797,839 bytes)"`).
- A line with small markers through the BPE rows of `merges.csv` (vocab 257 … 2,257, tokens 797,839 … 215,722), labelled `"BPE, 0 to 2,000 merges"`.
- Labelled points from `options.csv`: `bytes` (256; 797,839), `BPE 500` (757; 277,779), `BPE 2,000` (2,257; 215,722), `gpt2` (50,257; 196,213), `cl100k_base` (100,277; 192,424), `o200k_base` (200,019; 191,054), and `words and punctuation` (5,413; 193,286) drawn in the accent colour with the note `"1,226 unknown words in the held-out stories"`.
- Two arrows along the axes: `"bigger vocabulary → bigger embedding and output tables"` along X, `"shorter sequences → less attention work, fewer generation steps"` along Y.
- Callout on the byte point: `"4.07× the tokens of GPT-2 → about 16.5× the attention comparisons"`.

## `ch-2-1-05.jsx` · tokens per word, English against Indonesian (chart)

Reads `data/lab-2-1-tokens/tokens-per-word.csv`, rows with `passage == "all"`. Props: `{ rows: [{tokenizer, language, tokens, words, tokens_per_word}] }`.

Grouped horizontal or vertical bars, five groups in this order: `lab BPE, 500 merges`, `lab BPE, 2000 merges`, `gpt2`, `cl100k_base`, `o200k_base`. Two bars per group (English, Indonesian; tone plus pattern so they differ without colour), value label on every bar: English `2.26`, `1.62`, `1.13`, `1.13`, `1.13`; Indonesian `4.07`, `3.63`, `2.59`, `2.05`, `1.57`. Under each group the ratio of total tokens, Indonesian ÷ English: `1.63×`, `2.02×`, `2.06×`, `1.63×`, `1.26×`. Y axis `tokens per word`. Caption inside the chart: `"3 passages per language, 302 English and 273 Indonesian words; written for this book"`. Mark the two lab-tokenizer groups as `"trained on English stories only"` with a bracket.

## `ch-2-1-06.jsx` · compression and tokens per word against the number of merges (chart)

Reads `data/lab-2-1-tokens/merges.csv`. Props: `{ rows: [{merges, vocab_size, bytes_per_token, en_tokens_per_word, id_tokens_per_word}], gpt2_bytes_per_token: 4.07 }` (the GPT-2 value is the `gpt2` row of `options.csv` converted: 797,839 ÷ 196,213).

Two side-by-side panels sharing the X axis `merges` (0, 50, 100, 200, 300, 500, 750, 1,000, 1,500, 2,000; linear is fine, mark the 500 tick).

- Left, `bytes per token (held-out stories)`: one line, values `1.00, 1.57, 1.85, 2.25, 2.51, 2.87, 3.15, 3.34, 3.57, 3.70`. A dashed horizontal reference at `4.07` labelled `"GPT-2 (50,257 entries)"`. Two bracketed annotations: `"0 → 100 merges: +0.85"` and `"1,000 → 2,000 merges: +0.36"`.
- Right, `tokens per word (the 3 + 3 passages)`: two lines. English: `5.49, 3.54, 3.16, 2.75, 2.53, 2.26, 2.06, 1.92, 1.74, 1.62`. Indonesian: `6.78, 5.07, 4.81, 4.51, 4.29, 4.07, 3.93, 3.86, 3.76, 3.63`. Direct labels at the ends. Annotation: `"merges learned from English stories help Indonesian less"`.

## `lab-2-1-01.jsx` · What you will build

A left-to-right flow with three lanes.

- Main lane: `"TinyStories slice (3 MB: 2,500 stories to train, 1,000 held out)"` → `"pre-split with a regex"` → `"train_bpe: 2,000 merges"` → `"BPE class: encode / decode / end-of-text"`.
- From the BPE class, three check boxes: `"round trip: 1,000 / 1,000 stories exact"`; `"compare with tiktoken: gpt2, cl100k_base, o200k_base"`; `"measure: tokens-per-word.csv, merges.csv"`. A fourth output arrow to a dashed box `"tokenizer-merges.json → the explorer in Ch 2.1"`.
- A bottom strip of three small red-outlined boxes: `"13a estimate from English habits"`, `"13b decode one token at a time"`, `"13c wrong tokenizer"`.

---

## Explorer `tokenizer.jsx` · the tokenizer playground

Placed in Ch 2.1 part 3 with caption: *Type any text. Each token gets a colour and its ID; the readout shows tokens, bytes and bytes per token.* Build per the explorer rules (server-rendered, hydrated in the browser, no network, `var(--cds-*)` colours only).

**Data:** `book/vol-2/explorers/tokenizer.props.json`, generated by `data/make-props.py` from `data/lab-2-1-tokens/tokenizer-merges.json` (copy the fields below; do not retrain anything). The JSON holds:

- `pattern_js` and `pattern_js_flags` (`"gu"`): the pre-splitting regular expression for JavaScript, ` ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`. (`pattern_python` is the same split for Python and agrees on all the golden strings.)
- `merges`: 500 pairs `[a, b]`; merge `i` creates token ID `256 + i`.
- `vocab_hex`: 756 hex strings, the bytes of tokens 0 … 755 (needed to show the text of each token and the raw bytes of partial characters).
- `special`: `{"<|endoftext|>": 756}`.
- `golden`: 7 `{text, ids}` pairs. **The explorer's encoder must reproduce every golden `ids` array exactly**; show a small "self-test: 7 / 7 pass" line at the bottom (a check that the JavaScript agrees with the Python lab).

**Encoder (the same algorithm as the lab; a reference JavaScript implementation that reproduces all 7 golden arrays was checked by the author):**
1. Split `text` on the special string `<|endoftext|>`; each occurrence becomes token 756.
2. For the rest, `matchAll` the pattern; for each piece, `TextEncoder` gives the UTF-8 bytes; make a list of byte values.
3. Repeat: among adjacent pairs, find the one with the lowest rank (rank of a pair = its index in `merges`); if none is in the table, stop; otherwise replace every occurrence by `256 + rank`.
4. Concatenate the pieces' lists.

**Display:**
- A text area, default text `Once upon a time, a little girl named Lily found a shiny red ball.` (17 tokens, 66 bytes, 3.88 bytes per token).
- Below it, the text split into token boxes, in order. Colour by tone only (two or three neutral tones alternating, plus the accent for the hovered token); each box shows the token text (spaces shown as `·`, newline as `↵`) and, small underneath, its ID. A token that is only part of a multi-byte character (its bytes are not valid UTF-8 alone) is drawn hatched with its hex byte, e.g. `e6`, and a tooltip `"part of a character: the bytes are joined only when decoded"`. The special token is drawn with a dashed border.
- Hover or focus on a token: show its ID, its bytes in hex, and its rank (`merge 6: " t" + "he"`) or `"raw byte"` for IDs below 256.
- Readout, always visible: `tokens`, `bytes (UTF-8)`, `characters`, `bytes per token` (2 decimals).
- Four preset buttons: the default sentence; `Halo, apa kabar? Saya sedang belajar.` (24 tokens, 37 bytes, 1.54 bytes per token); `café 日本語 😀` (20 tokens, 20 bytes, 1.00); `12345 + 678 = 13023` (19 tokens, 19 bytes).
- A line under the readout, always visible: `"vocabulary: 256 bytes + 500 merges + 1 special token = 757 entries"`.
- A decode check: show `decode(ids) === text` as `"round trip: exact"` (join the bytes of all tokens, `TextDecoder`).

**Notes the chapter makes about it (the explorer must make them visible):** English story text sits around 3 to 4 bytes per token for easy sentences (the lab's average on held-out stories is 2.87); Indonesian is close to one token per letter; emoji, `日本語` and `é` fall back to one token per byte; digits are not merged (`12345` is five tokens); typing ` the` and `the` shows two different token boxes.
