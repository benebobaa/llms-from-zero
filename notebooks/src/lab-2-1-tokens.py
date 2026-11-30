# %% [markdown]
# # Lab 2.1 · Build a tokenizer
#
# **Goal:** build byte-pair encoding (BPE) from scratch in plain Python, train it on a slice of
# TinyStories, check that `decode(encode(text)) == text`, compare it with the tokenizers real models
# use (`tiktoken`), measure how many tokens the same content costs in English and in Indonesian, and
# break a tokenizer three ways.
#
# **Runs on:** any laptop, CPU only, a few minutes (the BPE training is plain Python); also Kaggle or
# Colab. Needs `tiktoken` and `matplotlib`; the notebook downloads its own data (about 3 MB of
# TinyStories from huggingface.co, cached after the first run).
#
# **Versions tested:** see the last cell's output (it prints them).
#
# The data: the first 3 MB of the TinyStories validation file (Eldan and Li, licence
# CDLA-Sharing-1.0), cut into stories. The first 2,500 stories train the tokenizer; the next 1,000
# are held out and never seen in training.

# %%
import csv
import json
import importlib.metadata
import math
import pathlib
import platform
import re
import time
import urllib.request
from collections import Counter

try:
    import tiktoken
except ImportError:  # e.g. a fresh Colab runtime
    import subprocess
    import sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "tiktoken"])
    import tiktoken


def data_root():
    for candidate in (pathlib.Path("data"), pathlib.Path("../data")):
        if candidate.is_dir():
            return candidate
    return None


def out_dir():
    root = data_root()
    if root is None:
        return pathlib.Path(".")
    d = root / "lab-2-1-tokens"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cache_dir():
    root = data_root()
    d = (root.parent / ".work") if root is not None else pathlib.Path(".")
    d.mkdir(parents=True, exist_ok=True)
    return d


URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt"
N_BYTES = 3_000_000
EOT = "<|endoftext|>"


def load_stories():
    path = cache_dir() / "tinystories-valid-head.txt"
    if not path.exists():
        with urllib.request.urlopen(URL, timeout=120) as response:
            path.write_bytes(response.read(N_BYTES))
    text = path.read_bytes().decode("utf-8", errors="ignore")
    parts = text.split(EOT)
    # parts[0] starts mid-story and parts[-1] is cut off at the byte limit: drop both
    return [p.strip() for p in parts[1:-1] if p.strip()]


STORIES = load_stories()
TRAIN, HELD = STORIES[:2500], STORIES[2500:3500]
train_bytes = sum(len(s.encode("utf-8")) for s in TRAIN)
held_bytes = sum(len(s.encode("utf-8")) for s in HELD)
print(f"{len(STORIES)} stories in the slice; train {len(TRAIN)} stories ({train_bytes:,} bytes), "
      f"held out {len(HELD)} stories ({held_bytes:,} bytes)")
print("first held-out story starts:", repr(HELD[0][:70]))

# %% [markdown]
# ## 1 · Predict first
#
# Before running the cells below, write down your answers:
#
# 1. How many bytes does UTF-8 use for `a`, `é`, `日` and the emoji 😀?
# 2. About how many tokens will GPT-2's tokenizer need for a 100-word English paragraph? For the
#    same paragraph in Indonesian? (Within 20 % is a good guess.)
# 3. Your tokenizer will start with 256 byte tokens and add 500 merges. On stories it has never
#    seen, about how many **bytes per token** will it reach? (1 means no compression at all.)
# 4. Will 2,000 merges compress twice as well as 500? More than twice? Less?

# %% [markdown]
# ## 2 · From characters to bytes
#
# A string is a list of **code points** (one number per character, set by Unicode). To store or send
# it, a computer turns each code point into 1 to 4 **bytes**; the standard way is **UTF-8**. A byte
# is a number from 0 to 255, so 256 symbols can write *any* text in any language.

# %%
print(f"{'char':>5}  {'code point':>10}  {'UTF-8 bytes (hex)':<20} {'(decimal)':<16} count")
for ch in ["a", "é", "日", "\U0001F600"]:
    b = ch.encode("utf-8")
    print(f"{ch:>5}  U+{ord(ch):04X}      {b.hex(' '):<20} {str(list(b)):<16} {len(b)}")

word = "tokenization"
print("\nbytes of 'tokenization':", list(word.encode("utf-8")))
print("round trip:", bytes(word.encode("utf-8")).decode("utf-8") == word)

# %% [markdown]
# ## 3 · Three ways to cut text, on the same data
#
# - **Characters (here: bytes):** the vocabulary is tiny and nothing is unknown, but sequences are long.
# - **Words:** sequences are short, but the vocabulary is huge and a new word is a problem. We build a
#   word vocabulary from the training stories and see how many words in the held-out stories it does
#   not know.
# - **Subwords (BPE):** in between, built next.

# %%
sentence = "Once upon a time, a little girl named Lily found a shiny red ball."
print("sentence:", sentence)
print("  characters:", len(sentence), "| bytes:", len(sentence.encode("utf-8")),
      "| words (and punctuation marks):", len(re.findall(r"\w+|[^\w\s]", sentence)))

WORD = re.compile(r"\w+|[^\w\s]")
train_words = Counter(w for s in TRAIN for w in WORD.findall(s))
held_words = [w for s in HELD for w in WORD.findall(s)]
known = set(train_words)
unknown_tokens = sum(1 for w in held_words if w not in known)
unknown_types = len({w for w in held_words if w not in known})
print(f"\nword vocabulary from training: {len(train_words):,} different words/marks "
      f"in {sum(train_words.values()):,} running words")
print(f"held out: {len(held_words):,} running words, {unknown_tokens:,} not in the vocabulary "
      f"({100 * unknown_tokens / len(held_words):.2f} %), {unknown_types:,} different unknown words")
print("some unknown words:", sorted({w for w in held_words if w not in known})[:12])
print("different characters in the training stories:", len(set("".join(TRAIN))))

# %% [markdown]
# ## 4 · Byte-pair encoding, by hand first
#
# BPE starts with every byte as its own token and repeats one step: **count every pair of
# neighbouring tokens, merge the most frequent pair into a new token.** The first merge makes token 256,
# the second token 257, and so on. We merge inside "pieces" (words, with their leading space) so a merge
# never crosses a word boundary; the next section does that for real text. Ties are broken by taking
# the pair with the smaller IDs, so the result is deterministic.
#
# First on a four-word toy corpus (a classic example from the BPE paper): `low` 5 times, `lower`
# 2 times, `newest` 6 times, `widest` 3 times.

# %%
def merge_ids(ids, pair, new_id):
    """Replace every adjacent occurrence of `pair` in the list `ids` by `new_id`."""
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def train_bpe(piece_counts, n_merges):
    """piece_counts: Counter {bytes piece: how often it occurs}. Returns (merges, counts at merge time)."""
    words = [[list(piece), freq] for piece, freq in piece_counts.items()]
    pairs = Counter()
    for ids, freq in words:
        for p in zip(ids, ids[1:]):
            pairs[p] += freq
    merges, counts = [], []
    for rank in range(n_merges):
        if not pairs:
            break
        # most frequent pair; on a tie the smaller (first id, second id)
        (a, b), count = max(pairs.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
        new_id = 256 + rank
        merges.append((a, b))
        counts.append(count)
        for w in words:
            ids, freq = w
            if a not in ids or b not in ids:
                continue
            merged = merge_ids(ids, (a, b), new_id)
            if len(merged) == len(ids):
                continue
            for p in zip(ids, ids[1:]):          # take the old pairs out of the counts ...
                pairs[p] -= freq
                if pairs[p] == 0:
                    del pairs[p]
            for p in zip(merged, merged[1:]):    # ... and put the new ones in
                pairs[p] += freq
            w[0] = merged
    return merges, counts


def vocab_of(merges):
    vocab = {i: bytes([i]) for i in range(256)}
    for rank, (a, b) in enumerate(merges):
        vocab[256 + rank] = vocab[a] + vocab[b]
    return vocab


def show(b):
    return repr(b.decode("utf-8", errors="replace"))


toy = Counter({b"low": 5, b"lower": 2, b"newest": 6, b"widest": 3})
toy_merges, toy_counts = train_bpe(toy, 8)
toy_vocab = vocab_of(toy_merges)
print("start:", {p.decode(): list(p) for p in toy})
print(f"\n{'merge':>5}  {'pair':<16} {'count':>5}  new token")
for rank, ((a, b), count) in enumerate(zip(toy_merges, toy_counts)):
    print(f"{rank + 1:>5}  {show(toy_vocab[a]) + ' + ' + show(toy_vocab[b]):<16} {count:>5}  "
          f"{256 + rank} = {show(toy_vocab[256 + rank])}")

# %% [markdown]
# Encoding a *new* word means applying the merges **in the order they were learned**. Decoding is
# the reverse and needs no rules at all: look up each token's bytes and join them.

# %%
def encode_piece(piece, merges, limit=None):
    """Encode one string with the first `limit` merges (default: all of them)."""
    rank = {p: i for i, p in enumerate(merges)}
    limit = len(merges) if limit is None else limit
    ids = list(piece.encode("utf-8"))
    while len(ids) > 1:
        pair = min(set(zip(ids, ids[1:])), key=lambda p: rank.get(p, math.inf))
        r = rank.get(pair)
        if r is None or r >= limit:
            break
        ids = merge_ids(ids, pair, 256 + r)
    return ids


for w in ["lowest", "newer", "wider"]:
    ids = encode_piece(w, toy_merges)
    print(f"{w!r:9} -> {ids}  = {[toy_vocab[i].decode() for i in ids]}")

# %% [markdown]
# ## 5 · Train on TinyStories
#
# The same function, on real text. Step one is **pre-splitting**: a regular expression cuts the text
# into pieces (a word with its leading space, a run of digits, a run of punctuation, whitespace) and
# merges happen inside a piece only. We count how often each distinct piece occurs, and train on the
# counts (a 2 MB text has only a few thousand different words).

# %%
PATTERN = r" ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+"
SPLIT = re.compile(PATTERN)

print(SPLIT.findall("Once upon a time, Tom had 12 red balls!"))

piece_counts = Counter(p.encode("utf-8") for s in TRAIN for p in SPLIT.findall(s))
print(f"\n{sum(piece_counts.values()):,} pieces, {len(piece_counts):,} different")

t0 = time.time()
MERGES, MERGE_COUNTS = train_bpe(piece_counts, 2000)
print(f"trained 2000 merges in {time.time() - t0:.1f} s")

VOCAB = vocab_of(MERGES)
print(f"\n{'merge':>5}  {'new token':<12} {'pair':<24} count")
for rank in list(range(10)) + [49, 99, 199, 499, 999, 1999]:
    a, b = MERGES[rank]
    print(f"{rank + 1:>5}  {show(VOCAB[256 + rank]):<12} {show(VOCAB[a]) + ' + ' + show(VOCAB[b]):<24} {MERGE_COUNTS[rank]:,}")

# %% [markdown]
# Merge `k` is only ever built from tokens that exist before merge `k`, so **training with 500
# merges gives exactly the first 500 merges of training with 2,000**. We train once and reuse prefixes.
# Now wrap it in a tokenizer class with `encode` and `decode`, plus one special token.

# %%
class BPE:
    def __init__(self, merges):
        self.merges = list(merges)
        self.rank = {p: i for i, p in enumerate(self.merges)}
        self.vocab = vocab_of(self.merges)
        self.eot_id = 256 + len(self.merges)
        self.vocab[self.eot_id] = EOT.encode("utf-8")
        self.cache = {}

    @property
    def vocab_size(self):
        return len(self.vocab)

    def encode_piece(self, piece, limit):
        key = (piece, limit)
        if key not in self.cache:
            self.cache[key] = encode_piece(piece, self.merges, limit)
        return self.cache[key]

    def encode(self, text, n_merges=None):
        limit = len(self.merges) if n_merges is None else n_merges
        ids = []
        for part in re.split("(" + re.escape(EOT) + ")", text):
            if part == EOT:
                ids.append(self.eot_id)
            else:
                for piece in SPLIT.findall(part):
                    ids.extend(self.encode_piece(piece, limit))
        return ids

    def decode(self, ids):
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")


tok500 = BPE(MERGES[:500])
tok2000 = BPE(MERGES)
print(f"vocabulary: 256 bytes + 500 merges + 1 special token = {tok500.vocab_size} entries")
print(f"end-of-text token id: {tok500.eot_id}")

demo = "Once upon a time, a little girl named Lily found a shiny red ball."
ids = tok500.encode(demo)
print("\n", demo)
print(len(ids), "tokens:", ids)
print([tok500.vocab[i].decode() for i in ids])
print("sentence in bytes:", len(demo.encode("utf-8")), "-> bytes per token:",
      round(len(demo.encode("utf-8")) / len(ids), 2))

# %% [markdown]
# ## 6 · Does it round-trip?
#
# The promise of a byte-level tokenizer: **any** string encodes, and decoding gives back exactly what
# you put in. Check on the 1,000 held-out stories, and on text the tokenizer was never meant for.

# %%
bad = [i for i, s in enumerate(HELD) if tok500.decode(tok500.encode(s)) != s]
print(f"round trip on {len(HELD)} held-out stories: {len(HELD) - len(bad)} exact, {len(bad)} different")

joined = EOT.join(HELD[:20])
print("with end-of-text tokens between stories:", tok500.decode(tok500.encode(joined)) == joined)

odd = "Halo, apa kabar? 日本語のテキスト 😀 café 12345"
odd_ids = tok500.encode(odd)
print(f"\n{odd!r}\n  -> {len(odd_ids)} tokens, round trip exact: {tok500.decode(odd_ids) == odd}")
print("  never an 'unknown' token; ids above 255 used:", sum(1 for i in odd_ids if i > 255), "of", len(odd_ids))

# the pre-splitting pattern must cover every character, or encode would silently drop text
weird = ["snake_case_name", "tab\tand\r\nCRLF", "x\u00b2 + y\u2082 = z", "e\u0301 combining", "", " ", "\n\n  \n",
         "family \U0001F468\u200d\U0001F469\u200d\U0001F467", "a__b", "\x00\x1f control", "\u00a0no-break space"]
ok = [tok500.decode(tok500.encode(t)) == t and "".join(SPLIT.findall(t)) == t for t in weird]
print(f"{sum(ok)} of {len(weird)} odd strings (underscores, tabs, CRLF, combining marks, control characters) round-trip")

# %% [markdown]
# ## 7 · Compare with the tokenizers real models use
#
# `tiktoken` ships the tokenizers of GPT-2 (50,257 entries), GPT-4-era models (`cl100k_base`) and
# newer OpenAI models (`o200k_base`). The first call downloads each vocabulary file once. We measure
# **bytes per token** on the same held-out stories: more bytes per token means shorter sequences.

# %%
ENC = {name: tiktoken.get_encoding(name) for name in ["gpt2", "cl100k_base", "o200k_base"]}
for name, e in ENC.items():
    print(f"{name:12} vocabulary {e.n_vocab:,} entries")

held_text = EOT.join(HELD)
rows = []


def measure(name, count_tokens, vocab_size):
    n = sum(count_tokens(s) for s in HELD)
    rows.append((name, vocab_size, n))
    print(f"{name:22} vocab {vocab_size:>7,}  tokens {n:>8,}  bytes/token {held_bytes / n:5.2f}  "
          f"tokens/story {n / len(HELD):6.1f}")


measure("bytes (no merges)", lambda s: len(s.encode("utf-8")), 256)
measure("lab BPE, 500 merges", lambda s: len(tok500.encode(s)), tok500.vocab_size)
measure("lab BPE, 2000 merges", lambda s: len(tok2000.encode(s)), tok2000.vocab_size)
for name, e in ENC.items():
    measure(name, lambda s, e=e: len(e.encode(s)), e.n_vocab)

# %% [markdown]
# ### Spaces, capitals and special tokens
#
# `" the"` (with a space) and `"the"` are different tokens, `"The"` is a third one, and the text
# `<|endoftext|>` is a *special* token with its own ID that the encoder refuses to produce from plain
# user text unless you allow it.

# %%
gpt2 = ENC["gpt2"]
for s in [" the", "the", "The", " The", "  the"]:
    print(f"{s!r:8} -> {gpt2.encode(s)}")
print("end-of-text id in GPT-2:", gpt2.encode(EOT, allowed_special={EOT}))
try:
    gpt2.encode("please stop <|endoftext|> now")
except ValueError as e:
    print("default encode refuses the special text:", str(e).splitlines()[0])
print("allowed:", gpt2.encode("please stop <|endoftext|> now", allowed_special={EOT}))

# %% [markdown]
# ### What tokenization does to letters, digits and spaces
#
# A model never sees letters, only token IDs. Print how three real tokenizers cut a few strings.

# %%
def pieces(e, s):
    return [e.decode([t]) for t in e.encode(s)]


for s in ["strawberry", " strawberry", "12345678", "1234567890123", "ice cream", "ice cream "]:
    print(f"{s!r}")
    for name, e in ENC.items():
        print(f"   {name:12} {len(e.encode(s))} tokens  {pieces(e, s)}")

# %% [markdown]
# ## 8 · Measure: tokens per word, English versus Indonesian
#
# Three short passages, each written in English and in Indonesian with the same content (about 100
# words each; written for this book, not copied). We count tokens with every tokenizer above.
# Words are whitespace-separated.

# %%
EN = {
    "story": (
        "Rina lived in a small village near the sea. Every morning she walked to the market with her "
        "grandmother to buy fresh fish and vegetables. One day it began to rain very hard, and the road "
        "turned into mud. A kind farmer saw them and offered a ride on his cart. They laughed all the way "
        "home, wet but happy. That evening, Rina's grandmother cooked a hot soup, and the whole family sat "
        "together at the table. Rina thought it was the best day of the whole year, because nobody was in "
        "a hurry and everyone had time to talk."
    ),
    "notice": (
        "The city council announced on Monday that the main bridge will be closed for repairs for three "
        "weeks. Drivers are advised to use the northern road, which is longer but has less traffic in the "
        "morning. Buses will run every ten minutes between the station and the university. The council said "
        "the work is necessary because engineers found small cracks in the concrete last month. Residents "
        "who live near the bridge can ask for a free parking permit at the town hall. The mayor thanked "
        "everyone for their patience and promised to finish the repairs before the school holidays begin."
    ),
    "science": (
        "Rain forms when water vapour in the air cools and turns into tiny drops. These drops collect "
        "around specks of dust and join together inside clouds. When they become heavy enough, they can no "
        "longer float, so they fall to the ground. In warm weather the drops stay liquid all the way down. "
        "In very cold weather they freeze and fall as snow or hail. Farmers watch the sky carefully because "
        "too little rain dries the fields, while too much rain can wash the seeds away. Scientists measure "
        "rain in millimetres using a simple tool that is shaped like a tall glass."
    ),
}
ID = {
    "story": (
        "Rina tinggal di sebuah desa kecil dekat laut. Setiap pagi ia berjalan ke pasar bersama neneknya "
        "untuk membeli ikan dan sayuran segar. Suatu hari hujan turun sangat deras, dan jalanan berubah "
        "menjadi lumpur. Seorang petani yang baik hati melihat mereka dan menawarkan tumpangan di atas "
        "gerobaknya. Mereka tertawa sepanjang jalan pulang, basah tetapi bahagia. Malam itu, nenek Rina "
        "memasak sup hangat, dan seluruh keluarga duduk bersama di meja makan. Rina merasa itu hari "
        "terbaik sepanjang tahun, karena tidak ada yang terburu-buru dan semua orang punya waktu untuk "
        "berbincang."
    ),
    "notice": (
        "Dewan kota mengumumkan pada hari Senin bahwa jembatan utama akan ditutup untuk perbaikan selama "
        "tiga minggu. Pengemudi disarankan memakai jalan utara, yang lebih jauh tetapi lebih sepi pada "
        "pagi hari. Bus akan berjalan setiap sepuluh menit antara stasiun dan universitas. Dewan "
        "menyampaikan bahwa pekerjaan ini diperlukan karena para insinyur menemukan retakan kecil pada "
        "beton bulan lalu. Warga yang tinggal dekat jembatan dapat meminta izin parkir gratis di balai "
        "kota. Wali kota berterima kasih kepada semua orang atas kesabaran mereka dan berjanji "
        "menyelesaikan perbaikan sebelum libur sekolah dimulai."
    ),
    "science": (
        "Hujan terbentuk ketika uap air di udara mendingin dan berubah menjadi tetesan kecil. Tetesan ini "
        "berkumpul di sekitar butiran debu dan bergabung di dalam awan. Ketika sudah cukup berat, tetesan "
        "tidak bisa lagi melayang, sehingga jatuh ke tanah. Pada cuaca hangat, tetesan tetap berupa cairan "
        "sampai ke bawah. Pada cuaca yang sangat dingin, tetesan membeku dan turun sebagai salju atau "
        "hujan es. Para petani memperhatikan langit dengan saksama karena hujan yang terlalu sedikit "
        "membuat ladang kering, sedangkan hujan yang terlalu banyak dapat menghanyutkan benih. Para "
        "ilmuwan mengukur hujan dalam milimeter memakai alat sederhana yang bentuknya seperti gelas tinggi."
    ),
}
for lang, passages in [("English", EN), ("Indonesian", ID)]:
    print(lang, {k: len(v.split()) for k, v in passages.items()}, "words")

TOKENIZERS = {
    "lab BPE, 500 merges": (lambda t: len(tok500.encode(t)), tok500.vocab_size),
    "lab BPE, 2000 merges": (lambda t: len(tok2000.encode(t)), tok2000.vocab_size),
    "gpt2": (lambda t: len(ENC["gpt2"].encode(t)), ENC["gpt2"].n_vocab),
    "cl100k_base": (lambda t: len(ENC["cl100k_base"].encode(t)), ENC["cl100k_base"].n_vocab),
    "o200k_base": (lambda t: len(ENC["o200k_base"].encode(t)), ENC["o200k_base"].n_vocab),
}

tpw_rows = []
for tname, (count, vsize) in TOKENIZERS.items():
    for lang, passages in [("English", EN), ("Indonesian", ID)]:
        for passage, text in list(passages.items()) + [("all", " ".join(passages.values()))]:
            n_words, n_bytes, n_tokens = len(text.split()), len(text.encode("utf-8")), count(text)
            tpw_rows.append({
                "language": lang, "passage": passage, "tokenizer": tname, "vocab_size": vsize,
                "words": n_words, "bytes": n_bytes, "tokens": n_tokens,
                "tokens_per_word": round(n_tokens / n_words, 3),
                "bytes_per_token": round(n_bytes / n_tokens, 3),
            })

print(f"\n{'tokenizer':22} {'English':>22} {'Indonesian':>22}   ratio (same content, tokens id/en)")
print(f"{'':22} {'tokens (per word)':>22} {'tokens (per word)':>22}")
for tname in TOKENIZERS:
    en = next(r for r in tpw_rows if r["tokenizer"] == tname and r["language"] == "English" and r["passage"] == "all")
    idn = next(r for r in tpw_rows if r["tokenizer"] == tname and r["language"] == "Indonesian" and r["passage"] == "all")
    print(f"{tname:22} {en['tokens']:>6} ({en['tokens_per_word']:.2f}){'':>8} "
          f"{idn['tokens']:>6} ({idn['tokens_per_word']:.2f}){'':>8}   {idn['tokens'] / en['tokens']:.2f}")

with open(out_dir() / "tokens-per-word.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(tpw_rows[0]))
    w.writeheader()
    w.writerows(tpw_rows)
print("\nsaved", out_dir() / "tokens-per-word.csv")

# %% [markdown]
# One passage at a time (so you can see the spread), with GPT-2 and the lab tokenizer:

# %%
print(f"{'passage':8} {'language':11} {'words':>5} {'gpt2 tokens':>11} {'per word':>9} {'lab-500 tokens':>15} {'per word':>9}")
for passage in EN:
    for lang in ["English", "Indonesian"]:
        g = next(r for r in tpw_rows if r["tokenizer"] == "gpt2" and r["language"] == lang and r["passage"] == passage)
        m = next(r for r in tpw_rows if r["tokenizer"] == "lab BPE, 500 merges" and r["language"] == lang and r["passage"] == passage)
        print(f"{passage:8} {lang:11} {g['words']:>5} {g['tokens']:>11} {g['tokens_per_word']:>9.2f} "
              f"{m['tokens']:>15} {m['tokens_per_word']:>9.2f}")

# %% [markdown]
# What does the extra cost look like word by word? The first Indonesian sentence under GPT-2:

# %%
first_id = ID["story"].split(". ")[0] + "."
first_en = EN["story"].split(". ")[0] + "."
for label, s in [("English", first_en), ("Indonesian", first_id)]:
    pieces = [gpt2.decode([t]) for t in gpt2.encode(s)]
    print(f"{label:11} {len(s.split())} words -> {len(pieces)} gpt2 tokens")
    print("   ", pieces)

# %% [markdown]
# ## 9 · Measure: compression against the number of merges
#
# Because the first `k` merges of the 2,000 are the training result for `k` merges, one tokenizer
# can be evaluated at every `k`. We use the 1,000 held-out stories, and also the English and Indonesian
# passages from section 8, to see who benefits from more merges.

# %%
K_LIST = [0, 50, 100, 200, 300, 500, 750, 1000, 1500, 2000]
en_all, id_all = " ".join(EN.values()), " ".join(ID.values())
merge_rows = []
for k in K_LIST:
    n_tokens = sum(len(tok2000.encode(s, n_merges=k)) for s in HELD)
    en_t = len(tok2000.encode(en_all, n_merges=k))
    id_t = len(tok2000.encode(id_all, n_merges=k))
    merge_rows.append({
        "merges": k, "vocab_size": 257 + k, "tokens": n_tokens, "bytes": held_bytes,
        "bytes_per_token": round(held_bytes / n_tokens, 3),
        "en_tokens_per_word": round(en_t / len(en_all.split()), 3),
        "id_tokens_per_word": round(id_t / len(id_all.split()), 3),
    })
print(f"{'merges':>6} {'vocab':>6} {'tokens':>9} {'bytes/token':>11} {'en tok/word':>12} {'id tok/word':>12}")
for r in merge_rows:
    print(f"{r['merges']:>6} {r['vocab_size']:>6} {r['tokens']:>9,} {r['bytes_per_token']:>11.3f} "
          f"{r['en_tokens_per_word']:>12.3f} {r['id_tokens_per_word']:>12.3f}")

with open(out_dir() / "merges.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(merge_rows[0]))
    w.writeheader()
    w.writerows(merge_rows)
print("\nsaved", out_dir() / "merges.csv")

# %% [markdown]
# The three options of section 3, side by side, with the real tokenizers (the table behind the chapter's trade-off):

# %%
option_rows = [
    {"option": "bytes", "vocab_size": 256, "tokens": held_bytes, "unknown_tokens": 0},
    {"option": "words and punctuation (training vocabulary)", "vocab_size": len(train_words),
     "tokens": len(held_words), "unknown_tokens": unknown_tokens},
]
for k in (500, 2000):
    n = next(r["tokens"] for r in merge_rows if r["merges"] == k)
    option_rows.append({"option": f"BPE, {k} merges", "vocab_size": 257 + k, "tokens": n, "unknown_tokens": 0})
for name in ENC:
    option_rows.append({"option": name, "vocab_size": ENC[name].n_vocab,
                        "tokens": next(n for nm, _, n in rows if nm == name), "unknown_tokens": 0})
print(f"{'option':46} {'vocab':>8} {'tokens':>10} {'unknown':>8}")
for r in option_rows:
    print(f"{r['option']:46} {r['vocab_size']:>8,} {r['tokens']:>10,} {r['unknown_tokens']:>8,}")
with open(out_dir() / "options.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(option_rows[0]))
    w.writeheader()
    w.writerows(option_rows)

# %% [markdown]
# ### Plots

# %%
try:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    ax[0].plot([r["vocab_size"] for r in merge_rows], [r["bytes_per_token"] for r in merge_rows], "o-")
    ax[0].axhline(held_bytes / next(n for name, _, n in rows if name == "gpt2"), ls="--", c="grey", label="gpt2")
    ax[0].set(xlabel="vocabulary size (257 + merges)", ylabel="bytes per token", title="compression vs merges")
    ax[0].legend()
    names = list(TOKENIZERS)
    for j, lang in enumerate(["English", "Indonesian"]):
        vals = [next(r["tokens_per_word"] for r in tpw_rows if r["tokenizer"] == n and r["language"] == lang and r["passage"] == "all") for n in names]
        ax[1].bar([i + 0.4 * j for i in range(len(names))], vals, width=0.4, label=lang)
    ax[1].set_xticks([i + 0.2 for i in range(len(names))])
    ax[1].set_xticklabels(names, rotation=25, ha="right")
    ax[1].set(ylabel="tokens per word", title="same content, two languages")
    ax[1].legend()
    plt.tight_layout()
    plt.show()
except ImportError:
    print("matplotlib not installed: skipping the plots")

# %% [markdown]
# ## 10 · Export the merge table (for the book's tokenizer explorer)
#
# The explorer in Ch 2.1 runs the same encoder in your browser. It needs the pre-splitting pattern,
# the 500 merges, the bytes of every token, and a few test strings with the IDs this notebook produced,
# so the browser version can prove it agrees.

# %%
golden = [
    "Once upon a time, a little girl named Lily found a shiny red ball.",
    "The cat sat on the mat. The cats sat on the mats.",
    "Halo, apa kabar? Saya sedang belajar.",
    "café 日本語 😀",
    "12345 + 678 = 13023",
    "snake_case_name = 1",
    "  two  spaces and\nnewline",
]
export = {
    "description": "Lab 2.1 byte-pair encoder: 256 byte tokens + 500 merges + one special token, trained on "
                   "2,500 TinyStories validation stories. Encode = split with `pattern`, turn each piece into "
                   "UTF-8 bytes, then repeatedly apply the lowest-rank merge present (merge i makes id 256+i).",
    "pattern_python": PATTERN,
    "pattern_js": r" ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+",
    "pattern_js_flags": "gu",
    "n_merges": 500,
    "special": {EOT: tok500.eot_id},
    "merges": [list(m) for m in MERGES[:500]],
    "vocab_hex": [tok500.vocab[i].hex() for i in range(256 + 500)],
    "golden": [{"text": s, "ids": tok500.encode(s)} for s in golden],
}
path = out_dir() / "tokenizer-merges.json"
path.write_text(json.dumps(export, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("saved", path, f"({path.stat().st_size:,} bytes)")
for g in export["golden"]:
    print(f"{len(g['ids']):>3} tokens  {g['text']!r}")

# %% [markdown]
# ## 11 · Checkpoint
#
# Your run prints these lines (the data is fixed, so they should match exactly; only training times differ):
#
# ```text
# 3686 stories in the slice; train 2500 stories (1,991,971 bytes), held out 1000 stories (797,839 bytes)
# held out: 193,286 running words, 1,226 not in the vocabulary (0.63 %), 581 different unknown words
#     1  'e' + 's'            9  256 = 'es'          <- toy corpus, merge 1
#     8  'd' + 'est'          3  263 = 'dest'        <- toy corpus, merge 8
#     1  'he'         'h' + 'e'                57,896   <- TinyStories, merge 1
#     6  ' the'       ' t' + 'he'              26,365
# vocabulary: 256 bytes + 500 merges + 1 special token = 757 entries
# round trip on 1000 held-out stories: 1000 exact, 0 different
# lab BPE, 500 merges    vocab    757  tokens  277,779  bytes/token  2.87
# lab BPE, 2000 merges   vocab  2,257  tokens  215,722  bytes/token  3.70
# gpt2                   vocab 50,257  tokens  196,213  bytes/token  4.07
# gpt2         342 (1.13)   706 (2.59)  ratio 2.06      <- English / Indonesian tokens (per word), same content
# ```
#
# You are done with the build part when the round trip is exact on all 1,000 stories, your 500-merge
# tokenizer lands near 2.87 bytes per token, and you can say in one sentence why the Indonesian
# passages cost about twice the tokens of the English ones under GPT-2.

# %% [markdown]
# ## 12 · Explore
#
# | Knob | Try | Question |
# | --- | --- | --- |
# | Number of merges | edit `K_LIST` in section 9 (try 20, 3000) | Where does the gain per merge flatten? Does the Indonesian curve move as much as the English one? |
# | Training corpus | the next cell trains on stories plus a little Indonesian | How much does a small share of Indonesian lower its tokens per word, and what happens to English? |
# | Pre-splitting | the cell after it trains with and without the regex | Which merges appear without pre-splitting that the pre-split run can never make? |
# | The tie-break rule | change `-kv[0][0], -kv[0][1]` in `train_bpe` | Do the merge counts change? Does the final compression? |

# %%
# Explore 1: a tokenizer trained on stories plus a little Indonesian (a toy: the same short Indonesian
# text counted REPEAT times, about 5 % of the training bytes). Measured on the section 8 passages.
ID_TRAIN = (
    "Pagi itu Budi bangun lebih awal dari biasanya. Ia mencuci muka, memakai seragam sekolah, lalu sarapan "
    "nasi goreng bersama ibu dan adiknya. Di halaman rumah, ayam-ayam berlarian mencari makanan. Budi "
    "mengambil tasnya dan berjalan kaki ke sekolah bersama teman-temannya. Di jalan mereka melihat seorang "
    "bapak sedang menjual buah-buahan di pinggir jalan. Budi membeli dua buah jeruk dan membaginya dengan "
    "temannya. Sesampainya di sekolah, guru sudah menunggu di depan kelas. Hari ini mereka belajar menulis "
    "cerita tentang keluarga. Budi menulis tentang ibunya yang selalu memasak dengan penuh cinta. Siang "
    "hari, hujan turun dan anak-anak bermain di bawah atap sekolah. Setelah pulang, Budi membantu ayahnya "
    "membersihkan kebun. Mereka menanam sayuran dan menyiram tanaman sampai sore. Malam itu keluarga makan "
    "bersama di meja, dan semua orang bercerita tentang harinya. Budi tidur dengan senang karena besok "
    "adalah hari libur dan ia ingin pergi ke pantai bersama kakeknya."
)
REPEAT = 120
id_pieces = Counter(p.encode("utf-8") for p in SPLIT.findall(ID_TRAIN))
mixed_counts = piece_counts + Counter({p: c * REPEAT for p, c in id_pieces.items()})
id_bytes_share = REPEAT * len(ID_TRAIN.encode("utf-8")) / (train_bytes + REPEAT * len(ID_TRAIN.encode("utf-8")))
print(f"ID_TRAIN: {len(ID_TRAIN.split())} words; Indonesian share of training bytes: {100 * id_bytes_share:.1f} %")

mixed_merges, _ = train_bpe(mixed_counts, 500)
tok_mixed = BPE(mixed_merges)
for name, t in [("English-only, 500 merges", tok500), ("English + 5 % Indonesian, 500 merges", tok_mixed)]:
    en_n, id_n = len(t.encode(en_all)), len(t.encode(id_all))
    held_n = sum(len(t.encode(s)) for s in HELD)
    print(f"{name:40} English {en_n / len(en_all.split()):.3f} tok/word | Indonesian {id_n / len(id_all.split()):.3f} tok/word "
          f"| held-out stories {held_bytes / held_n:.3f} bytes/token")

# %%
# Explore 2: pre-splitting on and off. Without it, each whole story is one piece, so merges can cross
# word boundaries. Small slice (100 stories, 200 merges) because the "off" run is much slower.
small_train, small_eval = TRAIN[:100], HELD[:100]
small_bytes = sum(len(s.encode("utf-8")) for s in small_eval)

t0 = time.time()
on_merges, _ = train_bpe(Counter(p.encode("utf-8") for s in small_train for p in SPLIT.findall(s)), 200)
t_on = time.time() - t0
t0 = time.time()
off_merges, _ = train_bpe(Counter(s.encode("utf-8") for s in small_train), 200)
t_off = time.time() - t0

on_tokens = sum(len(BPE(on_merges).encode(s)) for s in small_eval)
t0 = time.time()
off_tok = BPE(off_merges)
off_tokens = sum(len(encode_piece(s, off_merges)) for s in small_eval)
print(f"pre-split ON : train {t_on:5.1f} s, {on_tokens:,} tokens, {small_bytes / on_tokens:.3f} bytes/token on held-out")
print(f"pre-split OFF: train {t_off:5.1f} s, {off_tokens:,} tokens, {small_bytes / off_tokens:.3f} bytes/token on held-out")
for label, merges in [("ON ", on_merges), ("OFF", off_merges)]:
    v = vocab_of(merges)
    print(label, "first 12 merged tokens:", [v[256 + i].decode("utf-8", errors="replace") for i in range(12)])
cross = [v for v in (vocab_of(off_merges)[256 + i] for i in range(200))
         if len(SPLIT.findall(v.decode("utf-8", errors="replace"))) > 1]
print(f"OFF: {len(cross)} of its 200 merged tokens span two or more pre-split pieces, e.g.",
      [c.decode("utf-8", errors="replace") for c in cross[:8]])

# %% [markdown]
# ## 13 · Failure playground
#
# Three things that go wrong with tokenizers in practice. For each: run it, read the symptom, find the
# cause, and fix it. Hints are in Review 2.1; answers are not.

# %% [markdown]
# ### 13a · The bill that was twice as big as the estimate
#
# A team plans to translate 1,000,000 words of Indonesian documents with an API that bills per token.
# They use the rule of thumb they remember for English text: **1.3 tokens per word**.

# %%
words_to_process = 1_000_000
assumed_tokens_per_word = 1.3
estimate = int(words_to_process * assumed_tokens_per_word)
print(f"estimate: {estimate:,} tokens")

sample = " ".join(ID.values())
actual_per_word = len(ENC["gpt2"].encode(sample)) / len(sample.split())
print(f"actual (gpt2 tokenizer on an Indonesian sample): {int(words_to_process * actual_per_word):,} tokens")
context = 4096
print(f"a {context}-token window holds about {int(context / assumed_tokens_per_word):,} words of English "
      f"by the rule of thumb, and {int(context / actual_per_word):,} words of this Indonesian sample")

# %% [markdown]
# Symptom: the invoice is far higher than the estimate, and long documents no longer fit the context
# window the team planned for. Where did the rule of thumb come from, why does it not transfer, and
# how should the team estimate cost *before* sending the job? (Do the same estimate with `o200k_base`.)

# %% [markdown]
# ### 13b · A streamed answer with replacement characters
#
# A chat server sends the model's output to the browser one token at a time, decoding each ID on its own.

# %%
text = "Halo 日本語 😀"
ids = ENC["gpt2"].encode(text)
print("ids:", ids)
streamed = "".join(ENC["gpt2"].decode([i]) for i in ids)
print("decoded all at once:   ", ENC["gpt2"].decode(ids))
print("decoded token by token:", streamed)
print("lab tokenizer, per token:", [tok500.decode([i]) for i in tok500.encode("日😀")])

# %% [markdown]
# Symptom: `�` appears in the streamed text, although decoding all the IDs at once is perfect. Look at
# the bytes behind each token (`ENC["gpt2"].decode_single_token_bytes(i)`). What is a token boundary
# allowed to cut, and what must a streaming decoder do before it shows text?

# %% [markdown]
# ### 13c · The wrong tokenizer

# %%
text = "Once upon a time there was a little girl."
mine = tok500.encode(text)
print("encoded with the lab tokenizer:", mine)
print("decoded with GPT-2's tokenizer:", repr(ENC["gpt2"].decode(mine)))
theirs = ENC["gpt2"].encode(text)
print("encoded with GPT-2's tokenizer:", theirs)
try:
    print("decoded with the lab tokenizer:", repr(tok500.decode(theirs)))
except KeyError as e:
    print("decoding with the lab tokenizer failed: KeyError", e)

# %% [markdown]
# Symptom: garbage text in one direction, a crash in the other, and no error at all if the IDs happen
# to be in range. Why does a token ID mean nothing without its tokenizer, and what must always be
# stored or shipped together with a model's weights?

# %%
print(
    "Versions tested:",
    f"Python {platform.python_version()},",
    f"tiktoken {importlib.metadata.version('tiktoken')},",
    end=" ",
)
try:
    import matplotlib
    print(f"matplotlib {matplotlib.__version__},", end=" ")
except ImportError:
    pass
print(f"{platform.system()} {platform.machine()}")
