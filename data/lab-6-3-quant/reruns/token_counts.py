"""Token and byte counts behind Lab 6.3 failure playground 7b (ppl-comparability.csv), recomputed on CPU.

Only tokenizers are needed, no model: the WikiText-2 raw test text (joined as in the notebook), its length in
Qwen2.5 and GPT-2 tokens, and the bytes of the first 64 windows of 1,024 tokens (first token of each window
dropped, as in the notebook's perplexity()).
Usage: uv run --with transformers --with pandas --with pyarrow --with huggingface_hub python3 token_counts.py
"""
import pandas as pd
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

f = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset")
TEXT = "\n\n".join(pd.read_parquet(f)["text"].tolist())
print("text bytes:", len(TEXT.encode()))
for name, repo, rev in (("Qwen2.5 (1.5B and 0.5B share it)", "Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
                        ("GPT-2", "openai-community/gpt2", None)):
    tok = AutoTokenizer.from_pretrained(repo, revision=rev)
    ids = tok(TEXT)["input_ids"]
    nbytes = sum(len(tok.decode(ids[w * 1024 + 1:(w + 1) * 1024]).encode()) for w in range(64))
    print(f"{name:34s} tokens in the whole text: {len(ids):,} | 64 windows x 1,023 scored tokens = {64 * 1023:,} | bytes of those: {nbytes:,}")
