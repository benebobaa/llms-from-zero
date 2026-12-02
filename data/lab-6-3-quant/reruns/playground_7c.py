"""Failure playground 7c of Lab 6.3 (the parts that need no GPU), rerun on the Apple M1 CPU.

(1) the crash: the target's token ids fed to GPT-2; (2) `generate(assistant_model=GPT-2)` on the target.
The book's run used the 1.5 B target on the RTX 3060; here the 0.5 B sibling stands in for it, which has the same
tokenizer and vocabulary (151,936 rows), so both errors depend only on the vocabularies. Prompt 0 of the notebook.
Usage: uv run --with torch --with transformers==5.24.1 python3 playground_7c.py
"""
import torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

print("transformers", transformers.__version__, "| torch", torch.__version__)
REPO, REV = "Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"
tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
tgt = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32).eval()
gpt2 = AutoModelForCausalLM.from_pretrained("openai-community/gpt2", dtype=torch.float32).eval()
text = tok.apply_chat_template([{"role": "user", "content": "Explain in about 150 words why the sky is blue."}], tokenize=False, add_generation_prompt=True)
ids = tok(text, return_tensors="pt").input_ids
print("largest token id the target's tokenizer produced for the prompt:", int(ids.max()), "| GPT-2 vocabulary size:", gpt2.config.vocab_size)
try:
    gpt2(input_ids=ids)
except Exception as e:
    print("crash:", type(e).__name__, "-", str(e)[:100])
try:
    tgt.generate(input_ids=ids, assistant_model=gpt2, max_new_tokens=8, do_sample=False)
    print("library: generate(assistant_model=GPT-2) ran without an error")
except Exception as e:
    print("library:", type(e).__name__, "-", str(e).split(chr(10))[0][:200])
