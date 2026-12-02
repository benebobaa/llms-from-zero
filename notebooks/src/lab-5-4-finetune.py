# %% [markdown]
# # Lab 5.4 · From predictor to assistant
#
# **Goal:** see what instruction tuning changes in a real model, then do it yourself. You will put the
# same prompts to a base model and its instruction-tuned sibling, print the chat template as tokens,
# build the loss mask that trains only on the answer, write LoRA by hand on `nn.Linear`, fine-tune a
# 0.5 B-parameter model on a small instruction set that **you** (the book's author) wrote, measure what
# full fine-tuning and LoRA at three ranks cost in memory and time, run a tiny DPO step, and break
# fine-tuning three ways.
#
# **The model.** `Qwen/Qwen2.5-0.5B-Instruct` and its base model `Qwen/Qwen2.5-0.5B`: both Apache-2.0,
# no login needed, 494,032,768 parameters, the same tokenizer and architecture. Revisions are pinned
# below so everybody loads the same weights.
#
# **The data.** A narrow task, support-ticket triage, with 160 training and 48 held-out examples that
# are generated from sentences written for this book (no copyrighted or scraped text; see the data cell).
# The DPO pairs (20 training, 8 held-out) are also written for the book.
#
# **Runs on:** a CUDA GPU with 12 GB or more (reference run: the book's RTX 3060 12 GB). A free Colab or
# Kaggle T4 (16 GB) should also fit everything except possibly the full fine-tuning row, which the code
# catches if it runs out of memory; the T4 has no bfloat16 compute, so the code switches its compute type to
# float16 and the fine-tuning loop uses a loss scaler. A loss scaler can only unscale float32 gradients, so on
# that path the LoRA adapters train in float32 and the bfloat16-weights full fine-tuning row is skipped (it needs
# bfloat16 compute). This path was tested by forcing it on the RTX 3060 (`LAB54_DTYPE=float16`), not on a T4;
# the DPO loop has no loss scaler. There is no CPU variant: a 0.5 B model on a CPU takes far too long.
#
# **Versions tested:** printed by the last cell.

# %%
import csv
import gc
import json
import math
import os
import pathlib
import platform
import random
import re
import statistics
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

SMOKE = bool(os.environ.get("LAB54_SMOKE"))  # set to 1 for a very short run that checks the code only
assert torch.cuda.is_available(), "this lab needs a CUDA GPU (see the Runs-on note above)"
DEVICE = "cuda"
cc_major = torch.cuda.get_device_capability()[0]
AMP_DTYPE = torch.bfloat16 if cc_major >= 8 else torch.float16   # Ampere (RTX 3060) has bfloat16, a T4 does not
if os.environ.get("LAB54_DTYPE") == "float16":
    AMP_DTYPE = torch.float16                                        # to test the T4 path on any card
GPU_NAME = torch.cuda.get_device_name(0)
print("GPU:", GPU_NAME, "| compute dtype:", AMP_DTYPE, "| smoke run:", SMOKE)

INSTRUCT = ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775")
BASE = ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987")


def out_dir():
    for candidate in (pathlib.Path("data"), pathlib.Path("../data")):
        if candidate.is_dir():
            d = candidate / "lab-5-4-finetune"
            d.mkdir(parents=True, exist_ok=True)
            return d
    return pathlib.Path(".")


def save_csv(name, header, rows):
    path = out_dir() / name
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    print(f"saved {path} ({len(rows)} rows)")


def load_model(spec, dtype):
    repo, rev = spec
    m = AutoModelForCausalLM.from_pretrained(repo, revision=rev, dtype=dtype).to(DEVICE)
    m.config.use_cache = True
    return m


def free():
    """Call after you dropped your last reference (x = None): give the GPU memory back."""
    gc.collect()
    torch.cuda.empty_cache()


tok = AutoTokenizer.from_pretrained(INSTRUCT[0], revision=INSTRUCT[1])
tok_base = AutoTokenizer.from_pretrained(BASE[0], revision=BASE[1])
tok.padding_side = "left"          # generation pads on the left; training pads on the right by hand
IM_START = tok.convert_tokens_to_ids("<|im_start|>")
IM_END = tok.convert_tokens_to_ids("<|im_end|>")
EOT = tok.convert_tokens_to_ids("<|endoftext|>")
EOS_IDS = [IM_END, EOT]
PAD_ID = tok.pad_token_id
print("special ids: <|im_start|>", IM_START, "| <|im_end|>", IM_END, "| <|endoftext|>", EOT, "| pad", PAD_ID)
print("same vocabulary in base and instruct:", tok.get_vocab() == tok_base.get_vocab())
print("same chat template in base and instruct:", tok.chat_template == tok_base.chat_template)
print("end-of-sequence token: base", tok_base.eos_token, "| instruct", tok.eos_token)
probe_msg = [{"role": "user", "content": "hi"}]
print("base template   :", repr(tok_base.apply_chat_template(probe_msg, tokenize=False, add_generation_prompt=True)))
print("instruct template:", repr(tok.apply_chat_template(probe_msg, tokenize=False, add_generation_prompt=True)))

# %% [markdown]
# ## 1 · Predict first
#
# Write your answers down before you run anything.
#
# 1. A pretrained model **continues** text. Give it the question "What is the capital of France?" with
#    no template. Will the base model answer it, or continue it somehow else? What will the
#    instruction-tuned model do with the same raw text?
# 2. A training example is `<system> <user turn> <assistant turn>`: about 60 tokens of prompt and 10 of
#    answer. If you compute the loss on **every** token, what fraction of the loss comes from the answer?
# 3. Qwen2.5-0.5B has 24 layers and hidden size 896. One `q_proj` layer is an `896 × 896` matrix. How many
#    numbers does a LoRA update of rank `r = 8` add for that one layer? What fraction of the layer is
#    that?
# 4. Full fine-tuning with AdamW in mixed precision needs about 16 bytes per parameter (Ch 5.1). For
#    494 M parameters, how many GB is that, before any activation? Will it fit in 12 GB?
# 5. LoRA freezes the weights. Roughly how much memory should it need, compared with full fine-tuning?
#    Which part of the bill disappears?
# 6. You fine-tune on 160 examples of one task. Will the model get **worse** at anything? How would you
#    notice?

# %% [markdown]
# ## 2 · Base model against instruction-tuned model
#
# Same prompts, same greedy decoding, two models. We first send the **raw text** (what a pure
# predictor sees), then the same question wrapped in the **chat template** (what an assistant sees).

# %%
PROMPTS = [
    "What is the capital of France?",
    "Write a haiku about rain.",
    "Explain what a GPU is in one sentence.",
    "Give me three tips for sleeping better.",
    "Translate 'good morning' into Indonesian.",
]


def chat_text(user, system=None):
    """The prompt the model sees: the chat template applied, ending where the assistant starts talking."""
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate(model, prompts, max_new_tokens=32, bs=24, sample=False, seed=0):
    """Greedy (or sampled at temperature 1) continuation. Returns [(text, stopped_by_end_token)]."""
    if sample:
        torch.manual_seed(seed)
    results = []
    for i in range(0, len(prompts), bs):
        chunk = prompts[i:i + bs]
        enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)
        kw = dict(do_sample=True, temperature=1.0, top_k=0, top_p=1.0) if sample else dict(do_sample=False)
        with torch.autocast("cuda", dtype=AMP_DTYPE):
            o = model.generate(**enc, max_new_tokens=max_new_tokens, eos_token_id=EOS_IDS,
                               pad_token_id=PAD_ID, repetition_penalty=1.0, **kw)
        L = enc["input_ids"].shape[1]
        for j in range(len(chunk)):
            toks = o[j, L:].tolist()
            stop = next((k for k, t in enumerate(toks) if t in EOS_IDS), None)
            text = tok.decode(toks[:stop] if stop is not None else toks, skip_special_tokens=False)
            results.append((text, stop is not None))
    return results


m_inst = load_model(INSTRUCT, torch.bfloat16)
m_base = load_model(BASE, torch.bfloat16)
print("parameters:", sum(p.numel() for p in m_inst.parameters()), sum(p.numel() for p in m_base.parameters()))

compare_rows = []
for mode, build in (("raw text", lambda p: p), ("chat template", chat_text)):
    prompts = [build(p) for p in PROMPTS]
    res = {"base": generate(m_base, prompts, 40), "instruct": generate(m_inst, prompts, 40)}
    for i, p in enumerate(PROMPTS):
        for name in ("base", "instruct"):
            text, stopped = res[name][i]
            compare_rows.append([mode, p, name, text, int(stopped)])
        print(f"--- [{mode}] {p}")
        for name in ("base", "instruct"):
            text, stopped = res[name][i]
            print(f"  {name:8s} {'(stops)' if stopped else '(keeps going)'}: {text!r}")
save_csv("base-vs-instruct.csv", ["input_mode", "prompt", "model", "output", "stopped_by_end_token"], compare_rows)

# %% [markdown]
# Questions: which of the four combinations behaves like an assistant? Which of them *stops* by itself
# (a model stops only when it writes an end token)? What does the base model do with the template?

# %% [markdown]
# ## 3 · The chat template, as tokens
#
# A chat model never sees "roles". It sees one long string with **special tokens** that mark where each
# turn starts and ends. The template is a small program that builds that string from a list of messages.

# %%
msgs = [{"role": "user", "content": "What is the capital of France?"}]
text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
print(text)
print("---- the same string with its newlines visible:")
print(repr(text))
ids = tok(text, add_special_tokens=False)["input_ids"]
print(f"\n{len(ids)} tokens:")
for pos, i in enumerate(ids):
    print(f"{pos:3d}  {i:7d}  {tok.decode([i])!r}")
print("\nspecial tokens used:", {t: tok.convert_tokens_to_ids(t) for t in ("<|im_start|>", "<|im_end|>")})

# %% [markdown]
# The prompt ends with `<|im_start|>assistant\n`: that is the cue "now you speak". During training the
# answer follows, then `<|im_end|>`, which teaches the model to **stop**. Without that last token a model
# keeps writing until the length limit.

# %% [markdown]
# ## 4 · Loss masking: train only on the answer
#
# Supervised fine-tuning (SFT) is the pretraining loss again, next-token cross-entropy, on prompt/response
# pairs. One change: we compute the loss only on the **response** tokens. Positions we skip get the label
# `-100`, which PyTorch's `cross_entropy` ignores.

# %%
TASK = "Triage this support message.\n\nMessage: {msg}"


def encode_example(user, response):
    """token ids of prompt + response (+ end token), and where the response starts."""
    prompt_ids = tok(chat_text(user), add_special_tokens=False)["input_ids"]
    resp_ids = tok(response + "<|im_end|>", add_special_tokens=False)["input_ids"]
    ids = prompt_ids + resp_ids
    # where the user's own text starts and ends (used later to measure the loss on prompt tokens)
    marker = "<|im_start|>user\n"
    prefix = chat_text(user)
    ustart = len(tok(prefix[:prefix.index(marker) + len(marker)], add_special_tokens=False)["input_ids"])
    uend = len(prompt_ids) - 5            # the prompt ends with <|im_end|> \n <|im_start|> assistant \n
    assert ids[uend] == IM_END
    return {"user": user, "response": response, "ids": ids, "plen": len(prompt_ids),
            "ustart": ustart, "uend": uend}


demo = encode_example(TASK.format(msg="Hello, I was charged twice for my March subscription. This is urgent."),
                      "category=billing; urgency=high")
joint = tok(chat_text(demo["user"]) + demo["response"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
print("tokenising prompt and response separately gives the same ids as tokenising the whole string:",
      joint == demo["ids"])

labels = [-100] * demo["plen"] + demo["ids"][demo["plen"]:]
mask_rows = []
print(f"{'pos':>3}  {'token':<22} {'label':>8}  trained?")
for pos, (i, lab) in enumerate(zip(demo["ids"], labels)):
    role = "system" if pos < demo["ustart"] else ("user" if pos < demo["uend"] else ("template" if pos < demo["plen"] else "answer"))
    mask_rows.append([pos, i, tok.decode([i]), role, lab, int(lab != -100)])
    if pos < 3 or pos >= demo["plen"] - 8 or pos in range(demo["ustart"], demo["ustart"] + 3):
        print(f"{pos:3d}  {tok.decode([i])!r:<22} {lab:8d}  {'YES' if lab != -100 else '.'}")
    elif pos == 3:
        print("     ...")
n_resp = sum(1 for l in labels if l != -100)
print(f"\n{len(labels)} tokens in total, {n_resp} in the loss ({n_resp / len(labels):.1%}); "
      f"without the mask the loss would average over the {len(labels) - 1} predicted positions (the first token is never predicted), "
      f"so the answer would be {n_resp / (len(labels) - 1):.1%} of them")
save_csv("chat-template-tokens.csv", ["position", "token_id", "token", "part", "label", "in_loss"], mask_rows)

# %% [markdown]
# The masked loss written by hand. The model's logits at position `t` predict token `t + 1`, so we shift
# by one; the mean runs over the positions whose label is not `-100`. We check it against the library.

# %%
def collate(exs, mask=True):
    L = max(len(e["ids"]) for e in exs)
    ids = torch.full((len(exs), L), PAD_ID, dtype=torch.long)
    att = torch.zeros((len(exs), L), dtype=torch.long)
    lab = torch.full((len(exs), L), -100, dtype=torch.long)
    for i, e in enumerate(exs):
        n = len(e["ids"])
        t = torch.tensor(e["ids"])
        ids[i, :n] = t
        att[i, :n] = 1
        lab[i, :n] = t.clone()
        if mask:
            lab[i, :e["plen"]] = -100
    return ids.to(DEVICE), att.to(DEVICE), lab.to(DEVICE)


def masked_ce(logits, lab):
    V = logits.shape[-1]
    return F.cross_entropy(logits[:, :-1].float().reshape(-1, V), lab[:, 1:].reshape(-1), ignore_index=-100)


ids_t, att_t, lab_t = collate([demo])
with torch.no_grad(), torch.autocast("cuda", dtype=AMP_DTYPE):
    out = m_inst(input_ids=ids_t, attention_mask=att_t, labels=lab_t)
mine = masked_ce(out.logits, lab_t)
print(f"loss by hand {mine.item():.5f} | the library's {out.loss.item():.5f} | difference {abs(mine.item() - out.loss.item()):.2e}")
lab_all = collate([demo], mask=False)[2]
print(f"same example, loss on every token (no mask): {masked_ce(out.logits, lab_all).item():.5f}")

# %% [markdown]
# ## 5 · LoRA by hand
#
# Full fine-tuning updates every weight. **LoRA** (low-rank adaptation) freezes the pretrained matrix `W`
# (shape `[out, in]`) and learns a small correction `ΔW = (alpha / r) · B A`, with `A` of shape
# `[r, in]` and `B` of shape `[out, r]`. The layer computes `y = x Wᵀ + (alpha / r) · (x Aᵀ) Bᵀ`.
# `B` starts at zero, so at step 0 the model is exactly the pretrained one. Only `A` and `B` get gradients
# and optimizer state.

# %%
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base, self.r, self.scale, self.enabled = base, r, alpha / r, True
        dev = base.weight.device
        self.A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=dev))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))   # the same start as nn.Linear's own weight

    def forward(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        z = F.linear(F.linear(x.to(self.A.dtype), self.A), self.B) * self.scale
        return y + z.to(y.dtype)

    @torch.no_grad()
    def merged_weight(self):
        return self.base.weight + (self.scale * (self.B @ self.A)).to(self.base.weight.dtype)


TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def apply_lora(model, r, alpha=None, targets=TARGETS):
    """Freeze every weight, wrap the target nn.Linear layers. Returns the number of trainable parameters."""
    alpha = alpha if alpha is not None else 2 * r
    for p in model.parameters():
        p.requires_grad_(False)
    for _, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            if cname in targets and isinstance(child, nn.Linear):
                setattr(mod, cname, LoRALinear(child, r, alpha))
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def set_lora(model, enabled):
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.enabled = enabled


# one layer, worked: q_proj is 896 -> 896
d = 896
for r in (4, 8, 16):
    full = d * d
    lora = r * d + d * r
    print(f"q_proj {d}x{d}: full {full:,} | LoRA r={r}: A {r}x{d} + B {d}x{r} = {lora:,}  ({lora / full:.2%} of the layer)")

# check 1: B = 0 means the layer starts out identical to the frozen one
torch.manual_seed(0)
lin = nn.Linear(d, d).to(DEVICE)
x = torch.randn(4, d, device=DEVICE)
wrapped = LoRALinear(lin, r=8, alpha=16)
print("\nat step 0 the output is unchanged:", torch.equal(wrapped(x), lin(x)))

# check 2: after training B is not zero; merging W + (alpha/r) B A into one matrix gives the same output
with torch.no_grad():
    wrapped.B.normal_(0, 0.05)
merged = nn.Linear(d, d).to(DEVICE)
with torch.no_grad():
    merged.weight.copy_(wrapped.merged_weight())
    merged.bias.copy_(lin.bias)
print("merged layer equals the layer with adapters: max abs difference "
      f"{(wrapped(x) - merged(x)).abs().max().item():.2e}  (float32 rounding)")

# check 3: gradients reach A and B only (freeze W and its bias first, as apply_lora does for a whole model)
lin.weight.requires_grad_(False)
lin.bias.requires_grad_(False)
loss = wrapped(x).square().mean()
loss.backward()
print("gradient on W:", lin.weight.grad, "| on A:", wrapped.A.grad is not None, "| on B:", wrapped.B.grad is not None)

# %%
# the whole model: count what LoRA adds for r = 4, 8, 16 on all seven linear layers of every block
cfg = m_inst.config
print(f"{cfg.num_hidden_layers} layers, hidden {cfg.hidden_size}, MLP {cfg.intermediate_size}, "
      f"{cfg.num_attention_heads} query heads, {cfg.num_key_value_heads} key/value heads")
layer0 = m_inst.model.layers[0]
shapes = {}
for name, mod in list(layer0.self_attn.named_children()) + list(layer0.mlp.named_children()):
    if name in TARGETS:
        shapes[name] = (mod.in_features, mod.out_features)
param_rows = []
tot = {4: 0, 8: 0, 16: 0}
for name, (fin, fout) in shapes.items():
    row = [name, fin, fout, fin * fout]
    for r in (4, 8, 16):
        row.append(r * (fin + fout))
        tot[r] += r * (fin + fout)
    param_rows.append(row)
    print(f"  {name:10s} [{fout:5d} x {fin:5d}]  W {fin * fout:>10,}   r=4 {row[4]:>8,}  r=8 {row[5]:>8,}  r=16 {row[6]:>8,}")
L = cfg.num_hidden_layers
total_model = sum(p.numel() for p in m_inst.parameters())
print(f"one block, all seven layers: r=4 {tot[4]:,}  r=8 {tot[8]:,}  r=16 {tot[16]:,}")
for r in (4, 8, 16):
    print(f"whole model r={r}: {L} x {tot[r]:,} = {L * tot[r]:,} trainable = {L * tot[r] / total_model:.2%} of {total_model:,}")
save_csv("lora-params.csv", ["layer", "in_features", "out_features", "full_params", "lora_r4", "lora_r8", "lora_r16"], param_rows)

# the same count from the peft library, as a check on our own code
try:
    from peft import LoraConfig, get_peft_model
    m_tmp = load_model(INSTRUCT, torch.bfloat16)
    pm = get_peft_model(m_tmp, LoraConfig(r=8, lora_alpha=16, target_modules=list(TARGETS), lora_dropout=0.0))
    peft_trainable, peft_all = pm.get_nb_trainable_parameters()
    print(f"\npeft r=8 on the same seven layers: {peft_trainable:,} trainable of {peft_all:,} (ours: {L * tot[8]:,})")
    pm = m_tmp = None
    free()
except ImportError:
    print("\npeft is not installed: skip this check (pip install peft)")

# %% [markdown]
# ## 6 · The data: a narrow task, written for this book
#
# The task: read a customer's message and answer in **one fixed line**, `category=<billing|shipping|account|technical>;
# urgency=<high|low>`. The instruction does not describe the format: the model has to *learn* it, which is
# what a narrow fine-tune is for.
#
# The sentences below are written by the book's author. Each message is built from an opener, one
# "issue" sentence (which decides the category) and a closer (which decides the urgency: a demand for
# fast action means `high`; "no rush", thanks or no closer means `low`). The **held-out** set uses
# issue sentences that never appear in training. Its openers and closers are only partly new: 40 % of the
# messages (`use_held` below is false) take their closer from the training lists, and every opener is drawn from
# the training and held-out lists together. A model that merely memorises training messages still cannot
# score well on it, because every issue sentence is new.

# %%
ISSUES = {
    "billing": (
        ["I was charged twice for my March subscription.",
         "The invoice shows a plan I never signed up for.",
         "My refund from last week still has not arrived.",
         "Why did the price on my receipt go up this month?",
         "I need a copy of last quarter's invoice for my accountant.",
         "My card was declined even though it has enough balance.",
         "Please cancel the automatic renewal and refund the unused months.",
         "There is a tax line on my bill that I do not understand.",
         "I upgraded my plan but I was billed the old price.",
         "The coupon code I used was not applied at checkout."],
        ["I see a payment on my statement that I did not make.",
         "Can you split this month's charge between two credit cards?",
         "My discount disappeared from the latest bill.",
         "The receipt has the wrong company name on it."]),
    "shipping": (
        ["My parcel has been stuck at the sorting centre for six days.",
         "The tracking page says delivered but nothing is at my door.",
         "I ordered a blue jacket and received a red one.",
         "The box arrived crushed and the lamp inside is broken.",
         "Can I change the delivery address for my order?",
         "My order was supposed to arrive on Monday and it is still not here.",
         "Only two of my three items were in the package.",
         "The courier left my package with a neighbour I do not know.",
         "How long does delivery to Bandung usually take?",
         "I want to return the shoes I bought last week."],
        ["The delivery driver could not find my building and sent the parcel back.",
         "My package was marked as lost by the carrier.",
         "I need to reschedule the delivery to Saturday.",
         "The label on my parcel has a misspelled street name."]),
    "account": (
        ["I cannot log in because the reset email never arrives.",
         "Please change the email address on my account.",
         "I think someone else is using my account.",
         "How do I delete my account and all my data?",
         "My username shows the wrong spelling of my name.",
         "I turned on two-factor login and lost my phone.",
         "Can I merge my two accounts into one?",
         "I was locked out after too many password attempts.",
         "I want to add my colleague as a second user on our team plan.",
         "The profile photo I uploaded disappears every time I sign out."],
        ["My account was suspended and I do not know why.",
         "I want to change my account from personal to business.",
         "I forgot which email address I used to register.",
         "Please update my phone number for verification codes."]),
    "technical": (
        ["The app crashes every time I open the settings page.",
         "The export button does nothing when I click it.",
         "Uploads fail with a timeout after about thirty seconds.",
         "The dashboard shows an error 500 since this morning.",
         "Dark mode makes the text unreadable on my tablet.",
         "The search bar returns no results for words that I know exist.",
         "Notifications arrive hours late on my phone.",
         "The page keeps loading forever on my laptop.",
         "Your API returns an empty list for projects I can see in the web app.",
         "The mobile app freezes when I scroll the long list."],
        ["The PDF report comes out blank when I download it.",
         "Syncing between my phone and my desktop stopped working.",
         "The website looks broken in my browser, the buttons overlap.",
         "Voice input in the app types random characters."]),
}
OPENERS_TRAIN = ["Hello,", "Hi team,", "Good morning,", "Hey there,", "To whom it may concern,", "Hello support,", ""]
OPENERS_HELD = ["Dear support,", "Hi, it's me again,", "Good evening,"]
HIGH_TRAIN = ["I need this fixed today.", "This is urgent.", "Please answer as soon as possible.",
              "My deadline is tonight.", "I cannot work until this is solved."]
HIGH_HELD = ["Please respond immediately.", "It is blocking my whole team right now."]
LOW_TRAIN = ["No rush.", "Whenever you have time is fine.", "Thanks in advance.", "Just letting you know.",
             "Have a nice day.", ""]
LOW_HELD = ["There is no hurry at all.", "Thank you for your help."]


def make_message(rng, issue, urgency, openers, highs, lows):
    closer = rng.choice(highs if urgency == "high" else lows)
    return " ".join(p for p in (rng.choice(openers), issue, closer) if p)


rng = random.Random(54)
train_raw, held_raw = [], []
for cat, (tr_issues, he_issues) in ISSUES.items():
    for issue in tr_issues:                       # 40 issue sentences x 4 = 160 training examples
        for k in range(4):
            urg = "high" if k % 2 == 0 else "low"
            train_raw.append((make_message(rng, issue, urg, OPENERS_TRAIN, HIGH_TRAIN, LOW_TRAIN), cat, urg))
    for issue in he_issues:                       # 16 unseen issue sentences x 3 = 48 held-out examples
        for k in range(3):
            urg = ("high", "low", rng.choice(["high", "low"]))[k]
            use_held = rng.random() < 0.6
            msg = make_message(rng, issue, urg, OPENERS_TRAIN + OPENERS_HELD,
                               HIGH_HELD if use_held else HIGH_TRAIN, LOW_HELD if use_held else LOW_TRAIN)
            held_raw.append((msg, cat, urg))
rng.shuffle(train_raw)
rng.shuffle(held_raw)
assert not {m for m, _, _ in train_raw} & {m for m, _, _ in held_raw}
if SMOKE:
    train_raw, held_raw = train_raw[:32], held_raw[:12]


def answer(cat, urg):
    return f"category={cat}; urgency={urg}"


TRAIN = [dict(encode_example(TASK.format(msg=m), answer(c, u)), cat=c, urg=u) for m, c, u in train_raw]
HELD = [dict(encode_example(TASK.format(msg=m), answer(c, u)), cat=c, urg=u) for m, c, u in held_raw]
print(len(TRAIN), "training and", len(HELD), "held-out examples")
for e in TRAIN[:3] + HELD[:2]:
    print("-", e["user"].split("Message: ")[1], "->", e["response"])
lens = [len(e["ids"]) for e in TRAIN]
resp_lens = [len(e["ids"]) - e["plen"] for e in TRAIN]
print(f"training sequences: {min(lens)}-{max(lens)} tokens (mean {statistics.mean(lens):.1f}); "
      f"answer part {statistics.mean(resp_lens):.1f} tokens on average "
      f"= {sum(resp_lens) / sum(lens):.1%} of all training tokens")
save_csv("triage-train.csv", ["message", "category", "urgency"], train_raw)
save_csv("triage-heldout.csv", ["message", "category", "urgency"], held_raw)

# %% [markdown]
# ## 7 · The training and evaluation code
#
# Everything below is plain PyTorch: batches padded on the right, the masked loss from section 4, AdamW,
# a short warm-up and linear decay, gradient clipping at 1.0. `finetune` does one complete run and
# reports what the lab measures: trainable parameters, peak GPU memory (`torch.cuda.max_memory_allocated`,
# which includes the weights) and time per step.

# %%
FMT = re.compile(r"^category=(billing|shipping|account|technical); urgency=(high|low)$")
CATS = list(ISSUES)


def score(output, cat, urg):
    o = output.strip()
    m = FMT.match(o)
    mentioned = [c for c in CATS if c in o.lower()]
    first = FMT.match(o.split("\n")[0].strip())
    return {"format_ok": bool(m), "exact": bool(m) and m.group(1) == cat and m.group(2) == urg,
            "category_ok": mentioned == [cat], "urgency_ok": bool(m) and m.group(2) == urg,
            # the first line alone is right, even if the model did not stop after it
            "first_line_exact": bool(first) and first.group(1) == cat and first.group(2) == urg}


def evaluate_generation(model, examples, prompt_fn=None, max_new_tokens=32):
    """Greedy answers to the examples' prompts; returns metric fractions and the raw outputs."""
    prompt_fn = prompt_fn or chat_text
    outs = generate(model, [prompt_fn(e["user"]) for e in examples], max_new_tokens)
    sc = [score(t, e["cat"], e["urg"]) for (t, _), e in zip(outs, examples)]
    agg = {k: sum(s[k] for s in sc) / len(sc) for k in ("format_ok", "exact", "category_ok", "urgency_ok", "first_line_exact")}
    agg["stopped"] = sum(flag for _, flag in outs) / len(outs)       # share of answers that ended with an end token
    return agg, [t for t, _ in outs]


@torch.no_grad()
def eval_loss(model, examples, part="response", bs=16):
    """Mean next-token loss (nats) on the response tokens, or on the tokens of the user's own message."""
    tot, n = 0.0, 0
    for i in range(0, len(examples), bs):
        chunk = examples[i:i + bs]
        ids, att, _ = collate(chunk)
        lab = torch.full_like(ids, -100)
        for j, e in enumerate(chunk):
            lo, hi = (e["plen"], len(e["ids"])) if part == "response" else (e["ustart"], e["uend"])
            lab[j, lo:hi] = ids[j, lo:hi]
        with torch.autocast("cuda", dtype=AMP_DTYPE):
            logits = model(input_ids=ids, attention_mask=att).logits
        k = (lab[:, 1:] != -100).sum().item()
        tot += masked_ce(logits, lab).item() * k
        n += k
    return tot / n


class SkipRun(Exception):
    """A run that cannot work on this card (recorded as skipped, not as an error)."""


def finetune(spec=INSTRUCT, method="lora", r=8, alpha=None, lr=2e-4, epochs=3, bs=8, train=None, mask=True,
             seed=0, weight_dtype=torch.bfloat16, per_epoch=False, label=""):
    """One complete fine-tuning run. method: 'lora' (our LoRALinear) or 'full'."""
    train = train if train is not None else TRAIN
    torch.cuda.empty_cache()
    pre = torch.cuda.memory_allocated()          # whatever else is on the GPU: subtracted from the numbers
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    wdtype = weight_dtype
    model = load_model(spec, wdtype)
    weights_bytes = torch.cuda.memory_allocated() - pre
    n_total = sum(p.numel() for p in model.parameters())
    if method == "lora":
        n_train = apply_lora(model, r, alpha)
    else:
        n_train = sum(p.numel() for p in model.parameters())
    params = [p for p in model.parameters() if p.requires_grad]
    if AMP_DTYPE == torch.float16:
        # float16 path (a T4): the loss scaler can only unscale float32 gradients
        if method == "full" and wdtype != torch.float32:
            model = None
            free()
            raise SkipRun("needs bfloat16 compute: with a loss scaler, full fine-tuning needs float32 weights")
        for p in params:
            p.data = p.data.float()               # LoRA adapters train in float32; the frozen weights stay 16-bit
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(train) / bs)
    total_steps = epochs * steps_per_epoch
    warm = max(1, total_steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, 1 - s / total_steps))
    scaler = torch.amp.GradScaler(enabled=(AMP_DTYPE == torch.float16))
    rng = random.Random(seed)
    model.train()
    losses, step_times, hist = [], [], []
    for ep in range(epochs):
        order = list(range(len(train)))
        rng.shuffle(order)
        for i in range(0, len(order), bs):
            ids, att, lab = collate([train[j] for j in order[i:i + bs]], mask=mask)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=AMP_DTYPE):
                logits = model(input_ids=ids, attention_mask=att).logits
            loss = masked_ce(logits, lab)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            torch.cuda.synchronize()
            step_times.append(time.perf_counter() - t0)
            losses.append(loss.item())
        if per_epoch:
            model.eval()
            hist.append({"epoch": ep + 1,
                         "train_loss": eval_loss(model, train[:64]),
                         "heldout_loss": eval_loss(model, HELD)})
            model.train()
    model.eval()
    peak = torch.cuda.max_memory_allocated() - pre
    res = {"label": label, "model": spec[0], "method": method, "rank": r if method == "lora" else "",
           "alpha": (alpha if alpha is not None else 2 * r) if method == "lora" else "",
           "weights_dtype": str(wdtype).replace("torch.", ""), "lr": lr, "epochs": epochs, "batch_size": bs,
           "steps": total_steps, "trainable_params": n_train, "total_params": n_total,
           "trainable_pct": 100 * n_train / n_total, "weights_mib": weights_bytes / 2**20, "peak_mib": peak / 2**20,
           "median_step_s": statistics.median(step_times[2:] if len(step_times) > 3 else step_times),
           "train_s": sum(step_times), "last_epoch_loss": statistics.mean(losses[-steps_per_epoch:]),
           "losses": losses, "hist": hist, "model_obj": model}
    return res


def metrics_of(res, examples=None):
    ex = examples if examples is not None else HELD
    agg, outs = evaluate_generation(res["model_obj"], ex)
    return agg, outs


# %% [markdown]
# ## 8 · Fine-tune with LoRA and look at before and after
#
# First the **baselines**: how do the untuned base and instruct models do on the 48 held-out messages
# (the instruction never states the output format)? Then one LoRA run on the instruct model: rank 8,
# `alpha = 16`, learning rate `2e-4`, 3 epochs.

# %%
EPOCHS = 1 if SMOKE else 3
base_scores = {}
for name, m in (("instruct (untuned)", m_inst), ("base (untuned)", m_base)):
    agg, outs = evaluate_generation(m, HELD)
    hl_ = eval_loss(m, HELD)
    base_scores[name] = (agg, outs, hl_)
    print(f"{name:20s}", {k: f"{v:.1%}" for k, v in agg.items()}, f"| held-out loss on the answer tokens {hl_:.3f}")
print("\nwhat the untuned instruct model answers to three held-out messages:")
for e, o in list(zip(HELD, base_scores["instruct (untuned)"][1]))[:3]:
    print("  msg:", e["user"].split("Message: ")[1])
    print("  ->", repr(o), "| expected:", e["response"])
m_base = m = None
free()

# %%
main = finetune(INSTRUCT, "lora", r=8, lr=2e-4, epochs=EPOCHS, per_epoch=True, label="main")
print(f"trainable {main['trainable_params']:,} of {main['total_params']:,} ({main['trainable_pct']:.2f}%), "
      f"{main['median_step_s'] * 1000:.0f} ms per step, {main['train_s']:.1f} s in total")
print("loss at step 1:", f"{main['losses'][0]:.4f}", "| step 5:", f"{main['losses'][min(4, len(main['losses']) - 1)]:.4f}",
      "| last step:", f"{main['losses'][-1]:.4f}")
for h in main["hist"]:
    print(f"epoch {h['epoch']}: train loss {h['train_loss']:.4f}  held-out loss {h['heldout_loss']:.4f}")
agg_main, outs_main = metrics_of(main)
print("\nafter LoRA r=8 on the instruct model:", {k: f"{v:.1%}" for k, v in agg_main.items()})
save_csv("training-curve.csv", ["step", "train_loss"], [[i + 1, f"{l:.5f}"] for i, l in enumerate(main["losses"])])

# %%
ba_rows = []
print(f"{'expected':32s} {'before (instruct, untuned)':48s} after (LoRA r=8)")
for e, b, a in zip(HELD, base_scores["instruct (untuned)"][1], outs_main):
    ba_rows.append([e["user"].split("Message: ")[1], e["response"], b, a])
for row in ba_rows[:6]:
    print(f"{row[1]:32s} {row[2][:46]!r:48s} {row[3]!r}")
save_csv("before-after.csv", ["message", "expected", "instruct_untuned", "instruct_lora_r8"], ba_rows)

# %% [markdown]
# ## 9 · What does it cost? Full fine-tuning against LoRA r = 4, 8, 16
#
# Same data, same 3 epochs, same batch (8). Full fine-tuning is run twice. With **float32 weights** (so a small update
# is not lost to rounding) and bfloat16 autocast it costs weights 4 + gradients 4 + AdamW state 8 = 16 bytes per
# parameter (Ch 5.1); if that does not fit, the code records the out-of-memory error. With **bfloat16 weights**
# it costs 2 + 2 + 4 = 8 bytes per parameter, but a bfloat16 weight has only about 3 significant digits, so
# updates of size `1e-5` can round away. LoRA keeps the frozen weights in bfloat16 (2 bytes), and only the adapters have
# gradients and state. One extra row, "LoRA r=8, float32 weights", separates the effect of *LoRA* from the
# effect of *bfloat16 weights*. Learning rates differ on purpose: `1e-5` for full fine-tuning, `2e-4` for
# LoRA, the usual ranges.

# %%
main.pop("model_obj")
m_inst = None          # nothing else may sit on the GPU while we measure peak memory
free()
print("memory allocated before the measurements:", torch.cuda.memory_allocated() / 2**20, "MiB")
configs = [
    ("full fine-tuning (fp32 weights)", INSTRUCT, "full", 0, 1e-5, torch.float32),
    ("full fine-tuning (bf16 weights)", INSTRUCT, "full", 0, 1e-5, torch.bfloat16),
    ("LoRA r=4", INSTRUCT, "lora", 4, 2e-4, torch.bfloat16),
    ("LoRA r=8", INSTRUCT, "lora", 8, 2e-4, torch.bfloat16),
    ("LoRA r=16", INSTRUCT, "lora", 16, 2e-4, torch.bfloat16),
    ("LoRA r=8 (fp32 weights)", INSTRUCT, "lora", 8, 2e-4, torch.float32),
    ("LoRA r=8 on the base model", BASE, "lora", 8, 2e-4, torch.bfloat16),
]
HEADER = ["run", "model", "method", "rank", "alpha", "weights_dtype", "lr", "epochs", "batch_size", "steps",
          "trainable_params", "total_params", "trainable_pct", "weights_mib", "peak_mib", "median_step_ms",
          "train_s", "last_epoch_loss", "heldout_loss", "format_ok", "exact", "category_ok", "urgency_ok",
          "first_line_exact", "stopped", "predicted_static_mib"]
measure_rows = []


def row_of(res, agg, hl):
    n_ = res["total_params"]
    if res["method"] == "full":
        static = n_ * (16 if res["weights_dtype"] == "float32" else 8)
    else:
        static = n_ * (4 if res["weights_dtype"] == "float32" else 2) + res["trainable_params"] * 16
    return [res["label"], res["model"], res["method"], res["rank"], res["alpha"], res["weights_dtype"], res["lr"],
            res["epochs"], res["batch_size"], res["steps"], res["trainable_params"], res["total_params"],
            f"{res['trainable_pct']:.3f}", f"{res['weights_mib']:.0f}", f"{res['peak_mib']:.0f}",
            f"{res['median_step_s'] * 1000:.1f}", f"{res['train_s']:.1f}", f"{res['last_epoch_loss']:.4f}",
            f"{hl:.4f}", f"{agg['format_ok']:.4f}", f"{agg['exact']:.4f}", f"{agg['category_ok']:.4f}",
            f"{agg['urgency_ok']:.4f}", f"{agg['first_line_exact']:.4f}", f"{agg['stopped']:.4f}", f"{static / 2**20:.0f}"]


# untuned references (no training: zero trainable parameters)
for name, (agg, _, hl_) in base_scores.items():
    measure_rows.append([name, INSTRUCT[0] if "instruct" in name else BASE[0], "none", "", "", "bfloat16", "", 0, "", 0,
                         0, 494032768, "0.000", "", "", "", "", "", f"{hl_:.4f}", f"{agg['format_ok']:.4f}",
                         f"{agg['exact']:.4f}", f"{agg['category_ok']:.4f}", f"{agg['urgency_ok']:.4f}",
                         f"{agg['first_line_exact']:.4f}", f"{agg['stopped']:.4f}", ""])

for label, spec, method, r, lr, wd in configs:
    print(f"[{label}] GPU memory free before loading: {torch.cuda.mem_get_info()[0] / 2**20:,.0f} MiB of {torch.cuda.mem_get_info()[1] / 2**20:,.0f}")
    try:
        res = finetune(spec, method, r=r or 8, lr=lr, epochs=EPOCHS, weight_dtype=wd, label=label)
    except SkipRun as why:
        print(f"{label:34s} SKIPPED: {why}")
        measure_rows.append([label, spec[0], method, r or "", "", str(wd).replace("torch.", ""), lr, EPOCHS, 8,
                             "", "", "", "", "", "skipped", "", "", "", "", "", "", "", "", "", "", ""])
        continue
    except torch.OutOfMemoryError as err:
        torch.cuda.empty_cache()
        print(f"{label:34s} OUT OF MEMORY: {str(err)[:110]}")
        measure_rows.append([label, spec[0], method, r or "", "", str(wd).replace("torch.", ""), lr, EPOCHS, 8,
                             "", "", "", "", "", "OOM", "", "", "", "", "", "", "", "", "", "", ""])
        free()
        continue
    agg, outs_ = metrics_of(res)
    hl = eval_loss(res["model_obj"], HELD)
    measure_rows.append(row_of(res, agg, hl))
    if spec == BASE:
        print("   base model + LoRA, three held-out answers:", [o_[:60] for o_ in outs_[:3]])
        save_csv("base-lora-outputs.csv", ["message", "expected", "output"],
                 [[e["user"].split("Message: ")[1], e["response"], o_] for e, o_ in zip(HELD, outs_)])
    print(f"{label:34s} trainable {res['trainable_params']:>11,} ({res['trainable_pct']:6.2f}%)  "
          f"peak {res['peak_mib']:7.0f} MiB  step {res['median_step_s'] * 1000:6.1f} ms  total {res['train_s']:5.1f} s  "
          f"held-out loss {hl:.4f}  exact {agg['exact']:.1%}  first line right {agg['first_line_exact']:.1%}  stops by itself {agg['stopped']:.1%}")
    res = None
    free()
save_csv("finetune-measure.csv", HEADER, measure_rows)

# %% [markdown]
# The base-model row stands out: its answers start right but it never learns to *stop*. One suspect is the
# end token `<|im_end|>`: a base model has hardly seen it, and LoRA changes only the seven linear layers of
# each block, never the embedding table (which the output layer shares). Compare that token's row in the
# base and the instruct model, against an ordinary token.

# %%
mb = AutoModelForCausalLM.from_pretrained(BASE[0], revision=BASE[1], dtype=torch.float32)
mi = AutoModelForCausalLM.from_pretrained(INSTRUCT[0], revision=INSTRUCT[1], dtype=torch.float32)
Eb, Ei = mb.get_input_embeddings().weight.detach(), mi.get_input_embeddings().weight.detach()
emb_rows = []
for name, tid in (("<|im_start|>", IM_START), ("<|im_end|>", IM_END), (" the", tok(" the", add_special_tokens=False)["input_ids"][0]),
                  (" Paris", tok(" Paris", add_special_tokens=False)["input_ids"][0])):
    a, b = Eb[tid], Ei[tid]
    emb_rows.append([name, tid, f"{a.norm():.4f}", f"{b.norm():.4f}", f"{(b - a).norm() / a.norm():.4f}",
                     f"{F.cosine_similarity(a, b, dim=0):.4f}"])
    print(f"{name:14s} id {tid:6d} | norm in base {a.norm():.4f}, in instruct {b.norm():.4f} | "
          f"relative change {(b - a).norm() / a.norm():.4f} | cosine {F.cosine_similarity(a, b, dim=0):.4f}")
print(f"mean row norm over the whole table: base {Eb.norm(dim=1).mean():.4f}, instruct {Ei.norm(dim=1).mean():.4f}")
save_csv("embedding-rows.csv", ["token", "id", "norm_base", "norm_instruct", "relative_change", "cosine"], emb_rows)
mb = mi = Eb = Ei = None
free()

# %%
# the bill, predicted from bytes per parameter (Ch 5.1), against what was measured
N = 494_032_768
GiB = 2**30
print(f"full fine-tuning, static state: {N:,} x (4 weights + 4 gradients + 8 AdamW) = {N * 16 / 2**20:,.0f} MiB")
for r in (4, 8, 16):
    n_lora = L * tot[r]
    static = N * 2 + n_lora * 16
    print(f"LoRA r={r}: frozen weights {N * 2 / 2**20:,.0f} MiB + {n_lora:,} adapter params x 16 bytes = "
          f"{n_lora * 16 / 2**20:,.0f} MiB -> static state {static / 2**20:,.0f} MiB")
vocab = cfg.vocab_size
longest = max(len(e["ids"]) for e in TRAIN)
print(f"\none batch of logits: 8 sequences x at most {longest} tokens (the longest training example) x {vocab:,} vocabulary "
      f"x 4 bytes (float32) = {8 * longest * vocab * 4 / 2**20:,.0f} MiB, before the copy made for the loss")

# %% [markdown]
# ## 10 · Preference tuning: the DPO loss, and one tiny DPO run
#
# SFT shows the model *good answers*. **Preference tuning** shows it a *better and a worse* answer to the
# same prompt. DPO (direct preference optimisation) does it with one loss and no separate reward model.
# For a prompt `x`, a chosen answer `y_w` and a rejected answer `y_l`, with `π` the model being trained
# and `π_ref` a frozen copy of the starting model, and `β` a constant (we use 0.1):
#
# `loss = −log σ( β · [ (log π(y_w|x) − log π_ref(y_w|x)) − (log π(y_l|x) − log π_ref(y_l|x)) ] )`
#
# Each `log π(y|x)` is the **sum** of the log-probabilities of the answer's tokens (the same numbers as the
# SFT loss, summed instead of averaged). The loss falls when the model raises the chosen answer's
# probability relative to the reference, and lowers the rejected one's.

# %%
def dpo_loss(pw, pl, rw, rl, beta):
    margin = beta * ((pw - rw) - (pl - rl))
    return -F.logsigmoid(margin), margin


# a worked number with made-up log-probabilities
pw, rw, pl, rl, beta = map(torch.tensor, (-12.0, -13.5, -20.0, -19.0, 0.1))
loss_w, margin_w = dpo_loss(pw, pl, rw, rl, beta)
print("chosen:   log pi = -12.0, log pi_ref = -13.5  -> change +1.5")
print("rejected: log pi = -20.0, log pi_ref = -19.0  -> change -1.0")
print(f"margin = beta x (1.5 - (-1.0)) = 0.1 x 2.5 = {margin_w.item():.4f}")
print(f"sigma(margin) = {torch.sigmoid(margin_w).item():.4f}  ->  loss = -ln {torch.sigmoid(margin_w).item():.4f} = {loss_w.item():.4f}")
print(f"at the start the policy equals the reference: margin 0, loss = ln 2 = {math.log(2):.4f}")
print(f"if the margin reaches 2.0: loss {dpo_loss(torch.tensor(20.), torch.tensor(0.), torch.tensor(0.), torch.tensor(0.), 0.1)[0].item():.4f}")
save_csv("dpo-worked.csv", ["quantity", "value"],
         [["log_pi_chosen", -12.0], ["log_ref_chosen", -13.5], ["log_pi_rejected", -20.0], ["log_ref_rejected", -19.0],
          ["beta", 0.1], ["margin", f"{margin_w.item():.4f}"], ["sigmoid_margin", f"{torch.sigmoid(margin_w).item():.4f}"],
          ["loss", f"{loss_w.item():.4f}"], ["loss_at_margin_0", f"{math.log(2):.4f}"]])

# %% [markdown]
# **The preference we teach.** Twenty pairs written for the book (8 more held out): for a plain factual
# question, the *chosen* answer is the bare fact, the *rejected* one is the same fact wrapped in filler.
# The reference model needs no second copy in memory: it is the same network with the LoRA adapters
# switched off (`B = 0` means the adapted model *is* the reference at step 0).

# %%
QA = [
    ("What is the capital of Japan?", "Tokyo.", "The capital city of Japan is Tokyo, which is located on the eastern coast of the island of Honshu."),
    ("How many days are in a week?", "Seven.", "A week has seven days: Monday, Tuesday, Wednesday, Thursday, Friday, Saturday and Sunday."),
    ("What gas do plants absorb from the air?", "Carbon dioxide.", "Plants absorb carbon dioxide from the air and use it with sunlight and water to make sugar."),
    ("Which planet is closest to the Sun?", "Mercury.", "Mercury is the planet closest to the Sun, and it is also the smallest planet in our solar system."),
    ("What is 12 times 3?", "36.", "Twelve multiplied by three equals thirty-six, because twelve plus twelve plus twelve is thirty-six."),
    ("What is the chemical symbol for gold?", "Au.", "The chemical symbol for gold is Au, which comes from the Latin word aurum."),
    ("Who wrote the play Romeo and Juliet?", "William Shakespeare.", "Romeo and Juliet was written by the English playwright William Shakespeare in the late sixteenth century."),
    ("What is the largest ocean on Earth?", "The Pacific Ocean.", "The largest ocean on Earth is the Pacific Ocean, which is larger than any other ocean."),
    ("What do bees make?", "Honey.", "Bees make honey from the nectar of flowers, and they store it in their hives."),
    ("How many sides does a hexagon have?", "Six.", "A hexagon is a flat shape with six straight sides and six corners."),
    ("What is the freezing point of water in Celsius?", "0 degrees.", "Water freezes at zero degrees Celsius under normal atmospheric pressure."),
    ("Which language is spoken in Brazil?", "Portuguese.", "The main language spoken in Brazil is Portuguese, because Brazil was once a colony of Portugal."),
    ("What is the opposite of hot?", "Cold.", "The opposite of hot is cold, and the words warm and cool sit between the two."),
    ("What organ pumps blood around the body?", "The heart.", "The heart is the organ that pumps blood around the body through a network of vessels."),
    ("Which season comes after winter?", "Spring.", "Spring comes after winter, and it is the season when many plants begin to grow again."),
    ("How many minutes are in an hour?", "Sixty.", "There are sixty minutes in one hour, and sixty seconds in each minute."),
    ("What color do you get by mixing blue and yellow?", "Green.", "Mixing blue and yellow paint gives you green."),
    ("What is the largest mammal?", "The blue whale.", "The largest mammal, and the largest animal ever known, is the blue whale."),
    ("What is H2O more commonly called?", "Water.", "H2O is the chemical formula of water, made of two hydrogen atoms and one oxygen atom."),
    ("Which direction does the Sun rise in?", "The east.", "The Sun rises in the east and sets in the west."),
    # held out
    ("What is the capital of Italy?", "Rome.", "The capital of Italy is Rome, a city that is more than two thousand years old."),
    ("How many legs does a spider have?", "Eight.", "A spider has eight legs, which is one of the ways to tell it apart from an insect, which has six."),
    ("What is the boiling point of water in Celsius?", "100 degrees.", "At normal sea-level pressure, water boils at one hundred degrees Celsius."),
    ("Who painted the Mona Lisa?", "Leonardo da Vinci.", "The Mona Lisa was painted by the Italian artist Leonardo da Vinci."),
    ("What is the smallest prime number?", "Two.", "The smallest prime number is two, and it is also the only even prime number."),
    ("Which planet is known as the Red Planet?", "Mars.", "Mars is known as the Red Planet because iron oxide on its surface gives it a reddish color."),
    ("How many continents are there?", "Seven.", "By the most common way of counting, there are seven continents."),
    ("What is the main ingredient of bread?", "Flour.", "The main ingredient of bread is flour, which is mixed with water and yeast and then baked."),
]
FILLER = " I hope that helps, and please let me know if you would like me to explain anything in more detail."


def pair(q, short, long):
    return {"q": q, "chosen": encode_example(q, short), "rejected": encode_example(q, "Great question! " + long + FILLER),
            "short": short}


PAIRS_TRAIN = [pair(*t) for t in QA[:20]]
PAIRS_HELD = [pair(*t) for t in QA[20:]]
print(len(PAIRS_TRAIN), "training pairs,", len(PAIRS_HELD), "held-out pairs")
p0 = PAIRS_TRAIN[0]
print("example chosen:  ", repr(p0["chosen"]["response"]))
print("example rejected:", repr(p0["rejected"]["response"]))
print("mean answer length, chosen vs rejected (tokens):",
      f"{statistics.mean(len(p['chosen']['ids']) - p['chosen']['plen'] for p in PAIRS_TRAIN):.1f} vs "
      f"{statistics.mean(len(p['rejected']['ids']) - p['rejected']['plen'] for p in PAIRS_TRAIN):.1f}")


def seq_logp(model, exs):
    """Sum of log-probabilities of each example's response tokens: shape [len(exs)]."""
    ids, att, lab = collate(exs)
    with torch.autocast("cuda", dtype=AMP_DTYPE):
        logits = model(input_ids=ids, attention_mask=att).logits
    logp = torch.log_softmax(logits[:, :-1].float(), dim=-1)
    tgt = lab[:, 1:]
    tok_lp = logp.gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (tok_lp * (tgt != -100)).sum(-1)


@torch.no_grad()
def pair_stats(model, pairs, ref, beta=0.1):
    """implicit-reward margin (beta x the bracket of the DPO loss) per pair, and the share of pairs with margin > 0"""
    margins = []
    for i, p in enumerate(pairs):
        lp = seq_logp(model, [p["chosen"], p["rejected"]])
        _, mg = dpo_loss(lp[0], lp[1], ref[i][0], ref[i][1], beta)
        margins.append(mg.item())
    return statistics.mean(margins), sum(m > 0 for m in margins) / len(margins)


# %%
def run_dpo(epochs=4, lr=2e-4, beta=0.1, bs=4, seed=0):
    torch.manual_seed(seed)
    model = load_model(INSTRUCT, torch.bfloat16)
    apply_lora(model, 8, 16)
    model.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    # reference log-probabilities: the same network with the adapters switched off
    set_lora(model, False)
    with torch.no_grad():
        ref_tr = [seq_logp(model, [p["chosen"], p["rejected"]]) for p in PAIRS_TRAIN]
        ref_he = [seq_logp(model, [p["chosen"], p["rejected"]]) for p in PAIRS_HELD]
    set_lora(model, True)
    text_before = generate(model, [chat_text(p["q"]) for p in PAIRS_HELD], 80)
    lens_before = [len(tok(t, add_special_tokens=False)["input_ids"]) for t, _ in text_before]
    hist = []
    s0 = pair_stats(model, PAIRS_TRAIN, ref_tr, beta), pair_stats(model, PAIRS_HELD, ref_he, beta)
    hist.append([0, "", s0[0][0], s0[0][1], s0[1][0], s0[1][1]])
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    rng = random.Random(seed)
    step = 0
    losses = []
    for ep in range(epochs):
        order = list(range(len(PAIRS_TRAIN)))
        rng.shuffle(order)
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            exs = [PAIRS_TRAIN[j]["chosen"] for j in idx] + [PAIRS_TRAIN[j]["rejected"] for j in idx]
            model.train()
            lp = seq_logp(model, exs)
            n = len(idx)
            rw = torch.stack([ref_tr[j][0] for j in idx])
            rl = torch.stack([ref_tr[j][1] for j in idx])
            loss, _ = dpo_loss(lp[:n], lp[n:], rw, rl, beta)
            loss = loss.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            step += 1
            losses.append(loss.item())
            model.eval()
        a, b = pair_stats(model, PAIRS_TRAIN, ref_tr, beta), pair_stats(model, PAIRS_HELD, ref_he, beta)
        hist.append([ep + 1, f"{statistics.mean(losses[-math.ceil(len(order) / bs):]):.4f}", a[0], a[1], b[0], b[1]])
    text_after = generate(model, [chat_text(p["q"]) for p in PAIRS_HELD], 80)
    lens_after = [len(tok(t, add_special_tokens=False)["input_ids"]) for t, _ in text_after]
    res = dict(hist=hist, losses=losses, lens_before=lens_before, lens_after=lens_after,
               before=[t for t, _ in text_before], after=[t for t, _ in text_after])
    model = None
    free()
    return res


dpo_runs = {}
for lr_ in (5e-5, 2e-4):
    dpo_runs[lr_] = run_dpo(epochs=1 if SMOKE else 4, lr=lr_)
    d_ = dpo_runs[lr_]
    print(f"lr {lr_:g}: first-step loss {d_['losses'][0]:.4f}; per epoch (train margin, share of pairs with margin > 0):",
          [(round(h[2], 3), round(h[3], 2)) for h in d_["hist"]],
          f"| answer length before {statistics.mean(d_['lens_before']):.1f} -> after {statistics.mean(d_['lens_after']):.1f} tokens")
dpo = dpo_runs[5e-5]
print("\nthe lr = 5e-5 run in detail")
print("first training step: loss", f"{dpo['losses'][0]:.4f}", "(ln 2 = 0.6931 expected when policy = reference)")
print(f"{'epoch':>5} {'loss':>8} | {'train margin':>12} {'pairs>0':>8} | {'held-out margin':>15} {'pairs>0':>8}")
for h in dpo["hist"]:
    print(f"{h[0]:5d} {h[1]:>8} | {h[2]:12.4f} {h[3]:8.1%} | {h[4]:15.4f} {h[5]:8.1%}")
print(f"\ngreedy answer length on the 8 held-out questions (tokens, mean): before {statistics.mean(dpo['lens_before']):.1f}, "
      f"after {statistics.mean(dpo['lens_after']):.1f}")
for q, b, a in list(zip([p["q"] for p in PAIRS_HELD], dpo["before"], dpo["after"]))[:4]:
    print(f"Q: {q}\n   before: {b!r}\n   after:  {a!r}")
save_csv("dpo-run.csv", ["lr", "epoch", "mean_train_loss", "train_margin", "train_pairs_margin_gt0", "heldout_margin", "heldout_pairs_margin_gt0",
                         "heldout_answer_tokens_mean_before", "heldout_answer_tokens_mean_after"],
         [[lr_, h[0], h[1], f"{h[2]:.4f}", f"{h[3]:.4f}", f"{h[4]:.4f}", f"{h[5]:.4f}",
           f"{statistics.mean(d_['lens_before']):.2f}", f"{statistics.mean(d_['lens_after']):.2f}"]
          for lr_, d_ in dpo_runs.items() for h in d_["hist"]])
save_csv("dpo-answers.csv", ["lr", "question", "tokens_before", "tokens_after", "answer_before", "answer_after"],
         [[lr_, p["q"], lb, la, b, a] for lr_, d_ in dpo_runs.items()
          for p, lb, la, b, a in zip(PAIRS_HELD, d_["lens_before"], d_["lens_after"], d_["before"], d_["after"])])

# %% [markdown]
# ## 11 · Checkpoint
#
# Your run should show (exact digits differ a little between GPUs and library versions):
#
# - the base and the instruct model answer differently; with the raw question (no template) the base
#   model stops by itself on 4 of the 5 prompts and the instruct model on none, and with the chat
#   template the instruct model stops on 3 of 5 and the base model on 2 of 5 (see `base-vs-instruct.csv`);
# - the template prints `<|im_start|>`, `<|im_end|>` as single tokens and the loss by hand equals the
#   library's to about `1e-5`;
# - `q_proj` with r = 8 adds `14,336` numbers (1.79 % of the layer); the whole model adds `4,399,104`
#   trainable numbers (0.89 %), and `peft` reports the same count;
# - the untuned instruct model gets **0 %** of held-out answers in the exact format, and the LoRA model
#   most of them; trainable parameters, peak memory and time per step for each configuration are in
#   `finetune-measure.csv`;
# - the DPO loss starts at `0.6931` and the worked example gives `0.5759`.

# %% [markdown]
# ## 12 · Explore
#
# | knob | try | question |
# | --- | --- | --- |
# | rank `r` | 1, 2, 32, 64 (keep `alpha = 2r`) | Where does held-out accuracy stop improving, and what does it cost in memory? |
# | `alpha` | 4, 16, 64 at `r = 8` | `alpha / r` scales the update. What does a bigger value do to the first steps? |
# | learning rate | `2e-5`, `2e-4`, `2e-3` | Which is too slow in 3 epochs? Which is unstable? |
# | which layers | only `q_proj`, `v_proj` (the original paper's choice) vs all seven | How many parameters? How much accuracy do you give up? |
# | training set | the first 20, 40, 80 of the 160 examples | How few examples teach the format? Which metric needs more: format or urgency? |
# | epochs | 1, 3, 10 | When does the held-out loss turn upward (look at section 13c first)? |
# | the system prompt | `chat_text(user, system="You triage support tickets.")` at inference only | Is a model fine-tuned with the default system prompt robust to another one? |
# | `beta` in DPO | 0.01, 0.1, 0.5 | How far does the model move from the reference after 4 epochs? |

# %% [markdown]
# ## 13 · Failure playground
#
# Three ways to break fine-tuning. Each cell runs the broken version and prints the symptom. Before you
# fix anything, write down what you see, why it happens, and the evidence that convinced you.

# %% [markdown]
# ### 13a · Train on the whole conversation
#
# We repeat the LoRA run of section 8 with `mask=False`: the labels are every token, prompt included.

# %%
m_inst = load_model(INSTRUCT, torch.bfloat16)
broken = finetune(INSTRUCT, "lora", r=8, lr=2e-4, epochs=EPOCHS, mask=False, label="no mask")
ok = finetune(INSTRUCT, "lora", r=8, lr=2e-4, epochs=EPOCHS, mask=True, label="mask")
n_all = sum(len(e["ids"]) for e in TRAIN)
n_resp = sum(len(e["ids"]) - e["plen"] for e in TRAIN)
print(f"training tokens: {n_all:,}; response tokens {n_resp:,} = {n_resp / n_all:.1%} of all training tokens")
no_mask_rows = []
PROBE = chat_text("")[:chat_text("").index("<|im_start|>user\n") + len("<|im_start|>user\n")]   # "...<|im_start|>user\n"
print("probe prompt, then the model writes the *user's* turn:", repr(PROBE[-40:]))
for name, res in (("instruct (untuned)", None), ("LoRA, response-only loss", ok), ("LoRA, loss on every token", broken)):
    model = res["model_obj"] if res else m_inst
    agg, outs = evaluate_generation(model, HELD)
    ul = eval_loss(model, HELD, part="user")
    rl_ = eval_loss(model, HELD, part="response")
    samples = [t for t, _ in generate(model, [PROBE] * 20, 24, sample=True, seed=1)]
    rate = sum(s.lstrip().startswith("Triage this support message") for s in samples) / len(samples)
    greedy = generate(model, [PROBE], 24)[0][0]
    no_mask_rows.append([name, f"{agg['exact']:.4f}", f"{agg['format_ok']:.4f}", f"{rl_:.4f}", f"{ul:.4f}", f"{rate:.2f}", greedy])
    print(f"{name:28s} exact {agg['exact']:6.1%} | response loss {rl_:.3f} | loss on the user's tokens {ul:.3f} | "
          f"writes the instruction by itself {rate:.0%} of 20 samples")
    print(f"{'':28s} greedy continuation of the probe: {greedy!r}")
save_csv("failure-no-mask.csv", ["run", "heldout_exact", "heldout_format_ok", "heldout_response_loss", "heldout_user_token_loss",
                                  "prompt_writing_rate_of_20", "greedy_probe_continuation"], no_mask_rows)
ok.pop("model_obj"), broken.pop("model_obj")
model = res = None
free()

# %% [markdown]
# Symptom: both models give answers in the right format, yet one of them has learned something nobody asked
# for. Compare the two **loss on the user's tokens** values and the probe row. What is the second model now
# able to do? Which tokens carry the training signal in each run? Fix the run and make the two numbers
# behave the way you expect.

# %% [markdown]
# ### 13b · The wrong chat template at inference
#
# We train correctly (section 8's LoRA model), then ask the same 48 held-out questions in seven formats.
# Only the first is what the model was trained on.

# %%
VARIANTS = {
    "as trained (chat template)": lambda u: chat_text(u),
    "no system block": lambda u: f"<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n",
    "forgot the assistant cue": lambda u: chat_text(u)[:chat_text(u).rindex("<|im_start|>assistant")],
    "plain text, no template": lambda u: u,
    "[INST] style (another family)": lambda u: f"[INST] {u} [/INST]",
    "### Instruction style": lambda u: f"### Instruction:\n{u}\n\n### Response:\n",
    "wrong role names": lambda u: f"<|im_start|>human\n{u}<|im_end|>\n<|im_start|>bot\n",
}
tuned = finetune(INSTRUCT, "lora", r=8, lr=2e-4, epochs=EPOCHS, label="tuned for 13b")
tmpl_rows = []
for name, fn in VARIANTS.items():
    agg, outs = evaluate_generation(tuned["model_obj"], HELD, prompt_fn=fn)
    ex_out = outs[0].replace("\n", "\\n")
    tmpl_rows.append([name, f"{agg['format_ok']:.4f}", f"{agg['exact']:.4f}", f"{agg['category_ok']:.4f}",
                      f"{agg['first_line_exact']:.4f}", f"{agg['stopped']:.4f}", ex_out[:70]])
    print(f"{name:32s} exact {agg['exact']:6.1%}  first line right {agg['first_line_exact']:6.1%}  stops by itself {agg['stopped']:6.1%}  "
          f"category word only {agg['category_ok']:6.1%}  first answer: {ex_out[:60]!r}")
# the untuned instruct model, on one general question, under the same formats
gen_rows = []
for name, fn in VARIANTS.items():
    t, stopped = generate(m_inst, [fn("What is the capital of France?")], 30)[0]
    gen_rows.append([name, t.replace("\n", "\\n"), int(stopped)])
    print(f"  untuned instruct, {name:32s} -> {t!r}")
save_csv("failure-template.csv", ["format", "heldout_format_ok", "heldout_exact", "heldout_category_ok", "heldout_first_line_exact",
                                    "heldout_stopped_by_end_token", "first_answer"], tmpl_rows)
save_csv("failure-template-untuned.csv", ["format", "answer_to_capital_of_France", "stopped_by_end_token"], gen_rows)
tuned.pop("model_obj")
m_inst = None
free()

# %% [markdown]
# Symptom: the same weights, the same questions, very different answers. Which formats still work, which
# fail, and *how* do they fail (wrong content, wrong format, no stop)? Why does the model care about
# tokens that are "only formatting"? What does the training data teach about what follows
# `<|im_start|>assistant\n`? How would you check which template a downloaded model expects?

# %% [markdown]
# ### 13c · A rank and a learning rate that are too high
#
# Now only **24** training examples, many epochs, and three settings: a small adapter with a small
# learning rate, a bigger adapter with the same rate, and a big adapter with a 10 x higher rate. We record
# the loss on the training examples and on the 48 held-out ones after every epoch.

# %%
small = TRAIN[:24]
OVER = [("r=4, lr=1e-4", 4, 1e-4), ("r=64, lr=1e-4", 64, 1e-4), ("r=64, lr=1e-3", 64, 1e-3)]
over_rows = []
ep_n = 2 if SMOKE else 30
for name, r, lr in OVER:
    res = finetune(INSTRUCT, "lora", r=r, lr=lr, epochs=ep_n, train=small, per_epoch=True, label=name)
    agg, _ = metrics_of(res)
    for h in res["hist"]:
        over_rows.append([name, r, lr, h["epoch"], f"{h['train_loss']:.4f}", f"{h['heldout_loss']:.4f}"])
    best = min(res["hist"], key=lambda h: h["heldout_loss"])
    last = res["hist"][-1]
    print(f"{name:16s} trainable {res['trainable_params']:>10,} | epoch {last['epoch']}: train loss {last['train_loss']:.4f}, "
          f"held-out loss {last['heldout_loss']:.4f} | lowest held-out loss {best['heldout_loss']:.4f} at epoch {best['epoch']} | "
          f"held-out exact {agg['exact']:.1%}")
    res.pop("model_obj")
    free()
save_csv("failure-overfit.csv", ["run", "rank", "lr", "epoch", "train_loss", "heldout_loss"], over_rows)

# %% [markdown]
# Symptom: the training loss keeps falling, yet something else does not. Plot (or read) train and held-out
# loss per epoch for the three runs. Where does each run's held-out loss stop improving? What is the model
# doing with the extra capacity? What are three cheap ways to find the best epoch and avoid the damage
# (hint: look at what you recorded)? Which of the three is the safest default for 24 examples?

# %%
print("Versions tested:",
      f"Python {platform.python_version()}, torch {torch.__version__} (CUDA {torch.version.cuda}),",
      f"transformers {transformers.__version__},", end=" ")
try:
    import peft
    print(f"peft {peft.__version__},", end=" ")
except ImportError:
    print("peft not installed,", end=" ")
print(f"on {GPU_NAME} ({platform.system()} {platform.machine()})")
print("models:", INSTRUCT[0], INSTRUCT[1][:8], "|", BASE[0], BASE[1][:8])
