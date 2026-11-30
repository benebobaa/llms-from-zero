#!/usr/bin/env python3
"""Write book/vol-0/library.md from reference/refs.json (verified links) + the placement below.

    python3 build/library.py

refs.json says WHAT each item is (title, URL, how it was verified); PLACEMENT says WHERE it fits in
the book and WHY it is worth the time. Every key must exist in refs.json and be verified.
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
REFS = {r["key"]: r for r in json.load(open(ROOT / "reference" / "refs.json"))}

VOLS = {
    0: "The Map", 1: "Neural Networks from Scratch", 2: "Language as Numbers", 3: "The Transformer",
    4: "Why GPUs", 5: "Training at Scale", 6: "Inference", 7: "Serving at Scale",
}

# key: (volume, "core" | "optional", why it is worth your time)
PLACEMENT = {
    "karpathy-intro-llms": (0, "core", "The best one-hour overview of what an LLM is, how it is trained and served. Watch it first."),
    "3blue1brown-transformer-ch5": (0, "core", "A visual tour of the whole pipeline from words to next-token probabilities."),
    "karpathy-deep-dive-llms": (0, "optional", "Three and a half hours from data to ChatGPT; return to it after Vol 5."),
    "attention-is-all-you-need": (0, "optional", "The 2017 paper that introduced the transformer. Skim it now, read it properly after Vol 3."),

    "3blue1brown-neural-networks-playlist": (1, "core", "The clearest pictures of neurons, gradient descent and backpropagation."),
    "michael-nielsen-nndl": (1, "core", "A free book that builds the same neuron and network with gentle maths."),
    "karpathy-micrograd": (1, "core", "Backpropagation built from scratch in about 100 lines; the companion to Ch 1.2."),
    "karpathy-zero-to-hero-playlist": (1, "core", "The whole series this book's first three volumes follow most closely."),
    "chris-olah-backprop": (1, "optional", "Backpropagation as a computational graph, in one short essay."),
    "stanford-cs231n-backprop": (1, "optional", "Course notes on gradients and the chain rule with worked examples."),
    "goodfellow-deep-learning-book": (1, "optional", "The standard textbook; use it as a reference, not a first read."),
    "pytorch-learn-the-basics": (1, "optional", "PyTorch's own tutorial: tensors, autograd, a training loop."),
    "adam": (1, "optional", "The optimizer nearly every LLM is trained with."),
    "karpathy-makemore-part3": (1, "optional", "Why activations saturate and how initialisation and normalisation fix it."),
    "karpathy-makemore-part4": (1, "optional", "Backpropagation by hand through real layers; hard and worth it."),

    "karpathy-makemore-part1": (2, "core", "A character-level language model, the loss, and sampling, from zero."),
    "karpathy-makemore-part2": (2, "core", "Embeddings and an MLP language model (Bengio et al. 2003)."),
    "karpathy-build-tokenizer": (2, "core", "Byte-pair encoding built and explained; why tokenization causes odd model behaviour."),
    "bpe-nmt": (2, "optional", "The paper that brought byte-pair encoding to neural language models."),
    "word2vec-1": (2, "optional", "Word vectors: meaning as position in space."),
    "word2vec-2": (2, "optional", "The follow-up with negative sampling and the famous vector arithmetic."),
    "karpathy-makemore-part5": (2, "optional", "Deeper models on the same task; a bridge to Vol 3."),

    "karpathy-build-gpt": (3, "core", "A GPT written live from scratch; the companion to the whole volume."),
    "3blue1brown-attention-ch6": (3, "core", "Attention, queries, keys and values, drawn step by step."),
    "jay-alammar-illustrated-transformer": (3, "core", "The transformer, one picture per step."),
    "lilian-weng-attention": (3, "optional", "The history and variants of attention in one long post."),
    "resnet": (3, "optional", "Residual connections: why deep networks can be trained at all."),
    "layer-norm": (3, "optional", "The normalisation used in every transformer block."),
    "roformer-rope": (3, "optional", "Rotary position embeddings, used by most open models today."),
    "gpt-2": (3, "optional", "The model whose 124M version you reproduce in this book."),
    "anthropic-mathematical-framework-circuits": (3, "optional", "How to read what a transformer computes; for the last chapter of Vol 3."),
    "anthropic-induction-heads": (3, "optional", "The circuit behind in-context learning, found in small models like yours."),
    "tinystories": (3, "optional", "Why tiny models trained on simple stories can write coherent English; our running dataset."),

    "horace-he-making-deep-learning-go-brrrr": (4, "core", "Compute, memory bandwidth and overhead: the three reasons code is slow."),
    "simon-boehm-cuda-matmul": (4, "core", "One matrix multiply kernel made 10 times faster, step by step."),
    "roofline-model": (4, "core", "The one chart that explains whether a kernel is limited by compute or memory."),
    "textbook-pmpp": (4, "optional", "The CUDA textbook. Chapters 1 to 6 cover what this volume needs."),
    "nvidia-cuda-c-programming-guide": (4, "optional", "The reference for threads, blocks, warps and the memory hierarchy."),
    "gpu-mode-youtube-channel": (4, "optional", "Community lectures on CUDA, Triton and GPU performance."),
    "gpu-mode-lectures-repo": (4, "optional", "Code and slides for those lectures."),
    "flashattention-1": (4, "core", "Attention rewritten to respect the memory hierarchy; the model example of IO-aware design."),
    "flashattention-2": (4, "optional", "The faster follow-up with better work partitioning."),

    "hf-ultrascale-playbook": (5, "core", "Training on many GPUs explained with measurements; the companion to the volume."),
    "google-deepmind-scaling-book": (5, "core", "How to reason about compute, memory and communication when scaling a model."),
    "karpathy-reproduce-gpt2": (5, "core", "GPT-2 124M reproduced with mixed precision, FlashAttention and multi-GPU training."),
    "stanford-cs336-course": (5, "optional", "A full university course on building language models from scratch."),
    "stanford-cs336-playlist": (5, "optional", "Its lecture recordings."),
    "kaplan-scaling-laws": (5, "core", "Loss falls predictably with model size, data and compute."),
    "chinchilla": (5, "core", "How to split a compute budget between model size and data."),
    "mixed-precision-training": (5, "optional", "Training in 16-bit floats without losing accuracy."),
    "megatron-lm": (5, "optional", "Tensor parallelism: splitting one layer across GPUs."),
    "zero": (5, "optional", "Sharding optimizer state, gradients and weights across GPUs."),
    "gpipe": (5, "optional", "Pipeline parallelism: splitting the layers across GPUs."),
    "gpt-3": (5, "optional", "Scaling up gives in-context learning; the paper that started the current era."),
    "instructgpt": (5, "core", "From a text predictor to an assistant: instruction tuning and RLHF."),
    "dpo": (5, "optional", "Preference tuning without a separate reward model."),
    "lora": (5, "core", "Fine-tuning by training a small low-rank update instead of every weight."),

    "lilian-weng-inference-optimization": (6, "core", "A map of every inference optimisation, with references."),
    "pagedattention-vllm": (6, "core", "The KV cache managed like virtual memory; the idea behind vLLM."),
    "orca": (6, "core", "Iteration-level scheduling: the origin of continuous batching."),
    "speculative-decoding": (6, "optional", "A small model drafts, the big one checks: more tokens per second, same output."),
    "llm-int8": (6, "optional", "8-bit inference that handles outlier features."),
    "gptq": (6, "optional", "4-bit weight quantization after training."),
    "awq": (6, "optional", "Quantization that protects the weights that matter most."),
    "vllm-docs": (6, "core", "The serving engine used in the labs."),

    "sarathi": (7, "optional", "Chunked prefill: mixing long prompts and decodes without stalls."),
    "distserve": (7, "optional", "Prefill and decode on separate GPUs, optimised for goodput."),
}


def main():
    bad = [k for k in PLACEMENT if k not in REFS or not REFS[k].get("verified")]
    missing = [k for k in REFS if k not in PLACEMENT]
    if bad:
        sys.exit(f"not in refs.json or not verified: {bad}")
    out = ["# Library: Watch, Read, Papers", "",
           "Everything this book recommends, grouped by the volume where it helps most. **Core** items are worth your time while you read that volume; **optional** ones go deeper. Every link was checked on 2026-11-30 (`reference/refs.json` records how).", "",
           "How to use it: watch or read the core items *after* the chapter, not before. The book gives you the mental model; the videos and papers then make sense at full speed.", ""]
    kind = {"video": "Watch", "reading": "Read", "paper": "Paper"}
    for v, title in VOLS.items():
        items = [(k, p) for k, p in PLACEMENT.items() if p[0] == v]
        if not items:
            continue
        out += [f"## Vol {v} · {title}", "", "| | Item | Why |", "| --- | --- | --- |"]
        for k, (_, level, why) in sorted(items, key=lambda kp: (kp[1][1] != "core", REFS[kp[0]]["group"])):
            r = REFS[k]
            name = (r.get("title_checked") or r["title"]).split(" | ")[0].replace("[", "\\[").replace("]", "\\]")
            who = r.get("authors") or r.get("author_checked") or ""
            if isinstance(who, list):
                who = ", ".join(who[:3]) + (" et al." if len(who) > 3 else "")
            year = r.get("year") or ""
            meta = ", ".join(str(x) for x in (who, year) if x)
            out.append(f"| {kind.get(r['group'], r['group'])} · {level} | [{name}]({r['url']}){f' ({meta})' if meta else ''} | {why} |")
        out.append("")
    (ROOT / "book" / "vol-0" / "library.md").write_text("\n".join(out))
    print(f"library.md: {len(PLACEMENT)} items" + (f"; not placed: {missing}" if missing else ""))


if __name__ == "__main__":
    main()
