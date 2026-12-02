# Library: Watch, Read, Papers

Everything this book recommends, grouped by the volume where it helps most. **Core** items are worth your time while you read that volume; **optional** ones go deeper. Every link was checked on 2026-11-30 (`reference/refs.json` records how).

How to use it: watch or read the core items *after* the chapter, not before. The book gives you the mental model; the videos and papers then make sense at full speed.

## Vol 0 · The Map

| | Item | Why |
| --- | --- | --- |
| Watch · core | [\[1hr Talk\] Intro to Large Language Models](https://www.youtube.com/watch?v=zjkBMFhNj_g) (Andrej Karpathy, 2023) | The best one-hour overview of what an LLM is, how it is trained and served. Watch it first. |
| Watch · core | [Transformers, the tech behind LLMs](https://www.youtube.com/watch?v=wjZofJX0v4M) (Grant Sanderson (3Blue1Brown), 2024) | A visual tour of the whole pipeline from words to next-token probabilities. |
| Paper · optional | [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Ashish Vaswani, Noam Shazeer, Niki Parmar et al., 2017) | The 2017 paper that introduced the transformer. Skim it now, read it properly after Vol 3. |
| Watch · optional | [Deep Dive into LLMs like ChatGPT](https://www.youtube.com/watch?v=7xTGNNLPyMI) (Andrej Karpathy, 2025) | Three and a half hours from data to ChatGPT; return to it after Vol 5. |

## Vol 1 · Neural Networks from Scratch

| | Item | Why |
| --- | --- | --- |
| Read · core | [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/) (Michael A. Nielsen, 2015) | A free book that builds the same neuron and network with gentle maths. |
| Watch · core | [Neural networks](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) (Grant Sanderson (3Blue1Brown), 2017) | The clearest pictures of neurons, gradient descent and backpropagation. |
| Watch · core | [The spelled-out intro to neural networks and backpropagation: building micrograd](https://www.youtube.com/watch?v=VMj-3S1tku0) (Andrej Karpathy, 2022) | Backpropagation built from scratch in about 100 lines; the companion to Ch 1.2. |
| Watch · core | [Neural Networks: Zero to Hero](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) (Andrej Karpathy, 2022) | The whole series this book's first three volumes follow most closely. |
| Paper · optional | [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980) (Diederik P. Kingma, Jimmy Ba, 2014) | The optimizer nearly every LLM is trained with. |
| Read · optional | [Calculus on Computational Graphs: Backpropagation](https://colah.github.io/posts/2015-08-Backprop/) (Christopher Olah, 2015) | Backpropagation as a computational graph, in one short essay. |
| Read · optional | [CS231n: Optimization: Stochastic Gradient Descent (Backpropagation)](https://cs231n.github.io/optimization-2/) (Andrej Karpathy, Fei-Fei Li, Justin Johnson, 2016) | Course notes on gradients and the chain rule with worked examples. |
| Read · optional | [Deep Learning](https://www.deeplearningbook.org/) (Ian Goodfellow, Yoshua Bengio, Aaron Courville, 2016) | The standard textbook; use it as a reference, not a first read. |
| Read · optional | [Learn the Basics — PyTorch Tutorials](https://pytorch.org/tutorials/beginner/basics/intro.html) (PyTorch Team, 2024) | PyTorch's own tutorial: tensors, autograd, a training loop. |
| Watch · optional | [Building makemore Part 3: Activations & Gradients, BatchNorm](https://www.youtube.com/watch?v=P6sfmUTpUmc) (Andrej Karpathy, 2022) | Why activations saturate and how initialisation and normalisation fix it. |
| Watch · optional | [Building makemore Part 4: Becoming a Backprop Ninja](https://www.youtube.com/watch?v=q8SA3rM6ckI) (Andrej Karpathy, 2022) | Backpropagation by hand through real layers; hard and worth it. |

## Vol 2 · Language as Numbers

| | Item | Why |
| --- | --- | --- |
| Watch · core | [The spelled-out intro to language modeling: building makemore](https://www.youtube.com/watch?v=PaCmpygFfXo) (Andrej Karpathy, 2022) | A character-level language model, the loss, and sampling, from zero. |
| Watch · core | [Building makemore Part 2: MLP](https://www.youtube.com/watch?v=TCH_1BHY58I) (Andrej Karpathy, 2022) | Embeddings and an MLP language model (Bengio et al. 2003). |
| Watch · core | [Let's build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE) (Andrej Karpathy, 2024) | Byte-pair encoding built and explained; why tokenization causes odd model behaviour. |
| Paper · optional | [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) (Rico Sennrich, Barry Haddow, Alexandra Birch, 2015) | The paper that brought byte-pair encoding to neural language models. |
| Paper · optional | [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781) (Tomas Mikolov, Kai Chen, Greg Corrado et al., 2013) | Word vectors: meaning as position in space. |
| Paper · optional | [Distributed Representations of Words and Phrases and their Compositionality](https://arxiv.org/abs/1310.4546) (Tomas Mikolov, Ilya Sutskever, Kai Chen et al., 2013) | The follow-up with negative sampling and the famous vector arithmetic. |
| Watch · optional | [Building makemore Part 5: Building a WaveNet](https://www.youtube.com/watch?v=t3YJ5hKiMQ0) (Andrej Karpathy, 2022) | Deeper models on the same task; a bridge to Vol 3. |

## Vol 3 · The Transformer

| | Item | Why |
| --- | --- | --- |
| Read · core | [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) (Jay Alammar, 2018) | The transformer, one picture per step. |
| Watch · core | [Let's build GPT: from scratch, in code, spelled out.](https://www.youtube.com/watch?v=kCc8FmEb1nY) (Andrej Karpathy, 2023) | A GPT written live from scratch; the companion to the whole volume. |
| Watch · core | [Attention in transformers, step-by-step](https://www.youtube.com/watch?v=eMlx5fFNoYc) (Grant Sanderson (3Blue1Brown), 2024) | Attention, queries, keys and values, drawn step by step. |
| Paper · optional | [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) (Kaiming He, Xiangyu Zhang, Shaoqing Ren et al., 2015) | Residual connections: why deep networks can be trained at all. |
| Paper · optional | [Layer Normalization](https://arxiv.org/abs/1607.06450) (Jimmy Lei Ba, Jamie Ryan Kiros, Geoffrey E. Hinton, 2016) | The normalisation used in every transformer block. |
| Paper · optional | [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) (Jianlin Su, Yu Lu, Shengfeng Pan et al., 2021) | Rotary position embeddings, used by most open models today. |
| Paper · optional | [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (Alec Radford, Jeffrey Wu, Rewon Child et al., 2019) | The model whose 124M version you reproduce in this book. |
| Paper · optional | [TinyStories: How Small Can Language Models Be and Still Speak Coherent English?](https://arxiv.org/abs/2305.07759) (Ronen Eldan, Yuanzhi Li, 2023) | Why tiny models trained on simple stories can write coherent English; our running dataset. |
| Read · optional | [Attention? Attention!](https://lilianweng.github.io/posts/2018-06-24-attention/) (Lilian Weng, 2018) | The history and variants of attention in one long post. |
| Read · optional | [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html) (Nelson Elhage, Neel Nanda, Catherine Olsson et al., 2021) | How to read what a transformer computes; for the last chapter of Vol 3. |
| Read · optional | [In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) (Catherine Olsson, Nelson Elhage, Neel Nanda et al., 2022) | The circuit behind in-context learning, found in small models like yours. |

## Vol 4 · Why GPUs

| | Item | Why |
| --- | --- | --- |
| Paper · core | [Roofline: An Insightful Visual Performance Model for Floating-Point Programs and Multicore Architectures](http://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html) (Samuel Williams, Andrew Waterman, David Patterson, 2009) | The one chart that explains whether a kernel is limited by compute or memory. |
| Paper · core | [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135) (Tri Dao, Daniel Y. Fu, Stefano Ermon et al., 2022) | Attention rewritten to respect the memory hierarchy; the model example of IO-aware design. |
| Read · core | [Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html) (Horace He, 2022) | Compute, memory bandwidth and overhead: the three reasons code is slow. |
| Read · core | [How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance: a Worklog](https://siboehm.com/articles/22/CUDA-MMM) (Simon Boehm, 2022) | One matrix multiply kernel made 10 times faster, step by step. |
| Paper · optional | [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691) (Tri Dao, 2023) | The faster follow-up with better work partitioning. |
| Read · optional | [Programming Massively Parallel Processors: A Hands-on Approach](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) (Wen-mei W. Hwu, David B. Kirk, Izzat El Hajj, 2022) | The CUDA textbook. Chapters 1 to 6 cover what this volume needs. |
| Read · optional | [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/index.html) (NVIDIA Corporation, 2024) | The reference for threads, blocks, warps and the memory hierarchy. |
| Watch · optional | [GPU MODE](https://www.youtube.com/@GPUMODE) (GPU MODE Community, 2024) | Community lectures on CUDA, Triton and GPU performance. |
| Watch · optional | [GPU MODE Lectures](https://github.com/gpu-mode/lectures) (GPU MODE Community, 2024) | Code and slides for those lectures. |

## Vol 5 · Training at Scale

| | Item | Why |
| --- | --- | --- |
| Paper · core | [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) (Jared Kaplan, Sam McCandlish, Tom Henighan et al., 2020) | Loss falls predictably with model size, data and compute. |
| Paper · core | [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) (Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch et al., 2022) | How to split a compute budget between model size and data. |
| Paper · core | [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) (Long Ouyang, Jeff Wu, Xu Jiang et al., 2022) | From a text predictor to an assistant: instruction tuning and RLHF. |
| Paper · core | [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (Edward J. Hu, Yelong Shen, Phillip Wallis et al., 2021) | Fine-tuning by training a small low-rank update instead of every weight. |
| Read · core | [The Ultra-Scale Playbook: Training LLMs on GPU Clusters](https://huggingface.co/spaces/nanotron/ultrascale-playbook) (Leandro von Werra, Thomas Wang, Nanotron Team et al., 2024) | Training on many GPUs explained with measurements; the companion to the volume. |
| Read · core | [How to Scale Your Model](https://jax-ml.github.io/scaling-book/) (Google DeepMind, 2024) | How to reason about compute, memory and communication when scaling a model. |
| Watch · core | [Let's reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU) (Andrej Karpathy, 2024) | GPT-2 124M reproduced with mixed precision, FlashAttention and multi-GPU training. |
| Paper · optional | [Mixed Precision Training](https://arxiv.org/abs/1710.03740) (Paulius Micikevicius, Sharan Narang, Jonah Alben et al., 2017) | Training in 16-bit floats without losing accuracy. |
| Paper · optional | [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053) (Mohammad Shoeybi, Mostofa Patwary, Raul Puri et al., 2019) | Tensor parallelism: splitting one layer across GPUs. |
| Paper · optional | [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054) (Samyam Rajbhandari, Jeff Rasley, Olatunji Ruwase et al., 2019) | Sharding optimizer state, gradients and weights across GPUs. |
| Paper · optional | [GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism](https://arxiv.org/abs/1811.06965) (Yanping Huang, Youlong Cheng, Ankur Bapna et al., 2018) | Pipeline parallelism: splitting the layers across GPUs. |
| Paper · optional | [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) (Tom B. Brown, Benjamin Mann, Nick Ryder et al., 2020) | Scaling up gives in-context learning; the paper that started the current era. |
| Paper · optional | [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290) (Rafael Rafailov, Archit Sharma, Eric Mitchell et al., 2023) | Preference tuning without a separate reward model. |
| Watch · optional | [Stanford CS336](https://cs336.stanford.edu/) (Tatsunori Hashimoto, Percy Liang) | A full university course on building language models from scratch. |
| Watch · optional | [Stanford CS336: Language Modeling from Scratch](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV) (Tatsunori Hashimoto, Percy Liang, Stanford Online, 2026) | Its lecture recordings. |

## Vol 6 · Inference

| | Item | Why |
| --- | --- | --- |
| Paper · core | [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) (Woosuk Kwon, Zhuohan Li, Siyuan Zhuang et al., 2023) | The KV cache managed like virtual memory; the idea behind vLLM. |
| Paper · core | [Orca: A Distributed Serving System for {Transformer-Based} Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu) (Gyeong-In Yu, Joo Seong Jeong, Geon-Woo Kim et al., 2022) | Iteration-level scheduling: the origin of continuous batching. |
| Read · core | [Large Transformer Model Inference Optimization](https://lilianweng.github.io/posts/2023-01-10-inference-optimization/) (Lilian Weng, 2023) | A map of every inference optimisation, with references. |
| Read · core | [vLLM Documentation](https://docs.vllm.ai/) (vLLM Team, 2023) | The serving engine used in the labs. |
| Paper · optional | [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) (Yaniv Leviathan, Matan Kalman, Yossi Matias, 2022) | A small model drafts, the big one checks: more tokens per second, same output. |
| Paper · optional | [LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale](https://arxiv.org/abs/2208.07339) (Tim Dettmers, Mike Lewis, Younes Belkada et al., 2022) | 8-bit inference that handles outlier features. |
| Paper · optional | [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323) (Elias Frantar, Saleh Ashkboos, Torsten Hoefler et al., 2022) | 4-bit weight quantization after training. |
| Paper · optional | [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978) (Ji Lin, Jiaming Tang, Haotian Tang et al., 2023) | Quantization that protects the weights that matter most. |

## Vol 7 · Serving at Scale

| | Item | Why |
| --- | --- | --- |
| Paper · optional | [SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills](https://arxiv.org/abs/2308.16369) (Amey Agrawal, Nitin Kedia, Ashish Panwar et al., 2023) | Chunked prefill: mixing long prompts and decodes without stalls. |
| Paper · optional | [DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving](https://arxiv.org/abs/2401.09670) (Yinmin Zhong, Shengyu Liu, Junda Chen et al., 2024) | Prefill and decode on separate GPUs, optimised for goodput. |
