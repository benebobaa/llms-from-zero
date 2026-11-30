# Data

Raw measurements behind the book's charts. Every file was produced by running the named notebook
or script; nothing here is typed in by hand.

| File | Produced by | Machine |
| --- | --- | --- |
| `lab-0-1/apple-m1.csv` | `notebooks/lab-0-1-setup.ipynb`, executed headless 2026-11-30 | Apple M1 laptop, macOS arm64, Python 3.12.10, PyTorch 2.15.0 (cpu + mps). The `machine` column was relabelled from `arm` (what `platform.processor()` returns) to a readable name. |
| `lab-0-1/rtx3060-vm.csv` | same notebook, 2026-11-30 | `ai` VM: NVIDIA GeForce RTX 3060 12 GB (driver 580.178.04), 10 vCPU, Python 3.12.3, PyTorch 2.15.0+cu132 |
| `lab-1-1/loss-curves.csv` | `train()` from `notebooks/src/lab-1-1-neuron.py` (start `(0,0,0)`, 3000 steps, lr 0.05 / 0.1 / 0.7), every step to 50 then every 25th | any machine (pure Python, deterministic) |
| `lab-1-2-backprop/step-time.csv` | `notebooks/lab-1-2-backprop.ipynb` (`run_benchmark()`, 64 examples, `n = 2, 8, 32, 128, 512`, numerical floats vs `Value` backprop), executed headless 2026-11-30 | Apple M1 laptop, macOS arm64, Python 3.12.10, matplotlib 3.11.2 |
| `lab-1-3-layers/hidden-size.csv` | `notebooks/lab-1-3-layers.ipynb`, executed headless 2026-11-30 (400-point interleaved spirals, `seed=42`, trained with `seed=5`, Adam `lr=0.03`, 2000 steps, hidden sizes 1/2/4/8/32) | Apple M1 laptop, macOS arm64, Python 3.12.10, PyTorch 2.15.0 (cpu) |
| `lab-1-3-layers/device-speed.csv` | `notebooks/lab-1-3-layers.ipynb`, executed headless 2026-11-30 (median of 30 training steps after 5 warm-up steps: `2→2→1` batch 8 and `512→2048→512` batch 256, SGD) | Apple M1 laptop, macOS arm64, Python 3.12.10, PyTorch 2.15.0 (cpu + mps) |
| `lab-1-3-layers/device-speed-rtx3060.csv` | same notebook, 2026-11-30 | `ai` VM, RTX 3060, Python 3.12.3, PyTorch 2.15.0+cu132 |
| `lab-2-1-tokens/tokens-per-word.csv` | `notebooks/lab-2-1-tokens.ipynb`, executed headless 2026-11-30 (3 English + 3 Indonesian passages written for the book, plus an `all` row per language; tokenizers: lab BPE 500 and 2000 merges, tiktoken `gpt2`, `cl100k_base`, `o200k_base`; words = whitespace-separated). The `vocab_size` of the lab BPE rows includes the one special token, like tiktoken's. | Apple M1 laptop, macOS arm64, Python 3.12.10, tiktoken 0.14.0 |
| `lab-2-1-tokens/merges.csv` | same notebook (BPE trained on the first 2,500 stories of the first 3,000,000 bytes of TinyStories `TinyStoriesV2-GPT4-valid.txt`, 2,000 merges; evaluated on the next 1,000 stories = 797,839 bytes, and on the 3 + 3 passages, using only the first `k` merges) | same |
| `lab-2-1-tokens/options.csv` | same notebook (bytes / words and punctuation / BPE 500 and 2000 merges / GPT-2 on the 1,000 held-out stories; unknown = held-out running words missing from the training word list) | same |
| `lab-2-1-tokens/tokenizer-merges.json` | same notebook: the 500 merges, the bytes of all 756 tokens, the special token (id 756), the pre-splitting patterns (Python and JavaScript) and 7 golden strings with the IDs Python produced; input of the tokenizer explorer | same |
| `lab-2-2-embeddings/loss-curves.csv` | `notebooks/lab-2-2-embeddings.ipynb`, executed headless 2026-11-30 (`run, step, train_loss, val_loss`; runs `learned_d32`, `frozen_random`, `d1 … d64`; every 100th step to 2000; train loss = mean of the batches since the previous row, `nan` at step 0; val loss on the first 10,000 validation windows) | Apple M1 laptop, macOS arm64, Python 3.12.10, PyTorch 2.15.0 (cpu), tiktoken 0.14.0 |
| `lab-2-2-embeddings/d-sweep.csv` | same notebook (`d = 1, 2, 4, 8, 16, 32, 64`, `k = 3`, `H = 128`, Adam `lr = 3e-3`, batch 512, 2000 steps, seed 0; first 4 MB of TinyStories-valid, V = 8,343) | same machine |
| `lab-2-2-embeddings/context-sweep.csv` | same notebook (`k = 1, 2, 3, 4`, `d = 32`, otherwise as above) | same machine |
| `lab-2-2-embeddings/pca-learned.csv` | same notebook (200 most frequent training tokens, `d = 32` learned table after 2000 steps, PCA via `torch.linalg.svd`; `token, count, pc1, pc2, norm`) | same machine |
| `lab-2-2-embeddings/neighbours.csv` | same notebook (top-5 cosine neighbours of 12 words, random table vs trained table, tokens seen at least 20 times) | same machine |
| `lab-2-2-embeddings/analogies.csv` | same notebook (8 analogy pairs written in advance, top-3 by cosine, the three input tokens excluded) | same machine |
| `lab-4-1-roofline/specs.csv` | `notebooks/lab-4-1-roofline.ipynb`, executed headless 2026-11-30 (`torch.cuda.get_device_properties`; bandwidth = bus bits / 8 x 2 x memory clock; peak fp32 = SMs x 128 lanes x 2 x boost clock) | `ai` VM: NVIDIA GeForce RTX 3060 12 GB (driver 580.178.04), Python 3.12.3, PyTorch 2.15.0+cu132 |
| `lab-4-1-roofline/bandwidth.csv` | same notebook (copy and add, 2^12 ... 2^28 float32 elements; median of 7 loops of at least 30 ms timed with CUDA events) | same machine |
| `lab-4-1-roofline/matmul.csv` | same notebook (float32 and float16, `n = 64 ... 8192`, same timer; `flop_per_byte` = 2n^3 / ideal bytes 3n^2 x element size) | same machine |
| `lab-4-1-roofline/skinny.csv` | same notebook (8,192 x 8,192 weights times a [8192, b] matrix, `b = 1 ... 512`, float32 and float16) | same machine |
| `lab-4-1-roofline/launch.csv` | same notebook (one `add_(1)` on a 1-element tensor: Python issue time, back-to-back per op, round trip with synchronize, and one op on 1,000 elements). Varies between runs with CPU speed: 4.1 to 5.8 us back to back in three executions | same machine |
| `lab-4-1-roofline/fusion.csv` | same notebook (`gelu(x * 2 + 1)`, 2^16 ... 2^26 floats, eager vs `torch.compile`; softmax over 4096 x 4096 as 5 ops, `torch.softmax`, and 5 ops compiled; ideal bytes per element 24/8 and 32/8/8) | same machine, Triton 3.9.0 |
| `lab-4-1-roofline/roofline-points.csv` | same notebook (every point of the roofline: intensity, GFLOP/s, roof built from the measured bandwidth 336.2 GB/s and the spec fp32 peak or the best measured fp16 matmul) | same machine |
| `lab-4-1-roofline/ncu.csv` | same notebook, optional cell (Nsight Compute 2025.3.1, one kernel each: add of 2^27 floats, matmul 4096 float32 and float16, 8192 x 8192 matrix-vector float16; `ncu` locks clocks to base, so durations are longer than the event timings) | same machine |
