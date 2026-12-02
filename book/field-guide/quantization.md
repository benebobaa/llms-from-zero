# Quantization

## What and why

Because decode is limited by weight bytes read from VRAM, **quantization** stores weights in 8 or 4 bits instead of 16 using a scale `s` and rounded integers `q = round(w / s)` so `w ≈ q · s`. Using one scale per group of `32` to `128` weights stops a single outlier weight from collapsing the rest of the matrix to zero, while formats like NF4 space levels for bell-shaped weights and methods like LLM.int8() keep activation outlier channels in 16 bits. Quantization both fits larger, better models on small GPUs (a 4-bit 7 B beats a 16-bit 1.5 B) and speeds up decode — provided a fused kernel unpacks packed weights in registers rather than expanding them in VRAM.

## Diagram

{{diagram ../../vol-6/diagrams/ch-6-3-03.jsx | Per-tensor, per-row and per-group scales: more scales, less waste, a little more storage}}

## Minimal example

From `notebooks/src/lab-6-3-quant.py` (symmetric per-group quantization):

```python
qmax = 2 ** (bits - 1) - 1                          # 127 (int8), 7 (int4)
blocks = w.reshape(-1, group)
scale = blocks.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / qmax
q = torch.clamp(torch.round(blocks / scale), -qmax, qmax)
w_hat = (q * scale).reshape_as(w)
```

On `[0.12, −0.31, 0.05, 0.27, −0.08, 0.19, −0.22, 1.60]`, int4 with one scale has mean error `0.051`; splitting into two groups of 4 cuts it to `0.019`.

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `3.09` → `1.78` → `1.21 GB` | Qwen2.5-1.5B weights: 16-bit (`3,087,429,632 B`), LLM.int8 (`1,784,401,920 B`), NF4 (`1,214,085,120 B`) | `data/lab-6-3-quant/formats.csv` |
| `10.884` / `10.962` / `11.855` / `8.756` | WikiText-2 perplexity (`65,472` tokens): 1.5B 16-bit, 8-bit, NF4, and 7B NF4 (`5.85 GB`) | `data/lab-6-3-quant/formats.csv` |
| `11.94 ms` → `7.75 ms` (`1.54×`) | CUDA-graph decode: 16-bit (`84` tok/s) vs NF4 (`129` tok/s; eager NF4 is slower at `28.88 ms`) | `data/lab-6-3-quant/formats.csv` |
| `43.5 µs` vs `85.7 µs` vs `1,033.7 µs` | `[8960, 1536]` matvec: fused NF4 (`1.97×` faster), 16-bit `F.linear`, PyTorch unpack-then-matmul (`12×` slower) | `data/lab-6-3-quant/dequant-microbench.csv` |
| `97.42 %` → `14.60 %` | Int4 output error on worst outlier matrix (`max/std = 102.8`): per-tensor vs group `128` (`4.125` bpw) | `data/lab-6-3-quant/quant-error.csv` |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Int4 model collapses (`8,590,864` perplexity; `96.1 %` output error and `98.9 %` zero weights with a `40σ` outlier) | One per-tensor scale is stretched by a single outlier weight, rounding normal weights to `0` | Use per-group scales (`32`–`128`), NF4, or calibrated GPTQ/AWQ; split activation outlier channels (`LLM.int8()`) |
| 4-bit or 8-bit model decodes *slower* (`28.88 ms` NF4, `89.64 ms` LLM.int8 vs `20.50 ms` 16-bit) or unpack takes `1,033.7 µs` | Expanding packed weights in VRAM or launching `3,917` kernels/step in Python hides GPU savings | Use fused dequantize-matmul kernels and CUDA graphs (or a serving engine with fused GPTQ/AWQ kernels) |
| Model comparison reports a fake `1.92×` win (`16.2` vs `31.2`) or a `46 %` worse model (`16.2` vs `23.7` for the same model, only the window differs) | Comparing perplexities across different tokenizers (`GPT-2` vs `Qwen`) or context windows (`256` vs `1,024`) | Hold text, window, and tokenizer identical, or compare bits per byte (`1.12` vs `0.95` bits) |

## Related

- [Prefill and decode](prefill-and-decode.html)
- [Perplexity](perplexity.html)
- [Number formats (fp32, bf16, fp16, fp8)](number-formats-fp32-bf16-fp16-fp8.html)
- [Speculative decoding](speculative-decoding.html)
- [Ch 6.3 · Quantization and Speculative Decoding](../vol-6/ch-6-3.html)
- [Lab 6.3](../vol-6/lab-6-3.html)
