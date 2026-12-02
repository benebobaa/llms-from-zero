# Tensor and pipeline parallelism

## What and why

When a model or layer is too large for data parallelism and sharding alone, tensor parallelism splits every layer's weight matrices across GPUs while pipeline parallelism cuts the stack of layers into consecutive stages. In Megatron-LM tensor parallelism, an MLP splits its first matrix `A` by columns and second matrix `B` by rows so `GELU` runs locally without communication, followed by one all-reduce on the partial sums—requiring two all-reduces forward and two backward per Transformer block, so it lives on fast intra-node NVLink. Pipeline parallelism sends only small boundary activations point-to-point across servers, but pays an idle **bubble** of `(p − 1) / (m + p − 1)` for `p` stages and `m` micro-batches.

## Diagram

{{diagram ../../vol-5/diagrams/ch-5-3-05.jsx | Tensor parallelism: columns of A, rows of B, and one all-reduce to sum partial outputs}}

## Minimal example

From Ch 5.3: pipeline schedule for `p = 4` stages and `m = 4` micro-batches (`.` is idle, bubble `3/7 = 0.4286`):

```text
stage 0: 0 1 2 3 . . .
stage 1: . 0 1 2 3 . .
stage 2: . . 0 1 2 3 .
stage 3: . . . 0 1 2 3
```

In Lab 5.3's 2-way tensor-parallel MLP (`d = 64, h = 256`), each rank holds `16,576` of `33,088` params and matches the unsplit output to `1.19e-06`.

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `1.19e-06` (out), `1.40e-09` (input grad) | max diff of Lab 5.3's 2-way CPU tensor-parallel MLP vs unsplit (`8,192` B/all-reduce) | Ch 5.3, `data/lab-5-3-parallel/tensor-parallel-check.csv` |
| `16,576` (`2`-way) / `8,320` (`4`-way) of `33,088` | parameters stored per rank in Lab 5.3's tensor-parallel MLP | Ch 5.3, `data/lab-5-3-parallel/tensor-parallel-check.csv` |
| `(p − 1) / (m + p − 1)` | GPipe pipeline bubble fraction (verified on all `18` Lab 5.3 grids) | Ch 5.3, `data/lab-5-3-parallel/pipeline-bubble.csv` |
| `0.4286` (`p=4, m=4`) → `0.1579` (`p=4, m=16`) | pipeline idle share as micro-batches increase (`0.1795` at `p=8, m=32`) | Ch 5.3, `data/lab-5-3-parallel/pipeline-bubble.csv` |
| `8 × 4 × 32 = 1,024` GPUs | illustrative 3D layout: TP `8` (NVLink) × PP `4` × DP `32` (not run here) | Ch 5.3 |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Forward output matches (`1.19e-06`), yet input gradient is wrong by `1.89e-03` | Backward all-reduce (`f` operator) was omitted in tensor parallelism | All-reduce input gradients in backward and verify against unsplit layer |
| Pipeline workers sit idle `43 %`–`75 %` of the step | Too few micro-batches `m` relative to stages `p` | Increase `m` (with activation checkpointing to bound memory) |
| Tensor parallelism across servers runs far slower than expected | All-reduce inside every layer saturates slow inter-node links (`50 GB/s` IB vs `300–450 GB/s` NVLink, both per direction) | Keep tensor parallelism inside one NVLink server; put pipeline/DP across servers |

## Related

- [Data parallelism and all-reduce](data-parallelism-and-all-reduce.html)
- [ZeRO and FSDP](zero-and-fsdp.html)
- [Activation checkpointing](activation-checkpointing.html)
- [Ch 5.3 · Many GPUs](../vol-5/ch-5-3.html)
- [Lab 5.3](../vol-5/lab-5-3.html)
