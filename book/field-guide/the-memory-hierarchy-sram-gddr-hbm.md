# The memory hierarchy (SRAM, GDDR, HBM)

## What and why

A GPU stores numbers in layers that trade capacity for speed: tiny, fast on-chip SRAM sits next to the cores, while big, slower VRAM holds the model. Moving weights from VRAM to the cores is often slower than the arithmetic itself. Gaming cards use GDDR6, whereas data-centre GPUs stack HBM beside the die for nearly ten times the bandwidth. Because single-user decode reads every weight from VRAM once per token, VRAM bandwidth caps generation speed.

## Diagram

{{diagram ../../vol-4/diagrams/ch-4-1-04.jsx | Memory hierarchy of the RTX 3060 with driver sizes and bandwidths}}

## Minimal example

From Ch 0.1 and Ch 4.1: a 3 B model in 16-bit weights takes `6 GB`. At the RTX 3060's spec `360 GB/s`, one read takes `1/60 s` (`≈ 60 tok/s`). At measured `336.2 GB/s`:

```python
bytes_weights = 6e9      # 3B params × 2 bytes (float16)
bw_measured = 336.2e9    # GB/s from Lab 4.1 add benchmark
ms_per_token = bytes_weights / bw_measured * 1e3   # 17.8 ms -> <= 56 tok/s
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `256 KB` / SM | RTX 3060 registers (`65,536` × 4 B), lane speed | Ch 4.1, `data/lab-4-1-roofline/specs.csv` |
| `128 KB` / SM (`≤ 100 KB` shared) | on-chip L1/SRAM per SM; `≈ 6.4 TB/s` theoretical across all 28 SMs together | Ch 4.1, `data/lab-4-1-roofline/specs.csv` |
| `2.25 MiB` (`2,359,296` B) | RTX 3060 L2 cache as the driver reports it (a `2 MiB` copy shows `570.5 GB/s`, which is only bytes ÷ the `3.7 µs` launch floor, not the cache's speed) | Ch 4.1, `data/lab-4-1-roofline/bandwidth.csv` |
| `12 GB` GDDR6, `360 GB/s` spec | RTX 3060 VRAM (`192`-bit bus at `7,501 MHz`) | Ch 4.1, `data/lab-4-1-roofline/specs.csv` |
| `336.2 GB/s` (`93.4 %` of spec) | RTX 3060 best sustained bandwidth (`3 GiB` add) | Ch 4.1, `data/lab-4-1-roofline/bandwidth.csv` |
| `80 GB` HBM at `3.35 TB/s` | NVIDIA H100 SXM VRAM (published spec, not run here; the PCIe card has less) | Ch 0.1, Ch 4.1 |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Benchmark reads `570.5 GB/s` on a `360 GB/s` card | A `2 MiB` copy takes the same `3.7 µs` as a `32 KiB` one: it is limited by the launch floor, and bytes ÷ floor exceeds the spec; the data fits the `2.25 MiB` L2 cache but cannot measure it | Benchmark tensors many times larger than L2, with enough work per launch to clear the floor |
| Spec-sheet ceiling overpredicts speed by ~7 % | Sustained bandwidth tops out at `336.2 GB/s` (`93.4 %`) | Use measured copy/add bandwidth for ceilings |
| `OutOfMemoryError` loading a `7 B` 16-bit model (`14 GB`) | Weights exceed `12 GB` GDDR6 capacity | Compute `params × bytes` first; quantize or shard |

## Related

- [Arithmetic intensity and the roofline](arithmetic-intensity-and-the-roofline.html)
- [Shared memory and tiling](shared-memory-and-tiling.html)
- [The KV cache](the-kv-cache.html)
- [Ch 4.1 · Why GPUs: Compute, Memory and the Roofline](../vol-4/ch-4-1.html)
- [Lab 4.1](../vol-4/lab-4-1.html)
