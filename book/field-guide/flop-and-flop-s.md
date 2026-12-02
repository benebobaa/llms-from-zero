# FLOP and FLOP/s

## What and why

A FLOP is one floating-point operation (an add or multiply), and FLOP/s measures how many a chip performs per second. Nearly all arithmetic in an LLM is matrix multiplication, where multiplying two `n × n` matrices takes `2n³` FLOP (`n³` multiplies and about as many adds). Counting FLOP lets you compare processors on the same workload and check how close a run comes to hardware peak. It also explains why GPUs beat CPUs only on big matrices: small multiplies cannot hide a GPU's fixed launch cost.

## Diagram

{{diagram ../../vol-0/diagrams/ch-0-1-05.jsx | Matrix multiply speed (GFLOP/s) measured in Lab 0.1}}

## Minimal example

From `notebooks/src/lab-0-1-setup.py`: a `4096 × 4096` matmul performs `2 × 4096³ ≈ 137 billion` FLOP. Divide by median seconds to get GFLOP/s:

```python
a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
b = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
# after warm-up and torch.cuda.synchronize():
gflops = 2 * 4096**3 / seconds / 1e9   # 25,843 GFLOP/s on RTX 3060 (5.318 ms)
```

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `2n³` FLOP | arithmetic in an `n × n` matrix multiply | Ch 0.1 |
| `12.7 TFLOP/s` (`12,737 GFLOP/s`) | RTX 3060 spec peak fp32 (`3,584 × 2 × 1.777 GHz`) | Ch 0.1, Ch 4.1 |
| `7,634 GFLOP/s` | RTX 3060 fp32 matmul at `n = 4096` (~60 % of spec) | Ch 0.1, `data/lab-0-1/rtx3060-vm.csv` |
| `25,843 GFLOP/s` | RTX 3060 fp16 matmul at `n = 4096` (~3.4× fp32) | Ch 0.1, `data/lab-0-1/rtx3060-vm.csv` |
| `483` / `838 GFLOP/s` | PC CPU (10 VM cores) / Apple M1 CPU fp32 at `n = 4096` | Ch 0.1, Lab 0.1 |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| "Measured" `2,127 TFLOP/s` on a Colab T4 (`data/lab-0-1/colab-t4-run.txt`; its measured fp32 matmul is `3,085 GFLOP/s`) | Missing `synchronize` timed kernel queueing, not compute | Call `torch.cuda.synchronize()` or CUDA events |
| GPU (`175 GFLOP/s`) trails CPU (`266`) at `n = 128` | Fixed GPU launch cost dominates tiny multiplies | Batch work into larger matrices |
| High peak FLOP/s, yet slow single-user decode | Decode is memory-bandwidth bound, not compute bound | Batch requests or quantize weights |

## Related

- [Arithmetic intensity and the roofline](arithmetic-intensity-and-the-roofline.html)
- [Number formats (fp32, bf16, fp16, fp8)](number-formats-fp32-bf16-fp16-fp8.html)
- [Timing GPU code](timing-gpu-code.html)
- [Ch 0.1 · From Silicon to a Chat Reply](../vol-0/ch-0-1.html)
- [Lab 0.1](../vol-0/lab-0-1.html)
