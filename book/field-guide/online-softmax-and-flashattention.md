# Online softmax and FlashAttention

## What and why

Standard attention writes the `[B, H, T, T]` score and probability matrices to VRAM, causing `O(T²)` memory growth and pinning tensor cores on the memory bus (`1.61 TFLOP/s` on the RTX 3060). **Online softmax** removes the need to see an entire row at once by walking through chunks, tracking running `(m, l, õ)` and rescaling earlier sums by `α = exp(m_old − m_new)` whenever the maximum rises. **FlashAttention** pairs online softmax with SRAM tiling of `Q`, `K`, and `V` so the `T × T` matrix never touches VRAM — exact attention, `O(T)` peak memory, causal block skipping, and compute-bound tensor-core speed without removing a single matmul FLOP.

## Diagram

{{diagram ../../vol-4/diagrams/ch-4-3-04.jsx | FlashAttention tiles Q, K, V through on-chip SRAM with online softmax, never writing T × T to VRAM}}

## Minimal example

From Ch 4.3 (inner online-softmax update inside Lab 4.3's Triton FlashAttention loop):

```python
qk = tl.dot(q, tl.trans(k)) * scale
qk = tl.where(valid, qk, -float("inf"))
m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
p = tl.exp(qk - m_ij[:, None])
alpha = tl.exp(m_i - m_ij)
l_i = l_i * alpha + tl.sum(p, axis=1)
acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
m_i = m_ij
```

On `x = [2.0, 1.0, 4.0, 0.0]`, `v = [10, 20, 30, 40]` split into two chunks, rescaling chunk 1 by `α = exp(2 − 4) = 0.135335` gives `27.489343`, matching full softmax with error `0.00 × 10⁰`.

## Key numbers

| Number | What it is | Source |
| --- | --- | --- |
| `4.3772 ms` vs `64.0502 ms` (`14.6 ×`) | Causal SDPA FlashAttention vs naive at `T = 4,096` (`B = 4, H = 12, d = 64`, fp16) | `data/lab-4-3-triton/attention-bench.csv` |
| `96.9 MiB` vs `3,192.2 MiB` (`33 ×`) | Peak VRAM at `T = 4,096`: SDPA FlashAttention vs naive (`48.9 ×` less at `T = 6,144`) | `data/lab-4-3-triton/attention-bench.csv` |
| `24.67 TFLOP/s` (`91.4 %`) | SDPA FlashAttention at `T = 16,384` (`387.1 MiB`) vs `1.61 TFLOP/s` naive at `T = 4,096` | `data/lab-4-3-triton/attention-bench.csv` |
| `840 MiB` vs `6,240 MiB` (`7.4 ×`) | Causal FlashAttention (`B_r = 128`) vs 3-kernel standard IO at `T = 4,096` (`117` vs `15.8 FLOP/byte`) | `data/lab-4-3-triton/io-model.csv` |
| `OOM` vs `193.6 MiB` (`16.96 ms`) | Naive fails allocating a second `6.00 GiB` matrix at `T = 8,192`; SDPA succeeds | `data/lab-4-3-triton/attention-bench.csv` |

## How it fails

| Symptom | Cause | Fix |
| --- | --- | --- |
| Silent wrong output (`o = 20.153513` vs `27.489343`, error `7.34`), no crash or `NaN` | Omitted `α = exp(m_old − m_new)` rescaling when a later chunk raised the running max | Multiply both `l_i` and `acc` by `exp(m_old − m_new)` on every chunk update |
| Production OOM when long prompts (`T = 8,192`) arrive after short tests passed | `F.scaled_dot_product_attention` silently fell back to `O(T²)` math backend (e.g. `float32` or dense float mask) | Use `float16`/`bfloat16` with `is_causal=True`; assert backend with `sdpa_kernel(...)` and peak-VRAM CI tests |
| Unit test `torch.equal(naive_fp16, sdpa_fp16)` fails on `322,421 / 524,288` elements (`1.95 × 10⁻³` max diff) | Tiling changes fp16 summation order and keeps `acc` in fp32 (making SDPA nearly twice as accurate vs fp32) | Test with `torch.allclose` and verify both implementations against a float32 reference |

## Related

- [Attention: query, key, value](attention-query-key-value.html)
- [Triton](triton.html)
- [Shared memory and tiling](shared-memory-and-tiling.html)
- [Operator fusion](operator-fusion.html)
- [Ch 4.3 · Triton and FlashAttention](../vol-4/ch-4-3.html)
- [Lab 4.3](../vol-4/lab-4-3.html)
