# Vol 4 · Why GPUs — chapter specs

Readers can build and train a tiny GPT (Vol 3). This volume goes down to the hardware. Every lab needs an
NVIDIA GPU: students use Kaggle/Colab (T4); the book measures on the RTX 3060 (Ampere, sm_86, 12 GB GDDR6,
360 GB/s; CUDA 13.0 driver, PyTorch 2.15.0+cu132). Workers run GPU code ONLY through `agy-gpu`
(launched with `AGY_WORKER_GPU=1`). Anything the 3060 cannot do (FP8, HBM, NVLink, multi-GPU) is labelled
"not run here" with a cited source. Never quote T4 numbers unless measured; say "your T4 will differ".
Volume explorer: **roofline plotter** (Ch 4.1).

---

## Ch 4.1 · Why GPUs: Compute, Memory and the Roofline

Lab slug: `lab-4-1-roofline`. Tabs: `ch-4-1`, `lab-4-1`, `review-4-1`.

**Question:** Lab 0.1 showed a GPU multiplying matrices 50× faster than a CPU but losing on tiny ones. What
decides how fast a piece of GPU code can possibly run?

**Must teach:**
- CPU vs GPU design: few strong cores with big caches vs thousands of simple lanes; latency vs throughput.
- The GPU's organisation: SMs, warps of 32 threads, SIMT; the memory hierarchy (registers, shared
  memory/L1, L2, global memory) with the RTX 3060's numbers (28 SMs, 128 KB L1/shared per SM, 2.25 MiB L2 (driver-reported; spec sheets often say 3 MB),
  12 GB at 360 GB/s) — same figures as Ch 0.1.
- Arithmetic intensity = FLOP / bytes moved; compute-bound vs memory-bound; the roofline:
  attainable = min(peak FLOP/s, intensity × bandwidth); the ridge point (compute for the 3060: 12.7 TFLOP/s
  fp32 ÷ 360 GB/s ≈ 35 FLOP/byte; and the fp16 tensor-core figure only if measured or cited).
- Worked intensities: vector add (1 FLOP per 12 bytes), matmul n×n (2n³ / 12n² bytes in fp32 → grows with n:
  explains Lab 0.1's curve), elementwise GELU, softmax.
- Kernel launch overhead and why tiny ops lose (Lab 0.1, Lab 1.3) — measure launch latency.
- Operator fusion as the cure for memory-bound chains (preview of 4.3).
- In production: most LLM inference decode work is memory-bound (preview Vol 6); profilers (Nsight Systems/
  Compute) are how engineers find out which roof they hit — `ncu`/`nsys` are available to the book user on the VM.

**Lab:** MEASURE on the GPU: achieved bandwidth of a large copy / vector add (GB/s vs the 360 GB/s spec);
achieved FLOP/s of matmul at several sizes (fp32, fp16); an elementwise chain (x*2+1 then GELU) unfused vs
`torch.compile`d; kernel launch latency (time of a tiny op); place every measurement on a roofline →
`data/lab-4-1-roofline/*.csv`. Failure playgrounds: (a) timing without synchronize again (callback Lab 0.1),
now with `torch.cuda.Event`; (b) "my kernel is slow" when it is memory-bound: optimising FLOPs does nothing
(show); (c) measuring the first call (compilation/warm-up) as steady state.
**Diagrams:** at a glance; CPU vs GPU die/organisation; SM → warp → thread; memory hierarchy with sizes and
bandwidths; arithmetic intensity worked examples; the measured roofline chart (points from CSV, roofs from
spec and measured bandwidth); fusion before/after; lab what-you-will-build.
**Explorer `roofline.jsx`:** sliders for peak FLOP/s, bandwidth and an operation's intensity (with presets:
RTX 3060 fp32, RTX 3060 fp16-measured, T4 spec, H100 spec — spec values only from cited sources) showing
the attainable performance point under the roof and which roof limits it.
**References:** horace-he-making-deep-learning-go-brrrr (core), roofline-model (core),
nvidia-cuda-c-programming-guide (optional), textbook-pmpp (optional).

---

## Ch 4.2 · Your First CUDA Kernels

Lab slug: `lab-4-2-cuda`. Tabs: `ch-4-2`, `lab-4-2`, `review-4-2`.

**Question:** what does code that runs on the GPU actually look like, and why is a naive matrix multiply so
much slower than PyTorch's?

**Must teach:**
- The CUDA model: kernel, grid, block, thread; `threadIdx`, `blockIdx`, `blockDim`; one thread per output
  element; bounds checks; host vs device memory and copies.
- A vector-add kernel, line by line; compile and call it from Python (`torch.utils.cpp_extension.load_inline`
  — needs nvcc, which exists on the VM and on Kaggle/Colab; or CuPy RawKernel if simpler — pick one and
  make it work on Colab too).
- Naive matmul kernel; measure; why it is slow (each thread rereads rows/columns from global memory:
  compute its intensity); tiled matmul with shared memory (`__shared__`, `__syncthreads()`); measure again;
  compare with cuBLAS (`torch.matmul`). Explain coalesced memory access with a picture.
- Warps and divergence, briefly; occupancy as a word, not a lecture.
- In production: almost nobody hand-writes matmuls (cuBLAS/CUTLASS do), but fused custom kernels are how
  FlashAttention and inference engines get their speed; Triton (4.3) makes this easier.

**Lab:** vector add; naive matmul; tiled matmul (tile 16/32); correctness checks against torch (max abs
error); MEASURE GFLOP/s for naive / tiled / cuBLAS at n = 256 … 4096 → CSV; profile one kernel with `ncu`
if it works for the book user (report what it shows; skip with a note if not). Failure playgrounds:
(a) missing bounds check → wrong results or illegal memory access for n not divisible by the block size;
(b) missing `__syncthreads()` in the tiled kernel → wrong results that change run to run; (c) launching
with too many threads per block → launch error (read it).
**Diagrams:** at a glance; grid/block/thread mapping onto a matrix; naive matmul memory reads; tiling with
shared memory; coalesced vs strided access; measured naive/tiled/cuBLAS chart; lab what-you-will-build.
**References:** simon-boehm-cuda-matmul (core), textbook-pmpp (optional), gpu-mode-youtube-channel (optional),
nvidia-cuda-c-programming-guide (optional).

---

## Ch 4.3 · Triton and FlashAttention

Lab slug: `lab-4-3-triton`. Tabs: `ch-4-3`, `lab-4-3`, `review-4-3`.

**Question:** attention's T×T matrix (Ch 3.1) is huge and memory-bound. How does FlashAttention compute
exactly the same result without ever writing that matrix to GPU memory?

**Must teach:**
- Triton: write GPU kernels in Python at the block level; a fused softmax kernel (one read, one write) vs
  PyTorch's unfused ops; measure.
- Online softmax: computing softmax in chunks with a running max and running sum (worked numbers on two
  chunks, showing it equals the full softmax) — the key trick.
- FlashAttention: tile Q, K, V into SRAM-sized blocks, keep running statistics, never materialise T×T;
  IO complexity argument in words and numbers (bytes moved for T = 4,096); exact, not approximate.
- Measure PyTorch's `scaled_dot_product_attention` (which can use a FlashAttention backend on Ampere) vs a
  naive implementation: time and peak memory vs T.
- In production: FlashAttention 1/2 (cite), why it enabled long contexts; it is the canonical example of
  IO-aware design.

**Lab:** Triton fused softmax vs `torch.softmax` (correctness + GB/s); a didactic online-softmax in
PyTorch on chunks (exactness check); naive attention vs SDPA: MEASURE time and peak memory
(`torch.cuda.max_memory_allocated`) for T = 512 … 8,192 (until naive runs out of memory — record where) →
CSV. If a minimal Triton FlashAttention forward kernel is feasible in ~100 lines, include it as optional,
checked against SDPA. Failure playgrounds: (a) online softmax without rescaling the running sum when the
max changes → wrong answer (show); (b) naive attention out of memory at long T (read the error, compute
why); (c) comparing fp16 results with exact equality → "mismatch" that is just rounding (use tolerances).
**Diagrams:** at a glance; unfused vs fused memory traffic; online softmax over two chunks with numbers;
FlashAttention tiling of Q/K/V through SRAM; measured time and memory vs T charts; lab what-you-will-build.
**References:** flashattention-1 (core), flashattention-2 (optional), horace-he-making-deep-learning-go-brrrr (optional).

---

## Vol 4 finish
Overview, glossary terms (SM, warp, SIMT, arithmetic intensity, roofline, kernel, shared memory, coalescing,
fusion, Triton, online softmax, FlashAttention), publish when every page builds with zero warnings.
