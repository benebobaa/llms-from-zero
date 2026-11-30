"""GPU probe for LLMs from Zero: the same measurements on every GPU, printed as CSV.

Run on any CUDA machine (`python3 tools/gpu_probe.py`), or on Colab with
`colab run --gpu <T4|L4|A100|G4> tools/gpu_probe.py`. Prints a heartbeat so the
Colab CLI does not time out, then CSV blocks between `BEGIN <name>` and `END <name>`.

Measures:
- facts: name, compute capability, SMs, memory, L2, driver, versions
- bandwidth: a 1 GiB device-to-device copy (bytes read + written), best of 20
- matmul: n x n at 4096 and 8192 in fp32 (TF32 off), tf32, fp16, bf16, and fp8 e4m3
  (torch._scaled_mm, only on compute capability >= 8.9), best of 10
- gemv: an [8192 x 8192] fp16 matrix times one vector, the shape of one decode step's
  weight read; GB/s counts the matrix bytes only
"""
import subprocess
import sys
import threading
import time

import torch

STOP = False


def heartbeat():
    t0 = time.time()
    while not STOP:
        time.sleep(10)
        if not STOP:
            print(f"... probing {time.time() - t0:.0f}s", flush=True)


def timed(fn, reps):
    fn()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        best = min(best, a.elapsed_time(b) / 1000.0)
    return best


def main():
    global STOP
    threading.Thread(target=heartbeat, daemon=True).start()
    dev = torch.device("cuda")
    p = torch.cuda.get_device_properties(dev)
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,clocks.max.sm,clocks.max.mem",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    cc = torch.cuda.get_device_capability(dev)
    print("BEGIN facts")
    print("key,value")
    print(f"name,{p.name}")
    print(f"compute_capability,{cc[0]}.{cc[1]}")
    print(f"sm_count,{p.multi_processor_count}")
    print(f"total_memory_gib,{p.total_memory / 2**30:.2f}")
    print(f"l2_cache_mib,{getattr(p, 'L2_cache_size', 0) / 2**20:.2f}")
    print(f"nvidia_smi,\"{smi}\"")
    print(f"python,{sys.version.split()[0]}")
    print(f"torch,{torch.__version__}")
    print("END facts", flush=True)

    rows = []
    n_bytes = 2**30
    x = torch.empty(n_bytes, dtype=torch.uint8, device=dev)
    y = torch.empty_like(x)
    s = timed(lambda: y.copy_(x), 20)
    rows.append(("bandwidth", "copy_1GiB", "", f"{2 * n_bytes / s / 1e9:.1f}", "GB/s", f"{s * 1e3:.3f}"))
    del x, y

    def mm(dtype, n, tf32=False):
        torch.backends.cuda.matmul.allow_tf32 = tf32
        a = torch.randn(n, n, device=dev, dtype=dtype)
        b = torch.randn(n, n, device=dev, dtype=dtype)
        s = timed(lambda: a @ b, 10)
        torch.backends.cuda.matmul.allow_tf32 = False
        return s

    for n in (4096, 8192):
        for label, dtype, tf32 in (("fp32", torch.float32, False), ("tf32", torch.float32, True),
                                   ("fp16", torch.float16, False), ("bf16", torch.bfloat16, False)):
            s = mm(dtype, n, tf32)
            rows.append(("matmul", label, n, f"{2 * n**3 / s / 1e12:.2f}", "TFLOP/s", f"{s * 1e3:.3f}"))
        if cc >= (8, 9) and hasattr(torch, "float8_e4m3fn"):
            try:
                a = torch.randn(n, n, device=dev).to(torch.float8_e4m3fn)
                b = torch.randn(n, n, device=dev).to(torch.float8_e4m3fn).t()  # column-major second operand
                one = torch.tensor(1.0, device=dev)
                s = timed(lambda: torch._scaled_mm(a, b, scale_a=one, scale_b=one, out_dtype=torch.bfloat16), 10)
                rows.append(("matmul", "fp8_e4m3", n, f"{2 * n**3 / s / 1e12:.2f}", "TFLOP/s", f"{s * 1e3:.3f}"))
            except Exception as e:  # report, do not hide
                rows.append(("matmul", "fp8_e4m3", n, "error", type(e).__name__, str(e)[:80].replace(",", ";")))
        else:
            rows.append(("matmul", "fp8_e4m3", n, "unsupported", f"cc {cc[0]}.{cc[1]} < 8.9", ""))
        torch.cuda.empty_cache()

    w = torch.randn(8192, 8192, device=dev, dtype=torch.float16)
    v = torch.randn(8192, 1, device=dev, dtype=torch.float16)
    s = timed(lambda: w @ v, 50)
    rows.append(("gemv", "fp16_8192x8192", 8192, f"{w.numel() * 2 / s / 1e9:.1f}", "GB/s", f"{s * 1e3:.4f}"))

    STOP = True
    print("BEGIN results")
    print("kind,label,n,value,unit,best_ms")
    for r in rows:
        print(",".join(str(c) for c in r))
    print("END results", flush=True)


if __name__ == "__main__":
    main()
