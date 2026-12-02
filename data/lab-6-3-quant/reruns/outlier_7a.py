"""Failure playground 7a of Lab 6.3, rerun on CPU.

Same cells as the notebook: read `model.layers.22.self_attn.o_proj.weight` (the "typical" matrix, max/std 15.4)
of Qwen2.5-1.5B-Instruct rev 989aa7980e, plant one weight of 40 standard deviations at [17, 5], quantize to int4
with one scale for the whole tensor, report output error against 64 random inputs (seed 1) and the share of zeros.
The tensor is read with HTTP range requests from the model's safetensors file (4.7 MB), so the model is never loaded.
Usage: uv run --with torch --with numpy python3 outlier_7a.py [tensor.bin]
"""
import json, struct, sys, urllib.request, torch

URL = "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/989aa7980e/model.safetensors"
NAME = "model.layers.22.self_attn.o_proj.weight"


def get(rng):
    return urllib.request.urlopen(urllib.request.Request(URL, headers={"Range": f"bytes={rng}"}), timeout=300).read()


if len(sys.argv) > 1:
    raw = open(sys.argv[1], "rb").read()
else:
    n = struct.unpack("<Q", get("0-7"))[0]
    a, b = json.loads(get(f"8-{8 + n - 1}"))[NAME]["data_offsets"]
    raw = get(f"{8 + n + a}-{8 + n + b - 1}")
W0 = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(1536, 1536).float()
print("max/std of the real matrix:", round((W0.abs().max() / W0.std()).item(), 1), "(weight-scan.csv: 15.4)")


def quantize(w, bits=8):  # the notebook's quantize(), per-tensor symmetric branch
    qmax = 2 ** (bits - 1) - 1
    blocks = w.reshape(1, -1)
    scale = blocks.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / qmax
    q = torch.clamp(torch.round(blocks / scale), -qmax, qmax)
    return (q * scale).reshape(w.shape), q.to(torch.int32), scale


Wb = W0.clone()
Wb[17, 5] = 40 * Wb.std()
Xb = torch.randn(Wb.shape[1], 64, generator=torch.Generator().manual_seed(1))
deq, q, scale = quantize(Wb, 4)
print("matrix", tuple(Wb.shape), "| largest |w| / std =", round((Wb.abs().max() / Wb.std()).item(), 1))
print("output error:", f"{100 * ((deq @ Xb - Wb @ Xb).norm() / (Wb @ Xb).norm()).item():.1f} %")
print("share of weights stored as the integer 0:", f"{100 * (q == 0).float().mean().item():.2f} %")
print("scale:", f"{scale.item():.5f}", "| std of the weights:", f"{Wb.std().item():.5f}")
