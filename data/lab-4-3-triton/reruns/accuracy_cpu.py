"""CPU rerun of Lab 4.3's accuracy cells: online_softmax_1d, tiled_flash_attention_ref and playground 8c
(functions copied from notebooks/src/lab-4-3-triton.py). On CPU, F.scaled_dot_product_attention is PyTorch's
CPU flash kernel, not the GPU FlashAttention backend, so these values are not the GPU values.
Run from the repo root: uv run --python 3.12 --with torch python data/lab-4-3-triton/reruns/accuracy_cpu.py"""
import math
import torch
import torch.nn.functional as F

print(f"torch {torch.__version__}, cpu\n")


def online_softmax_1d(x, block_size=64):
    m = torch.tensor(-float("inf"), dtype=x.dtype)
    l = torch.tensor(0.0, dtype=x.dtype)
    for start in range(0, x.numel(), block_size):
        blk = x[start: start + block_size]
        m_new = torch.maximum(m, blk.max())
        l = l * torch.exp(m - m_new) + torch.exp(blk - m_new).sum()
        m = m_new
    return torch.exp(x - m) / l


def naive_attention(q, k, v, is_causal=True):
    T, d = q.shape[-2], q.shape[-1]
    scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(d))
    if is_causal:
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    return torch.matmul(torch.softmax(scores, dim=-1), v)


def tiled_flash_attention_ref(q, k, v, block_r=64, block_c=64, is_causal=True):
    B, H, T, D = q.shape
    scale = 1.0 / math.sqrt(D)
    out = torch.empty_like(q)
    for r0 in range(0, T, block_r):
        r1 = min(r0 + block_r, T)
        q_blk = q[:, :, r0:r1, :]
        br = r1 - r0
        m_i = torch.full((B, H, br, 1), -float("inf"), dtype=torch.float32)
        l_i = torch.zeros((B, H, br, 1), dtype=torch.float32)
        acc = torch.zeros((B, H, br, D), dtype=torch.float32)
        c_end = r1 if is_causal else T
        for c0 in range(0, c_end, block_c):
            c1 = min(c0 + block_c, T)
            k_blk = k[:, :, c0:c1, :]
            v_blk = v[:, :, c0:c1, :]
            s_blk = torch.matmul(q_blk.float(), k_blk.float().transpose(-2, -1)) * scale
            if is_causal and c1 > r0:
                q_pos = torch.arange(r0, r1)[:, None]
                k_pos = torch.arange(c0, c1)[None, :]
                s_blk = s_blk.masked_fill(k_pos > q_pos, float("-inf"))
            m_new = torch.maximum(m_i, s_blk.max(dim=-1, keepdim=True).values)
            p_blk = torch.exp(s_blk - m_new)
            alpha = torch.exp(m_i - m_new)
            l_i = l_i * alpha + p_blk.sum(dim=-1, keepdim=True)
            acc = acc * alpha + torch.matmul(p_blk, v_blk.float())
            m_i = m_new
        out[:, :, r0:r1, :] = (acc / l_i).to(q.dtype)
    return out


torch.manual_seed(42)
vec = torch.randn(4096, dtype=torch.float32)
d = (online_softmax_1d(vec, 64) - torch.softmax(vec, dim=0)).abs().max().item()
print(f"online_softmax_1d (4096 float32, block 64, seed 42): max abs diff vs torch.softmax = {d:.2e}")

q = torch.randn(2, 4, 256, 64); k = torch.randn(2, 4, 256, 64); v = torch.randn(2, 4, 256, 64)
for causal in (False, True):
    ref = naive_attention(q, k, v, causal)
    til = tiled_flash_attention_ref(q, k, v, 64, 64, causal)
    print(f"tiled_flash_attention_ref (2x4x256x64 float32, causal={causal}): max abs diff = {(til - ref).abs().max().item():.2e}")

print("\nPlayground 8c on CPU (seed 7, 2x8x512x64 float16, causal), several seeds for the accuracy ratio:")
for seed in (7, 0, 1, 2, 3):
    torch.manual_seed(seed)
    qc = torch.randn(2, 8, 512, 64, dtype=torch.float16); kc = torch.randn_like(qc); vc = torch.randn_like(qc)
    f32 = naive_attention(qc.float(), kc.float(), vc.float(), True)
    n16 = naive_attention(qc, kc, vc, True)
    s16 = F.scaled_dot_product_attention(qc, kc, vc, is_causal=True)
    dn = (n16.float() - f32).abs(); ds = (s16.float() - f32).abs()
    n_diff = int((n16 != s16).sum())
    print(f"  seed {seed}: torch.equal = {torch.equal(n16, s16)} ({n_diff:,d}/{n16.numel():,d} differ, "
          f"max {(n16 - s16).abs().max().item():.2e}); naive vs fp32 max {dn.max().item():.2e} mean {dn.mean().item():.2e}; "
          f"sdpa vs fp32 max {ds.max().item():.2e} mean {ds.mean().item():.2e}; "
          f"ratio naive/sdpa: max {dn.max().item() / ds.max().item():.2f}, mean {dn.mean().item() / ds.mean().item():.2f}")
