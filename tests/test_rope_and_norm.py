import torch

from spark.core.norm import RMSNorm
from spark.core.rope import RotaryEmbedding, apply_rotary_emb


def test_rmsnorm_fp32_and_bf16_precision() -> None:
    torch.manual_seed(42)
    norm = RMSNorm(dim=64, eps=1e-6)
    x = torch.randn(2, 16, 64, dtype=torch.float32) * 10.0
    ref = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * norm.weight
    out = norm(x)
    assert torch.allclose(out, ref, atol=1e-6, rtol=1e-5)

    # bf16 input must stay bf16 and not overflow/NaN
    x_bf16 = x.to(torch.bfloat16)
    norm_bf16 = norm.to(torch.bfloat16)
    out_bf16 = norm_bf16(x_bf16)
    assert out_bf16.dtype == torch.bfloat16
    assert torch.isfinite(out_bf16).all()


def test_rope_norm_preservation_and_relative_invariance() -> None:
    torch.manual_seed(7)
    rope = RotaryEmbedding(head_dim=32, max_seq_len=128, theta=100_000.0)
    q = torch.randn(1, 4, 16, 32)
    k = torch.randn(1, 2, 16, 32)
    pos = torch.arange(16).unsqueeze(0)

    cos, sin = rope(pos)
    assert cos.dtype == torch.float32 and sin.dtype == torch.float32
    q_rot, k_rot = apply_rotary_emb(q, k, cos, sin)

    # Orthogonal rotation preserves L2 norm
    assert torch.allclose(q.norm(dim=-1), q_rot.norm(dim=-1), atol=1e-5)
    assert torch.allclose(k.norm(dim=-1), k_rot.norm(dim=-1), atol=1e-5)

    # Shifting both positions by +delta preserves inner product <R(m)q, R(n)k>
    cos_shift, sin_shift = rope(pos + 37)
    q_s, k_s = apply_rotary_emb(q, k, cos_shift, sin_shift)
    dot_orig = torch.einsum("bhtd,bhsd->bhts", q_rot[:, :2], k_rot)
    dot_shift = torch.einsum("bhtd,bhsd->bhts", q_s[:, :2], k_s)
    assert torch.allclose(dot_orig, dot_shift, atol=1e-5)
