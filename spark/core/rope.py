from __future__ import annotations

import torch
from torch import nn


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """HuggingFace / Llama half-split rotation: [-x2, x1]."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE strictly in fp32 and cast back to original dtype.

    Args:
        q: [B, Hq, T, Dh]
        k: [B, Hkv, T, Dh]
        cos: [B, 1, T, Dh] (fp32)
        sin: [B, 1, T, Dh] (fp32)
    """
    q_dtype, k_dtype = q.dtype, k.dtype
    q_f = q.float()
    k_f = k.float()
    q_out = (q_f * cos) + (_rotate_half(q_f) * sin)
    k_out = (k_f * cos) + (_rotate_half(k_f) * sin)
    return q_out.to(q_dtype), k_out.to(k_dtype)


class RotaryEmbedding(nn.Module):
    """Precomputed fp32 RoPE cache supporting arbitrary per-token position_ids (for Packing)."""

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 100_000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even, got {head_dim}")
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta

        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)  # [T, Dh/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, Dh] for HF half-split
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Lookup fp32 cos/sin for position_ids of shape [B, T].

        Returns:
            cos, sin each of shape [B, 1, T, Dh] in fp32.
        """
        cos = self.cos_cached[position_ids].unsqueeze(1)
        sin = self.sin_cached[position_ids].unsqueeze(1)
        return cos, sin
