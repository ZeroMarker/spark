from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from spark.config import SparkConfig
from spark.core.norm import RMSNorm
from spark.core.registry import MIXER_REGISTRY
from spark.core.rope import apply_rotary_emb


@MIXER_REGISTRY.register("gqa")
class GQAAttention(nn.Module):
    """Modern Grouped-Query Attention with QK-Norm (pre-RoPE), FlexAttention/SDPA, and KV Cache."""

    def __init__(self, config: SparkConfig, layer_idx: int = 0) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.use_qk_norm = config.use_qk_norm
        self.attn_backend = config.attn_backend

        self.q_proj = nn.Linear(self.d_model, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, self.d_model, bias=False)

        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=config.norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=config.norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

    def _project(self, x, cos, sin):
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # QK-Norm strictly BEFORE RoPE (preserves rotational orthogonality)
        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q, k = apply_rotary_emb(q, k, cos, sin)
        return q, k, v

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Any = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        bsz, seq_len, _ = x.shape

        q, k, v = self._project(x, cos, sin)

        if kv_cache is not None:
            past_k, past_v = kv_cache
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)

        new_cache = (k, v) if use_cache else None
        enable_gqa = self.n_kv_heads != self.n_heads

        if kv_cache is not None and seq_len > 1 and attn_mask is None:
            prefix = kv_cache[0].size(2)
            queries = torch.arange(seq_len, device=x.device) + prefix
            attn_mask = torch.arange(k.size(2), device=x.device) <= queries[:, None]

        if self.attn_backend == "flex" and kv_cache is None and attn_mask is not None:
            from torch.nn.attention.flex_attention import flex_attention

            out = flex_attention(q, k, v, block_mask=attn_mask, enable_gqa=enable_gqa)
        else:
            is_causal = attn_mask is None and seq_len > 1 and kv_cache is None
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                is_causal=is_causal,
                enable_gqa=enable_gqa,
            )

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.o_proj(out), new_cache
