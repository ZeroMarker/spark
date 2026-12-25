from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from spark.config import SparkConfig
from spark.core.norm import RMSNorm
from spark.core.registry import (
    FFN_REGISTRY,
    MIXER_REGISTRY,
    RECURRENCE_REGISTRY,
    RESIDUAL_REGISTRY,
)


class TransformerBlock(nn.Module):
    """Pre-RMSNorm Transformer block assembled dynamically from Spark's plugin registries."""

    def __init__(self, config: SparkConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.attn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.mixer = MIXER_REGISTRY.get(config.mixer_type)(config, layer_idx=layer_idx)
        self.attn_residual = RESIDUAL_REGISTRY.get(config.residual_type)(config)

        self.ffn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.ffn = FFN_REGISTRY.get(config.ffn_type)(config, layer_idx=layer_idx)
        self.ffn_residual = RESIDUAL_REGISTRY.get(config.residual_type)(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Any = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        attn_out, new_cache = self.mixer(
            self.attn_norm(x),
            cos=cos,
            sin=sin,
            attn_mask=attn_mask,
            kv_cache=kv_cache,
            use_cache=use_cache,
        )
        x = self.attn_residual(x, attn_out)
        ffn_out = self.ffn(self.ffn_norm(x))
        x = self.ffn_residual(x, ffn_out)
        return x, new_cache


@RECURRENCE_REGISTRY.register("unrolled")
class UnrolledStack(nn.Module):
    """Standard stack of N independent TransformerBlock layers."""

    def __init__(self, config: SparkConfig) -> None:
        super().__init__()
        self.use_grad_checkpoint = config.use_grad_checkpoint
        self.layers = nn.ModuleList(
            [TransformerBlock(config, layer_idx=i) for i in range(config.n_layers)]
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Any = None,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]] | None]:
        new_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = [] if use_cache else None

        for i, layer in enumerate(self.layers):
            layer_cache = kv_caches[i] if kv_caches is not None else None
            if self.use_grad_checkpoint and self.training and not use_cache:
                x, _ = checkpoint(
                    layer,
                    x,
                    cos,
                    sin,
                    attn_mask,
                    None,
                    False,
                    use_reentrant=False,
                )
            else:
                x, updated_cache = layer(
                    x,
                    cos=cos,
                    sin=sin,
                    attn_mask=attn_mask,
                    kv_cache=layer_cache,
                    use_cache=use_cache,
                )
                if new_caches is not None and updated_cache is not None:
                    new_caches.append(updated_cache)

        return x, new_caches
