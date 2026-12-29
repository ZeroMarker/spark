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
        history: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        attn_out, new_cache = self.mixer(
            self.attn_norm(x),
            cos=cos,
            sin=sin,
            attn_mask=attn_mask,
            kv_cache=kv_cache,
            use_cache=use_cache,
        )
        x = self.attn_residual(x, attn_out, history=history)
        ffn_out = self.ffn(self.ffn_norm(x))
        x = self.ffn_residual(x, ffn_out, history=history)
        return x, new_cache


@RECURRENCE_REGISTRY.register("unrolled")
class UnrolledStack(nn.Module):
    """Standard stack of N independent TransformerBlock layers.

    When ``config.residual_type == "block_attnres"``, maintains a history of completed
    block representations every ``config.attnres_block_size`` layers and passes it to
    each block's residual aggregators.
    """

    def __init__(self, config: SparkConfig) -> None:
        super().__init__()
        self.use_grad_checkpoint = config.use_grad_checkpoint
        self.use_block_history = config.residual_type == "block_attnres"
        self.block_size = max(1, config.attnres_block_size)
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
        block_history: list[torch.Tensor] | None = [x] if self.use_block_history else None

        for i, layer in enumerate(self.layers):
            layer_cache = kv_caches[i] if kv_caches is not None else None
            if self.use_grad_checkpoint and self.training and not use_cache:
                if block_history is not None:

                    def _ckpt_fn(
                        cur_x: torch.Tensor,
                        cur_cos: torch.Tensor,
                        cur_sin: torch.Tensor,
                        *hist: torch.Tensor,
                        _layer: TransformerBlock = layer,
                    ) -> torch.Tensor:
                        out, _ = _layer(
                            cur_x,
                            cos=cur_cos,
                            sin=cur_sin,
                            attn_mask=attn_mask,
                            kv_cache=None,
                            use_cache=False,
                            history=list(hist),
                        )
                        return out

                    x = checkpoint(
                        _ckpt_fn,
                        x,
                        cos,
                        sin,
                        *block_history,
                        use_reentrant=False,
                    )
                else:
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
                    history=block_history,
                )
                if new_caches is not None and updated_cache is not None:
                    new_caches.append(updated_cache)

            if block_history is not None and (i + 1) % self.block_size == 0:
                block_history.append(x)

        return x, new_caches
