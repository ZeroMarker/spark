from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from spark.config import SparkConfig
from spark.core.cache import LayerCache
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
        kv_cache: LayerCache | None = None,
        use_cache: bool = False,
        history: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, LayerCache | None]:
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
        self.use_aux = config.ffn_type == "deepseek_moe" and config.moe_balance_mode == "aux_loss"
        self.aux_weight = config.moe_aux_weight
        self.last_aux_loss = None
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
        kv_caches: list[LayerCache] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, list[LayerCache] | None]:
        new_caches: list[LayerCache] | None = [] if use_cache else None
        block_history: list[torch.Tensor] | None = [x] if self.use_block_history else None

        aux_losses = []
        self.last_aux_loss = None
        order = getattr(self, "execution_order", range(len(self.layers)))
        loop = isinstance(self, LoopedStack)
        if (
            loop
            and self.exit_threshold is not None
            and (
                self.training
                or use_cache
                or kv_caches is not None
                or x.size(0) != 1
                or x.size(1) < self.exit_prefix
                or attn_mask is not None
            )
        ):
            raise ValueError("Early exit requires one uncached causal evaluation window")
        previous = x
        skip_until = 0
        for i, index in enumerate(order):
            if i < skip_until:
                continue
            if loop and index == self.core_start:
                step = (i - self.core_start) // self.core_size
                if step == 0:
                    anchor = x
                if self.exit_threshold is not None and step == self.steps - 1:
                    self.exit_score = torch.nn.functional.cosine_similarity(
                        previous[:, : self.exit_prefix].float(),
                        x[:, : self.exit_prefix].float(),
                        dim=-1,
                    ).mean()
                    if self.exit_scorer is not None:
                        self.exit_score = self.exit_scorer(
                            previous[:, : self.exit_prefix], x[:, : self.exit_prefix]
                        )
                    self.exited = bool(self.exit_score >= self.exit_threshold)
                    if self.exited:
                        skip_until = i + self.core_size
                        continue
                previous = x
                if step and self.anchor_weight:
                    x = torch.lerp(x, anchor, self.anchor_weight)
                if self.step_vectors is not None:
                    x = x + self.step_vectors[step]
            layer = self.layers[index]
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

            if self.use_aux and layer.ffn.last_aux_loss is not None:
                aux_losses.append(layer.ffn.last_aux_loss)
            if block_history is not None and (i + 1) % self.block_size == 0:
                block_history.append(x)

        if aux_losses:
            self.last_aux_loss = self.aux_weight * torch.stack(aux_losses).sum()
        return x, new_caches


@RECURRENCE_REGISTRY.register("looped")
class LoopedStack(UnrolledStack):
    """Reuse physical blocks, keeping one cache per execution position."""

    def __init__(self, config: SparkConfig) -> None:
        p, c, tail = config.prelude_layers, config.core_layers, config.coda_layers
        if min(p, tail) < 0 or c < 1:
            raise ValueError("Invalid loop layout")
        super().__init__(replace(config, n_layers=p + c + tail))
        if not 0 <= config.loop_anchor <= 1:
            raise ValueError("Invalid anchor weight")
        self.core_start = p
        self.core_size = c
        self.steps = config.loop_steps
        self.anchor_weight = config.loop_anchor
        self.step_vectors = (
            nn.Parameter(torch.zeros(config.loop_steps, config.d_model))
            if config.loop_step_embedding
            else None
        )
        self.exit_scorer = None
        self.exit_threshold = None
        self.exit_prefix = 64
        self.execution_order = (
            list(range(p))
            + list(range(p, p + c)) * config.loop_steps
            + list(range(p + c, p + c + tail))
        )
