from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from spark.config import SparkConfig
from spark.core.norm import RMSNorm
from spark.core.registry import RESIDUAL_REGISTRY


@RESIDUAL_REGISTRY.register("block_attnres")
class BlockAttnRes(nn.Module):
    """Depth-wise Attention Residual (AttnRes) over historical block or iteration states.

    When ``history`` is provided, computes softmax attention weights over
    ``[*history, current]`` using a learned pseudo-query vector ``w_l`` and
    RMSNorm-normalized keys, then returns the depth-wise weighted mixture.
    When ``history`` is empty or ``None``, falls back to standard additive residual.
    """

    def __init__(self, config: SparkConfig) -> None:
        super().__init__()
        self.config = config
        self.scale = 1.0 / math.sqrt(config.d_model)
        self.key_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        # Zero-initialized pseudo-query starts with smooth depth weights;
        # learnable current_bias keeps the main residual stream dominant at init
        # so shallow unrolled stacks are not diluted by uniform averaging.
        self.query = nn.Parameter(torch.zeros(config.d_model))
        self.current_bias = nn.Parameter(torch.tensor(float(config.attnres_current_bias)))

    def aggregate(
        self,
        current: torch.Tensor,
        history: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Aggregate ``current`` with ``history`` states via depth-wise attention.

        Returns:
            (mixed_state, attn_weights) where ``attn_weights`` has shape
            ``[num_sources, batch, seq_len]`` or ``None`` if ``history`` is empty.
        """
        if not history:
            return current, None

        candidates = torch.stack([*history, current], dim=0)  # [N, B, T, D]
        keys = self.key_norm(candidates)
        logits = torch.einsum("d,nbtd->nbt", self.query.to(keys.dtype), keys) * self.scale
        hist_zeros = torch.zeros(
            candidates.size(0) - 1, device=logits.device, dtype=logits.dtype
        )
        bias = torch.cat([hist_zeros, self.current_bias.to(logits.dtype).view(1)], dim=0)
        logits = logits + bias[:, None, None]
        weights = F.softmax(logits.float(), dim=0).to(candidates.dtype)
        mixed = torch.einsum("nbt,nbtd->btd", weights, candidates)
        return mixed, weights

    def forward(
        self,
        residual: torch.Tensor,
        sublayer_out: torch.Tensor,
        history: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        current = residual + sublayer_out
        mixed, _ = self.aggregate(current, history=history)
        return mixed
