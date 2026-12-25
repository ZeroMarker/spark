from __future__ import annotations

import torch
from torch import nn

from spark.config import SparkConfig
from spark.core.registry import RESIDUAL_REGISTRY


@RESIDUAL_REGISTRY.register("standard")
class StandardResidual(nn.Module):
    """Standard Pre-Norm additive residual connection: x + sublayer_out."""

    def __init__(self, config: SparkConfig) -> None:
        super().__init__()
        self.config = config

    def forward(
        self,
        residual: torch.Tensor,
        sublayer_out: torch.Tensor,
        history: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        return residual + sublayer_out
