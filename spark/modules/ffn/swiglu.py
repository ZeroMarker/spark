from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from spark.config import SparkConfig
from spark.core.registry import FFN_REGISTRY


@FFN_REGISTRY.register("swiglu")
class SwiGLU(nn.Module):
    """SwiGLU FFN with fused gate+up projection for reduced kernel launches."""

    def __init__(self, config: SparkConfig, layer_idx: int = 0) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.d_model = config.d_model
        self.d_ff = config.d_ff
        self.gate_up_proj = nn.Linear(self.d_model, 2 * self.d_ff, bias=False)
        self.down_proj = nn.Linear(self.d_ff, self.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)
