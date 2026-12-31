"""Mixed Euclidean and Poincaré residuals in origin tangent coordinates."""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from spark.config import SparkConfig
from spark.core.registry import RESIDUAL_REGISTRY

_RADIUS = 1.0 - 1e-3


def _norm(x: Tensor) -> Tensor:
    return torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(1e-8)


def _exp(x: Tensor) -> Tensor:
    radius = _norm(x)
    return x * (radius.tanh().clamp_max(_RADIUS) / radius)


def _mobius(u: Tensor, v: Tensor) -> Tensor:
    # Algebraically equivalent to Möbius addition, avoiding cancellation
    # in 1 + 2<u,v> + ||u||²||v||² near opposite boundary points.
    delta = u + v
    dist2 = delta.square().sum(-1, keepdim=True)
    a = 1 - u.square().sum(-1, keepdim=True)
    b = 1 - v.square().sum(-1, keepdim=True)
    return (dist2 * u + a * delta) / (dist2 + a * b)


@RESIDUAL_REGISTRY.register("hyperbolic_mix")
class HyperbolicResidual(nn.Module):
    """Use unit ball coordinates scaled by sqrt(c) for the second half."""

    def __init__(self, config: SparkConfig) -> None:
        super().__init__()
        c = config.hyperbolic_c
        self.gamma = nn.Parameter(torch.tensor(c + math.log(-math.expm1(-c))))

    def forward(self, residual: Tensor, sublayer_out: Tensor, history=None) -> Tensor:
        x, h = residual.chunk(2, dim=-1)
        dx, dh = sublayer_out.chunk(2, dim=-1)
        scale = F.softplus(self.gamma.float()).clamp_min(1e-12).sqrt()
        z = _mobius(_exp(h.float() * scale), _exp(dh.float() * scale))
        radius = _norm(z)
        tangent = z * (radius.clamp_max(_RADIUS).atanh() / radius) / scale
        return torch.cat((x + dx, tangent.to(residual.dtype)), dim=-1)


@RESIDUAL_REGISTRY.register("euclidean_tanh")
class EuclideanTanhResidual(nn.Module):
    """Keep the same split and gate the second update without curvature."""

    def __init__(self, config: SparkConfig) -> None:
        super().__init__()

    def forward(self, residual: Tensor, sublayer_out: Tensor, history=None) -> Tensor:
        dx, dh = sublayer_out.chunk(2, dim=-1)
        return residual + torch.cat((dx, dh.tanh()), dim=-1)
