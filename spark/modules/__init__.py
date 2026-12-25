"""Register all built-in Spark architecture modules across the 4 orthogonal axes."""

from spark.modules.ffn.swiglu import SwiGLU
from spark.modules.mixer.gqa import GQAAttention
from spark.modules.recurrence.unrolled import TransformerBlock, UnrolledStack
from spark.modules.residual.standard import StandardResidual

__all__ = [
    "GQAAttention",
    "StandardResidual",
    "SwiGLU",
    "TransformerBlock",
    "UnrolledStack",
]
