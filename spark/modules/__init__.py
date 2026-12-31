"""Register all built-in Spark architecture modules across the 4 orthogonal axes."""

from spark.modules.ffn.moe import SparseExperts
from spark.modules.ffn.swiglu import SwiGLU
from spark.modules.mixer.gqa import GQAAttention
from spark.modules.mixer.mla import LatentAttention
from spark.modules.recurrence.adaptive_looped import AdaptiveLoopedStack
from spark.modules.recurrence.unrolled import LoopedStack, TransformerBlock, UnrolledStack
from spark.modules.residual.attnres import BlockAttnRes
from spark.modules.residual.standard import StandardResidual

__all__ = [
    "AdaptiveLoopedStack",
    "BlockAttnRes",
    "GQAAttention",
    "LatentAttention",
    "LoopedStack",
    "SparseExperts",
    "StandardResidual",
    "SwiGLU",
    "TransformerBlock",
    "UnrolledStack",
]
