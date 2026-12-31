"""Per-layer decoding state. A level contains K/V in [batch, heads, nodes, dim]."""

from typing import NamedTuple

from torch import Tensor

KV = tuple[Tensor, Tensor]


class MemoryCache(NamedTuple):
    length: int
    levels: list[KV]
    children: list[KV]

    @property
    def slots(self) -> int:
        return sum(k.size(2) for k, _ in self.levels + self.children)


LayerCache = KV | MemoryCache
