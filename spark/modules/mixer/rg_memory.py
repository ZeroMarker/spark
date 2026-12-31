"""Causal base-B memory pyramid shared by parallel training and chunked decoding."""

import torch
import torch.nn.functional as F
from torch import nn

from spark.config import SparkConfig
from spark.core.cache import KV, MemoryCache
from spark.core.norm import RMSNorm
from spark.core.registry import MIXER_REGISTRY
from spark.modules.mixer.gqa import GQAAttention


def _append(a: KV, b: KV) -> KV:
    return torch.cat((a[0], b[0]), 2), torch.cat((a[1], b[1]), 2)


def _tail(pair: KV, start: int) -> KV:
    # A view would pin the entire prefill storage.
    return pair[0][:, :, start:].clone(), pair[1][:, :, start:].clone()


@MIXER_REGISTRY.register("gqa_sliding_window")
class SlidingWindowAttention(GQAAttention):
    def __init__(self, config: SparkConfig, layer_idx: int = 0):
        super().__init__(config, layer_idx)
        self.window = config.rg_window_size

    def _memory(self, q, raw, positions, total, cache, save):
        start = total - raw[0].size(2)
        distance = positions[:, None] - torch.arange(start, total, device=q.device)
        mask = (distance >= 0) & (distance < self.window)
        if save:
            save.levels.append(_tail(raw, -self.window))
        return raw, mask

    def forward(
        self, x, cos, sin, attn_mask=None, kv_cache: MemoryCache | None = None, use_cache=False
    ):
        if attn_mask is not None:
            raise ValueError("Window and RG mixers require one unpacked sequence per row")
        q, k, v = self._project(x, cos, sin)
        past = kv_cache.length if kv_cache else 0
        total = past + x.size(1)
        positions = torch.arange(past, total, device=x.device)
        raw = _append(kv_cache.levels[0], (k, v)) if kv_cache else (k, v)
        save = MemoryCache(total, [], []) if use_cache else None
        (keys, values), mask = self._memory(q, raw, positions, total, kv_cache, save)
        out = F.scaled_dot_product_attention(
            q, keys, values, attn_mask=mask, enable_gqa=self.n_heads != self.n_kv_heads
        )
        return self.o_proj(out.transpose(1, 2).reshape_as(x)), save


@MIXER_REGISTRY.register("rg_memory")
class RGMemoryAttention(SlidingWindowAttention):
    unfold = False

    def __init__(self, config: SparkConfig, layer_idx: int = 0):
        super().__init__(config, layer_idx)
        self.block = config.rg_block_size
        self.router = nn.Sequential(
            RMSNorm(self.head_dim, config.norm_eps), nn.Linear(self.head_dim, 1, bias=False)
        )

    def _pool(self, children: KV) -> KV:
        k, v = (t.unflatten(2, (-1, self.block)) for t in children)
        weights = self.router(k).softmax(3)
        return (weights * k).sum(3), (weights * v).sum(3)

    def _memory(self, q, raw, positions, total, cache, save):
        # Each level is a base-B digit of the expired prefix. Only complete
        # sibling groups move up; up to B-1 extra raw tokens wait at the boundary.
        b = self.block
        expired = (positions + 1 - self.window).clamp_min(0)[:, None]
        old = max(0, total - self.window)
        start = total - raw[0].size(2)
        indices = torch.arange(start, total, device=q.device)
        local = (indices <= positions[:, None]) & (indices >= expired // b * b)
        count = old // b - start // b
        if save:
            save.levels.append(_tail(raw, count * b))
        if old < b:
            return raw, local

        nodes, masks, children = [], [], []
        pair = raw
        width = b
        while width <= old:
            level = len(nodes) + 1
            previous = cache is not None and level < len(cache.levels)
            group = pair[0][:, :, : count * b], pair[1][:, :, : count * b]
            if count:
                pair = self._pool(group)
                if previous:
                    pair = _append(cache.levels[level], pair)
            else:
                pair = cache.levels[level]
            end = old // width
            first = end - pair[0].size(2)
            ids = torch.arange(first, end, device=q.device)
            complete = expired // width
            masks.append((ids < complete) & (ids >= complete // b * b))
            nodes.append(pair)
            consumed = end // b * b - first
            if save:
                save.levels.append(_tail(pair, consumed))
            if self.unfold:
                if previous:
                    group = _append(cache.children[level - 1], group)
                children.append(group)
                if save:
                    save.children.append(_tail(group, consumed * b))
            count = consumed // b
            width *= b

        remote = torch.cat(masks, 1)
        pairs = [raw, *nodes]
        if self.unfold:
            # Rank coarse nodes jointly across heads. Stable order also resolves
            # ties consistently when chunked decoding omits expired nodes.
            keys = torch.cat([k for k, _ in nodes], 2)
            scores = q.detach().mean(1) @ keys.detach().mean(1).transpose(1, 2)
            order = scores.masked_fill(~remote, -torch.inf).argsort(
                dim=-1, descending=True, stable=True
            )
            chosen = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, order[..., :2], True)
            chosen = chosen & remote
            mask = torch.cat(
                (
                    local.expand(q.size(0), -1, -1),
                    remote & ~chosen,
                    chosen.repeat_interleave(b, -1),
                ),
                -1,
            )[:, None]
            pairs.extend(children)
        else:
            mask = torch.cat((local, remote), 1)
        return (torch.cat([k for k, _ in pairs], 2), torch.cat([v for _, v in pairs], 2)), mask


@MIXER_REGISTRY.register("rg_memory_unfold")
class RGMemoryUnfoldAttention(RGMemoryAttention):
    unfold = True
