from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

import spark.modules  # noqa: F401  # Ensure built-in plugins are registered
from spark.config import SparkConfig
from spark.core.cache import LayerCache, MemoryCache
from spark.core.norm import RMSNorm
from spark.core.registry import RECURRENCE_REGISTRY
from spark.core.rope import RotaryEmbedding
from spark.data.packing import build_flex_doc_mask, build_sdpa_doc_mask


class SparkModel(nn.Module):
    """Spark Decoder-Only Causal Language Model with 4-axis pluggable architecture."""

    def __init__(self, config: SparkConfig) -> None:
        super().__init__()
        self.config = config

        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)
        self.rope = RotaryEmbedding(
            head_dim=config.mla_rope_dim if config.mixer_type == "mla" else config.head_dim,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
        )
        self.backbone = RECURRENCE_REGISTRY.get(config.recurrence_type)(config)
        self.final_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self._init_weights()

    def _init_weights(self) -> None:
        std = self.config.init_std
        resid_std = std / math.sqrt(2.0 * self.config.effective_layers)

        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                target_std = (
                    resid_std if (name.endswith(("o_proj", "down_proj"))) else std
                )
                nn.init.normal_(module.weight, mean=0.0, std=target_std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)

    def num_parameters(self, non_embedding: bool = False) -> int:
        # Deduplicate tied nn.Parameter objects via id(p) (works on meta tensors too)
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            pid = id(p)
            if pid not in seen:
                seen.add(pid)
                total += p.numel()
        if non_embedding:
            total -= self.embed_tokens.weight.numel()
            if not self.config.tie_word_embeddings:
                total -= self.lm_head.weight.numel()
        return total

    def _compute_loss(
        self, hidden: torch.Tensor, targets: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        if self.config.use_fused_ce:
            from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss

            loss_fn = LigerFusedLinearCrossEntropyLoss(ignore_index=-100)
            loss = loss_fn(
                self.lm_head.weight,
                hidden.reshape(-1, hidden.size(-1)),
                targets.reshape(-1),
            )
            return None, loss
        logits = self.lm_head(hidden)
        loss = F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            ignore_index=-100,
        )
        return logits, loss

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
        attn_mask: Any = None,
        targets: torch.Tensor | None = None,
        kv_caches: list[LayerCache] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, list[LayerCache] | None]:
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        if position_ids is None:
            past_len = 0
            if kv_caches:
                first = kv_caches[0]
                past_len = first.length if isinstance(first, MemoryCache) else first[0].size(2)
            position_ids = (
                torch.arange(past_len, past_len + seq_len, device=device, dtype=torch.int64)
                .unsqueeze(0)
                .expand(bsz, -1)
            )

        if attn_mask is None and doc_ids is not None:
            if self.config.attn_backend == "flex":
                attn_mask = build_flex_doc_mask(doc_ids)
            else:
                attn_mask = build_sdpa_doc_mask(doc_ids)

        cos, sin = self.rope(position_ids)
        x = self.embed_tokens(input_ids)
        x, new_caches = self.backbone(
            x,
            cos=cos,
            sin=sin,
            attn_mask=attn_mask,
            kv_caches=kv_caches,
            use_cache=use_cache,
        )
        x = self.final_norm(x)

        if targets is not None:
            logits, loss = self._compute_loss(x, targets)
            aux_loss = getattr(self.backbone, "last_aux_loss", None)
            if aux_loss is not None:
                loss = loss + aux_loss
            return logits, loss, new_caches

        logits = self.lm_head(x)
        return logits, None, new_caches
