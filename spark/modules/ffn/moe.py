"""Reference sparse routing with no dropped tokens."""

from dataclasses import replace

import torch
from torch import nn

from spark.core.registry import FFN_REGISTRY
from spark.modules.ffn.swiglu import SwiGLU


@FFN_REGISTRY.register("deepseek_moe")
class SparseExperts(nn.Module):
    def __init__(self, config, layer_idx=0):
        super().__init__()
        self.k = config.moe_top_k
        n = config.moe_num_routed
        if (
            not 1 <= self.k <= n
            or config.moe_num_shared != 1
            or config.moe_balance_mode not in ("aux_loss_free", "aux_loss")
        ):
            raise ValueError("Expected valid top-k, one shared expert and a supported balance mode")
        self.use_aux = config.moe_balance_mode == "aux_loss"
        self.last_aux_loss = None
        self.rate = config.moe_bias_lr
        self.router = nn.Linear(config.d_model, n, bias=False)
        self.register_buffer("bias", torch.zeros(n))
        self.register_buffer("counts", torch.zeros(n, dtype=torch.long), persistent=False)
        expert = replace(config, d_ff=config.moe_expert_d_ff)
        self.shared = SwiGLU(expert)
        self.experts = nn.ModuleList(SwiGLU(expert) for _ in range(n))

    @torch.no_grad()
    def balance(self):
        count = self.counts.float()
        if not self.use_aux:
            self.bias.add_((count.mean() - count).sign(), alpha=self.rate)
        self.counts.zero_()

    def forward(self, x):
        flat = x.flatten(0, 1)
        logits = self.router(flat).float()
        ids = (logits + self.bias).topk(self.k, dim=-1).indices
        weights = logits.gather(1, ids).softmax(-1).flatten()
        order = ids.flatten().argsort()
        counts = torch.zeros_like(self.counts).scatter_add_(
            0, ids.flatten(), torch.ones_like(order)
        )
        self.last_aux_loss = None
        if self.training and torch.is_grad_enabled():
            if self.use_aux:
                # Normalize assignment fractions over all top-k slots, including repeats across tokens.
                fraction = counts.float() / ids.numel()
                self.last_aux_loss = counts.numel() * (fraction * logits.softmax(-1).mean(0)).sum()

            self.counts.add_(counts)
        rows = order // self.k
        chunks = flat.index_select(0, rows).split(counts.tolist())
        routed = torch.cat(
            [expert(chunk) for expert, chunk in zip(self.experts, chunks, strict=True)]
        )
        routed = routed * weights[order, None].to(routed.dtype)
        return self.shared(flat).index_add(0, rows, routed).view_as(x)
