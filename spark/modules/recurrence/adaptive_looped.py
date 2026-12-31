from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from spark.config import SparkConfig
from spark.core.cache import LayerCache
from spark.core.norm import RMSNorm
from spark.core.registry import RECURRENCE_REGISTRY
from spark.modules.recurrence.unrolled import TransformerBlock
from spark.modules.residual.attnres import BlockAttnRes


@RECURRENCE_REGISTRY.register("adaptive_looped")
class AdaptiveLoopedStack(nn.Module):
    """Recurrent-depth Transformer combining token-level Adaptive Halting (PonderNet)
    with Cross-Iteration Attention Residuals (AttnRes).

    Topology:
        Prelude (independent layers)
          -> Shared Recurrent Core x up to K iterations:
               - per-iteration step embedding
               - cross-iteration AttnRes over [h_0, h_1, ..., h_{s-1}, h_tilde_s]
               - token-wise halting gate producing a differentiable halting distribution p_s
          -> Expected state sum_s p_s * h_s
          -> Coda (independent layers)

    The halting distribution is regularized toward a geometric prior via KL divergence,
    exposed on ``self.last_aux_loss`` so ``SparkModel`` can fold it into the training loss
    without changing the forward return signature.
    """

    def __init__(self, config: SparkConfig) -> None:
        super().__init__()
        self.config = config
        self.use_grad_checkpoint = config.use_grad_checkpoint
        self.loop_steps = config.loop_steps
        self.use_cross_iter_attnres = config.residual_type == "block_attnres"

        layer_idx = 0
        self.prelude = nn.ModuleList()
        for _ in range(config.prelude_layers):
            self.prelude.append(TransformerBlock(config, layer_idx=layer_idx))
            layer_idx += 1

        self.core = nn.ModuleList()
        for _ in range(config.core_layers):
            self.core.append(TransformerBlock(config, layer_idx=layer_idx))
            layer_idx += 1

        self.coda = nn.ModuleList()
        for _ in range(config.coda_layers):
            self.coda.append(TransformerBlock(config, layer_idx=layer_idx))
            layer_idx += 1

        # Zero-initialized per-iteration embedding so step 1 starts identically to unshifted core.
        self.step_embed = nn.Parameter(torch.zeros(config.loop_steps, config.d_model))

        # Cross-iteration depth attention aggregators (one per recurrent step).
        self.iter_attnres: nn.ModuleList | None = (
            nn.ModuleList([BlockAttnRes(config) for _ in range(config.loop_steps)])
            if self.use_cross_iter_attnres
            else None
        )

        # Token-level halting gate: maps normalized state to conditional halt probability lambda_s.
        self.halt_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.halt_proj = nn.Linear(config.d_model, 1, bias=True)

        # Precompute truncated geometric prior over {1, ..., K} for PonderNet KL regularization.
        prior = self._build_geometric_prior(config.loop_steps, config.halt_prior_p)
        self.register_buffer("halt_prior", prior, persistent=False)

        # Update in place during warmup so torch.compile can reuse the graph.
        self.register_buffer(
            "step_cost_weight", torch.tensor(float(config.halt_step_cost_weight)), persistent=False
        )

        # Latest diagnostic tensors (non-persistent runtime state).
        self.last_aux_loss: torch.Tensor | None = None
        self.last_metrics: dict[str, torch.Tensor] = {}

    @staticmethod
    def _build_geometric_prior(loop_steps: int, prior_p: float) -> torch.Tensor:
        p = float(prior_p)
        probs = []
        remaining = 1.0
        for s in range(loop_steps):
            if s == loop_steps - 1:
                probs.append(remaining)
            else:
                prob_s = remaining * p
                probs.append(prob_s)
                remaining -= prob_s
        return torch.tensor(probs, dtype=torch.float32)

    def _run_block(
        self,
        block: TransformerBlock,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Any,
        layer_cache: LayerCache | None,
        use_cache: bool,
    ) -> tuple[torch.Tensor, LayerCache | None]:
        if self.use_grad_checkpoint and self.training and not use_cache:
            return checkpoint(
                block,
                x,
                cos,
                sin,
                attn_mask,
                None,
                False,
                use_reentrant=False,
            )
        return block(
            x,
            cos=cos,
            sin=sin,
            attn_mask=attn_mask,
            kv_cache=layer_cache,
            use_cache=use_cache,
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Any = None,
        kv_caches: list[LayerCache] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, list[LayerCache] | None]:
        new_caches: list[LayerCache] | None = [] if use_cache else None
        cache_idx = 0

        # 1. Prelude
        for block in self.prelude:
            layer_cache = kv_caches[cache_idx] if kv_caches is not None else None
            x, updated_cache = self._run_block(
                block, x, cos, sin, attn_mask, layer_cache, use_cache
            )
            cache_idx += 1
            if new_caches is not None and updated_cache is not None:
                new_caches.append(updated_cache)

        # 2. Adaptive Recurrent Core + Cross-Iteration AttnRes
        bsz, seq_len, _ = x.shape
        device, dtype = x.device, x.dtype

        iter_history: list[torch.Tensor] = [x]
        remaining = torch.ones((bsz, seq_len, 1), device=device, dtype=torch.float32)
        weighted_out = torch.zeros_like(x)
        halt_probs_list: list[torch.Tensor] = []
        last_attn_weights: torch.Tensor | None = None

        allow_early_exit = (
            self.config.halt_early_exit and (not self.training) and (not use_cache)
        )

        for step in range(self.loop_steps):
            h = x + self.step_embed[step].to(dtype)
            for block in self.core:
                layer_cache = kv_caches[cache_idx] if kv_caches is not None else None
                h, updated_cache = self._run_block(
                    block, h, cos, sin, attn_mask, layer_cache, use_cache
                )
                cache_idx += 1
                if new_caches is not None and updated_cache is not None:
                    new_caches.append(updated_cache)

            if self.iter_attnres is not None:
                h, last_attn_weights = self.iter_attnres[step].aggregate(h, history=iter_history)

            x = h
            iter_history.append(x)

            is_last = step == self.loop_steps - 1
            if is_last:
                p_step = remaining
                remaining = torch.zeros_like(remaining)
            else:
                halt_logit = self.halt_proj(self.halt_norm(x)).float()
                lam = torch.sigmoid(halt_logit)
                p_step = remaining * lam
                remaining = remaining * (1.0 - lam)

            halt_probs_list.append(p_step.squeeze(-1))
            weighted_out = weighted_out + p_step.to(dtype) * x

            # Exit once every token has accumulated >= halt_threshold probability mass.
            if (
                allow_early_exit
                and not is_last
                and bool((1.0 - remaining >= self.config.halt_threshold).all().item())
            ):
                weighted_out = weighted_out + remaining.to(dtype) * x
                halt_probs_list[-1] = halt_probs_list[-1] + remaining.squeeze(-1)
                break

        # Compute PonderNet KL(p || geometric_prior) auxiliary loss and diagnostics.
        halt_probs = torch.stack(halt_probs_list, dim=-1)  # [B, T, S_executed]
        steps_executed = halt_probs.size(-1)
        prior = self.halt_prior[:steps_executed].to(device=device, dtype=torch.float32)
        prior = prior / prior.sum().clamp_min(1e-8)

        eps = 1e-8
        kl = (halt_probs * ((halt_probs + eps).log() - (prior + eps).log())).sum(dim=-1).mean()

        step_indices = torch.arange(1, steps_executed + 1, device=device, dtype=torch.float32)
        expected_steps = (halt_probs * step_indices).sum(dim=-1)  # [B, T]
        mean_steps = expected_steps.mean()

        aux_loss: torch.Tensor | None = None
        if self.config.halt_ponder_weight > 0.0:
            aux_loss = self.config.halt_ponder_weight * kl
        if self.config.halt_step_cost_weight > 0.0:
            step_term = self.step_cost_weight * mean_steps
            aux_loss = step_term if aux_loss is None else aux_loss + step_term
        self.last_aux_loss = aux_loss

        self.last_metrics = {
            "expected_steps": expected_steps.detach(),
            "halt_probs": halt_probs.detach(),
            "ponder_kl": kl.detach(),
        }
        if last_attn_weights is not None:
            self.last_metrics["last_iter_attn_weights"] = last_attn_weights.detach()

        x = weighted_out

        # 3. Coda
        for block in self.coda:
            layer_cache = kv_caches[cache_idx] if kv_caches is not None else None
            x, updated_cache = self._run_block(
                block, x, cos, sin, attn_mask, layer_cache, use_cache
            )
            cache_idx += 1
            if new_caches is not None and updated_cache is not None:
                new_caches.append(updated_cache)

        return x, new_caches
