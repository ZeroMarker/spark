"""Partial RoPE with shared compressed KV and absorbed incremental attention."""

import torch
import torch.nn.functional as F
from torch import nn

from spark.core.norm import RMSNorm
from spark.core.registry import MIXER_REGISTRY
from spark.core.rope import apply_rotary_emb


@MIXER_REGISTRY.register("mla")
class LatentAttention(nn.Module):
    def __init__(self, config, layer_idx=0):
        super().__init__()
        d, h, r = config.d_model, config.n_heads, config.mla_kv_lora_rank
        self.h, self.dim, self.pos = h, config.head_dim, config.mla_rope_dim
        self.content = self.dim - self.pos
        if self.content <= 0 or self.pos <= 0 or self.pos % 2 or config.attn_backend != "sdpa":
            raise ValueError("MLA requires SDPA and a positive even RoPE width below head_dim")
        self.q_down = nn.Linear(d, config.mla_q_lora_rank, bias=False)
        self.q_up = nn.Linear(config.mla_q_lora_rank, d, bias=False)
        self.kv_down = nn.Linear(d, r, bias=False)
        self.k_pos = nn.Linear(d, self.pos, bias=False)
        self.key = nn.Linear(r, h * self.content, bias=False)
        self.value = nn.Linear(r, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.q_norm = RMSNorm(config.mla_q_lora_rank) if config.use_qk_norm else nn.Identity()
        self.kv_norm = RMSNorm(r) if config.use_qk_norm else nn.Identity()
        self.absorb = True
        self.shared_decode = False

    def forward(self, x, cos, sin, attn_mask=None, kv_cache=None, use_cache=False):
        b, t, d = x.shape
        low = self.q_down(x)
        q = self.q_up(self.q_norm(low)).view(b, t, self.h, self.dim).transpose(1, 2)
        qc, qp = q.split([self.content, self.pos], -1)
        qp, kp = apply_rotary_emb(qp, self.k_pos(x).unsqueeze(1), cos, sin)
        z = self.kv_down(x)
        z = self.kv_norm(z).to(z.dtype).unsqueeze(1)
        if kv_cache is not None:
            z = torch.cat([kv_cache[0], z], 2)
            kp = torch.cat([kv_cache[1], kp], 2)
            if t > 1 and attn_mask is None:
                attn_mask = (
                    torch.arange(z.size(2), device=x.device)
                    <= torch.arange(z.size(2) - t, z.size(2), device=x.device)[:, None]
                )
        if kv_cache is not None and self.absorb:
            # Apply K projection to queries, V projection after aggregation.
            qc = qc @ self.key.weight.view(self.h, self.content, -1)
            if self.shared_decode and t == 1 and attn_mask is None:
                # Treat heads as rows, avoiding a replicated latent cache across heads.
                scores = qc.squeeze(2) @ z.squeeze(1).transpose(1, 2)
                scores = scores + qp.squeeze(2) @ kp.squeeze(1).transpose(1, 2)
                probs = (scores.float() * self.dim**-0.5).softmax(-1).to(z.dtype)
                latent_out = (probs @ z.squeeze(1)).unsqueeze(2)
                out = latent_out @ self.value.weight.view(self.h, self.dim, -1).transpose(-1, -2)
                return self.o_proj(out.reshape(b, t, d)), (z, kp) if use_cache else None
            keys = torch.cat([z, kp], -1).expand(-1, self.h, -1, -1)
            values = z.expand(-1, self.h, -1, -1)
        else:
            latent = z.squeeze(1)
            kc = self.key(latent).view(b, -1, self.h, self.content).transpose(1, 2)
            keys = torch.cat([kc, kp.expand(-1, self.h, -1, -1)], -1)
            values = self.value(latent).view(b, -1, self.h, self.dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(
            torch.cat([qc, qp], -1),
            keys,
            values,
            attn_mask=attn_mask,
            is_causal=attn_mask is None and kv_cache is None and t > 1,
            scale=self.dim**-0.5,
        )
        if kv_cache is not None and self.absorb:
            out = out @ self.value.weight.view(self.h, self.dim, -1).transpose(-1, -2)
        return self.o_proj(out.transpose(1, 2).reshape(b, t, d)), (z, kp) if use_cache else None
