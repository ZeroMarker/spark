from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class SparkConfig:
    """Unified configuration for Spark baseline and 4-axis frontier plugins."""

    # Fixed laboratory constants (shared across ablations)
    vocab_size: int = 49_152
    max_seq_len: int = 2048
    tie_word_embeddings: bool = True

    # Baseline Dense dimensions (aligned to 64/128 for Tensor Cores)
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    n_kv_heads: int = 4
    d_ff: int = 2048
    norm_eps: float = 1e-6
    use_qk_norm: bool = True
    rope_theta: float = 100_000.0
    init_std: float = 0.02

    # Axis 1: Depth Residual Connection
    residual_type: str = "standard"
    hyperbolic_c: float = 0.1
    attnres_block_size: int = 4
    attnres_current_bias: float = 2.0

    # Axis 2: Depth Recurrence
    recurrence_type: str = "unrolled"  # "unrolled" | "looped" | "adaptive_looped"
    prelude_layers: int = 2
    core_layers: int = 4
    loop_steps: int = 3
    loop_step_embedding: bool = False
    loop_anchor: float = 0.0
    coda_layers: int = 2
    halt_ponder_weight: float = 0.01
    halt_step_cost_weight: float = 0.0
    halt_prior_p: float = 0.5
    halt_early_exit: bool = False
    halt_threshold: float = 0.99

    # Axis 3: Channel Mixer (FFN / MoE)
    ffn_type: str = "swiglu"  # "swiglu" | "deepseek_moe"
    moe_num_routed: int = 16
    moe_num_shared: int = 1
    moe_top_k: int = 2
    moe_expert_d_ff: int = 512
    moe_balance_mode: str = "aux_loss_free"  # "aux_loss_free" | "aux_loss"
    moe_bias_lr: float = 1e-3
    moe_aux_weight: float = 0.01

    # Axis 4: Sequence Mixer (Attention / Linear)
    mixer_type: str = "gqa"
    rg_window_size: int = 32
    rg_block_size: int = 4
    mla_kv_lora_rank: int = 192
    mla_q_lora_rank: int = 384
    mla_rope_dim: int = 32
    nsa_window_size: int = 256
    nsa_block_size: int = 64
    nsa_top_k_blocks: int = 8
    deltanet_hybrid_ratio: int = 3

    # System / runtime switches
    attn_backend: str = "sdpa"  # "flex" | "sdpa"
    use_fused_ce: bool = False
    use_grad_checkpoint: bool = False

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE")
        if self.attn_backend not in ("flex", "sdpa"):
            raise ValueError(f"Unsupported attn_backend: {self.attn_backend}")
        if self.rg_window_size < 1 or self.rg_block_size < 2:
            raise ValueError("rg_window_size must be positive and rg_block_size at least 2")
        if not math.isfinite(self.hyperbolic_c) or self.hyperbolic_c <= 0:
            raise ValueError("hyperbolic_c must be finite and positive")
        if self.loop_steps < 1:
            raise ValueError(f"loop_steps ({self.loop_steps}) must be >= 1")
        if not (0.0 < self.halt_prior_p < 1.0):
            raise ValueError(f"halt_prior_p ({self.halt_prior_p}) must be in (0, 1)")
        if not (0.0 < self.halt_threshold <= 1.0):
            raise ValueError(f"halt_threshold ({self.halt_threshold}) must be in (0, 1]")
        if self.halt_ponder_weight < 0.0:
            raise ValueError(
                f"halt_ponder_weight ({self.halt_ponder_weight}) must be >= 0.0"
            )
        if self.halt_step_cost_weight < 0.0:
            raise ValueError(
                f"halt_step_cost_weight ({self.halt_step_cost_weight}) must be >= 0.0"
            )

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def effective_layers(self) -> int:
        if self.recurrence_type in ("looped", "adaptive_looped"):
            return self.prelude_layers + self.core_layers * self.loop_steps + self.coda_layers
        return self.n_layers

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_yaml(cls, path: str | Path) -> SparkConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        section = raw.get("model", raw) if isinstance(raw, dict) else {}
        return cls(**section)


@dataclass
class TrainConfig:
    """Training recipe configuration (WSD + Decoupled AdamW / Muon)."""

    seed: int = 42
    micro_batch_size: int = 8
    grad_accum_steps: int = 16
    max_steps: int = 4000
    warmup_steps: int = 100
    decay_steps: int = 600
    lr: float = 6e-4
    min_lr: float = 0.0
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    optimizer: str = "adamw"  # "adamw" | "muon"
    muon_lr: float = 2e-2
    dtype: str = "bfloat16"
    compile_model: bool = True
