"""Optional Triton kernels for the fixed-depth, FP32 inference benchmark."""

import torch
import triton
import triton.language as tl
from torch import nn

from spark.modules.ffn.swiglu import SwiGLU
from spark.modules.residual.attnres import BlockAttnRes
from spark.modules.residual.standard import StandardResidual


@triton.jit
def _norm(
    X,
    Add,
    W,
    Residual,
    Y,
    eps: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    ADD: tl.constexpr,
):
    col = tl.arange(0, BLOCK)
    offset = tl.program_id(0) * D + col
    mask = col < D
    x = tl.load(X + offset, mask, 0.0).to(tl.float32)
    if ADD:
        x += tl.load(Add + offset, mask, 0.0)
        tl.store(Residual + offset, x, mask)
    scale = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    w = tl.load(W + col, mask, 0.0)
    tl.store(Y + offset, (x * scale) * w, mask)


@triton.jit
def _swiglu(X, Y, D: tl.constexpr, BLOCK: tl.constexpr):
    col = tl.arange(0, BLOCK)
    row = tl.program_id(0)
    offset = row * (2 * D) + col
    g = tl.load(X + offset, col < D, 0.0)
    up = tl.load(X + offset + D, col < D, 0.0)
    tl.store(Y + row * D + col, g * tl.sigmoid(g) * up, col < D)


def _normalize(x, norm, add=None):
    d = x.shape[-1]
    residual = torch.empty_like(x) if add is not None else x
    y = torch.empty_like(x)
    _norm[(x.numel() // d,)](
        x, add, norm.weight, residual, y, norm.eps, d, triton.next_power_of_2(d), add is not None
    )
    return residual, y


class FusedInferenceBlock(nn.Module):
    """Inference-only wrapper for additive residuals without block history."""

    def __init__(self, block):
        super().__init__()
        if not isinstance(block.ffn, SwiGLU) or not all(
            isinstance(layer, (StandardResidual, BlockAttnRes))
            for layer in (block.attn_residual, block.ffn_residual)
        ):
            raise ValueError("Requires SwiGLU and additive residuals")
        self.block = block

    def forward(self, x, cos, sin, attn_mask=None, kv_cache=None, use_cache=False, history=None):
        if self.training or torch.is_grad_enabled() or torch.is_autocast_enabled():
            raise RuntimeError("Use FP32 inference_mode and eval() without autocast")
        if use_cache or kv_cache is not None or history is not None:
            raise ValueError("Only full forward without block history is supported")
        if x.dtype != torch.float32 or not x.is_cuda or not x.is_contiguous():
            raise ValueError("Expected contiguous CUDA FP32 hidden states")
        block = self.block
        _, normalized = _normalize(x, block.attn_norm)
        attn, _ = block.mixer(normalized, cos=cos, sin=sin, attn_mask=attn_mask)
        x, normalized = _normalize(x, block.ffn_norm, attn.contiguous())
        pair = block.ffn.gate_up_proj(normalized)
        d = block.ffn.d_ff
        hidden = pair.new_empty((*pair.shape[:-1], d))
        _swiglu[(hidden.numel() // d,)](pair, hidden, d, triton.next_power_of_2(d))
        return x + block.ffn.down_proj(hidden), None
