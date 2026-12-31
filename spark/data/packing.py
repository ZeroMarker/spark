from __future__ import annotations

from typing import Any

import torch


def build_packing_metadata(
    input_ids: torch.Tensor,
    eos_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token doc_ids and reset position_ids for packed sequences.

    Convention: an EOS token terminates the current document, so the *next* token
    starts a new document with doc_id + 1 and position_id = 0.

    Args:
        input_ids: [B, T] token IDs.
        eos_token_id: End-of-document separator token ID.

    Returns:
        doc_ids: [B, T] int32 document indices starting at 0 per sequence.
        position_ids: [B, T] int64 positions resetting to 0 at every new document.
    """
    bsz, seq_len = input_ids.shape
    device = input_ids.device

    is_eos = input_ids == eos_token_id
    # Shift right by 1 so doc_id increments *after* EOS
    new_doc = torch.zeros_like(is_eos)
    new_doc[:, 1:] = is_eos[:, :-1]
    doc_ids = new_doc.cumsum(dim=1, dtype=torch.int32)

    # Vectorized per-document position_ids reset (no Python loops over T)
    ar = torch.arange(seq_len, device=device, dtype=torch.int64).unsqueeze(0).expand(bsz, -1)
    # Mark indices where a new document starts (including index 0)
    is_start = new_doc.clone()
    is_start[:, 0] = True
    start_positions = torch.where(is_start, ar, torch.zeros_like(ar))
    doc_starts = torch.cummax(start_positions, dim=1).values
    position_ids = ar - doc_starts

    return doc_ids, position_ids


def build_sdpa_doc_mask(doc_ids: torch.Tensor) -> torch.Tensor:
    """Build [B, 1, T, T] boolean block-diagonal causal mask for SDPA.

    True means attention is allowed; False means masked out.
    """
    _, seq_len = doc_ids.shape
    device = doc_ids.device
    causal = torch.tril(torch.ones((seq_len, seq_len), device=device, dtype=torch.bool))
    same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)  # [B, T, T]
    mask = same_doc & causal.unsqueeze(0)
    return mask.unsqueeze(1)  # [B, 1, T, T]


def build_flex_doc_mask(doc_ids: torch.Tensor) -> Any:
    """Build a FlexAttention BlockMask for packed documents (PyTorch 2.5+ CUDA)."""
    from torch.nn.attention.flex_attention import create_block_mask

    bsz, seq_len = doc_ids.shape

    def doc_causal_mask(
        b: torch.Tensor,
        h: torch.Tensor,
        q_idx: torch.Tensor,
        kv_idx: torch.Tensor,
    ) -> torch.Tensor:
        return (q_idx >= kv_idx) & (doc_ids[b, q_idx] == doc_ids[b, kv_idx])

    return create_block_mask(
        doc_causal_mask,
        B=bsz,
        H=None,
        Q_LEN=seq_len,
        KV_LEN=seq_len,
        device=doc_ids.device,
    )
