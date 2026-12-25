import torch

from spark.config import SparkConfig
from spark.core.transformer import SparkModel
from spark.data.packing import build_packing_metadata


def test_packing_metadata_resets_positions_after_eos() -> None:
    eos = 0
    # Doc 0: [5, 6, 0], Doc 1: [7, 8, 9, 0], Doc 2: [10, 11]
    input_ids = torch.tensor([[5, 6, 0, 7, 8, 9, 0, 10, 11]])
    doc_ids, pos_ids = build_packing_metadata(input_ids, eos_token_id=eos)

    assert doc_ids.tolist() == [[0, 0, 0, 1, 1, 1, 1, 2, 2]]
    assert pos_ids.tolist() == [[0, 1, 2, 0, 1, 2, 3, 0, 1]]


def test_zero_cross_document_leakage_forward_and_backward() -> None:
    """Hard invariant: Doc B logits and gradients must have ZERO dependency on Doc A."""
    torch.manual_seed(123)
    cfg = SparkConfig(
        vocab_size=128,
        max_seq_len=32,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        attn_backend="sdpa",
        use_fused_ce=False,
    )
    model = SparkModel(cfg).eval()

    eos = 0
    doc_a = [11, 22, 33, 44, eos]
    doc_b = [55, 66, 77, 88]
    packed = torch.tensor([doc_a + doc_b])
    standalone_b = torch.tensor([doc_b])

    doc_ids, pos_ids = build_packing_metadata(packed, eos_token_id=eos)

    # 1. Forward equivalence: Doc B logits inside packed sequence == standalone Doc B
    with torch.no_grad():
        logits_packed, _, _ = model(packed, position_ids=pos_ids, doc_ids=doc_ids)
        logits_b_only, _, _ = model(standalone_b)

    assert logits_packed is not None and logits_b_only is not None
    doc_b_slice = logits_packed[:, len(doc_a) :, :]
    assert torch.allclose(doc_b_slice, logits_b_only, atol=1e-5, rtol=1e-5)

    # 2. Backward gradient zero-leakage: loss only on Doc B must produce 0 grad on Doc A embeddings
    model.zero_grad()
    emb = model.embed_tokens(packed).detach().requires_grad_(True)
    cos, sin = model.rope(pos_ids)
    from spark.data.packing import build_sdpa_doc_mask

    mask = build_sdpa_doc_mask(doc_ids)
    h, _ = model.backbone(emb, cos=cos, sin=sin, attn_mask=mask)
    h = model.final_norm(h)
    logits = model.lm_head(h)

    loss_b = logits[:, len(doc_a) :, :].sum()
    loss_b.backward()

    assert emb.grad is not None
    grad_on_doc_a = emb.grad[:, : len(doc_a), :]
    grad_on_doc_b = emb.grad[:, len(doc_a) :, :]
    assert torch.all(grad_on_doc_a == 0.0), f"Cross-doc leak! max grad={grad_on_doc_a.abs().max()}"
    assert grad_on_doc_b.abs().sum() > 0.0
