import torch

from spark.config import SparkConfig
from spark.core.transformer import SparkModel
from spark.data.packing import build_packing_metadata, build_sdpa_doc_mask


def test_torch_compile_fullgraph_no_break() -> None:
    """Verify SparkModel compiles with fullgraph=True (zero graph breaks)."""
    torch.manual_seed(0)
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
    model = SparkModel(cfg)
    compiled = torch.compile(model, fullgraph=True, backend="eager")

    x = torch.randint(1, 128, (2, 16))
    x[0, 7] = 0  # EOS boundary
    targets = torch.randint(0, 128, (2, 16))
    doc_ids, pos_ids = build_packing_metadata(x, eos_token_id=0)
    mask = build_sdpa_doc_mask(doc_ids)

    logits, loss, _ = compiled(x, position_ids=pos_ids, attn_mask=mask, targets=targets)
    assert logits is not None and logits.shape == (2, 16, 128)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
