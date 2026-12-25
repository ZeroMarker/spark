import torch

from spark.config import SparkConfig
from spark.core.transformer import SparkModel


def test_kv_cache_matches_full_prefill() -> None:
    torch.manual_seed(99)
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
    tokens = torch.randint(1, 128, (2, 12))

    with torch.no_grad():
        full_logits, _, _ = model(tokens)

        # Prefill first 6 tokens, then decode 6 tokens one-by-one with KV cache
        prefill_logits, _, caches = model(tokens[:, :6], use_cache=True)
        step_logits = [prefill_logits]
        for t in range(6, 12):
            next_logits, _, caches = model(tokens[:, t : t + 1], kv_caches=caches, use_cache=True)
            step_logits.append(next_logits)
        cached_logits = torch.cat(step_logits, dim=1)

    assert full_logits is not None
    max_diff = (full_logits - cached_logits).abs().max().item()
    assert max_diff < 1e-4, f"KV cache mismatch: max_diff={max_diff}"
