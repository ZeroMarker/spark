from pathlib import Path

import torch

from spark.config import SparkConfig
from spark.core.transformer import SparkModel


def _tiny_config(**overrides) -> SparkConfig:
    defaults = {
        "vocab_size": 256,
        "max_seq_len": 64,
        "d_model": 64,
        "n_layers": 2,
        "n_heads": 4,
        "n_kv_heads": 2,
        "d_ff": 128,
        "attn_backend": "sdpa",
        "use_fused_ce": False,
    }
    defaults.update(overrides)
    return SparkConfig(**defaults)


def test_lab0_yaml_config_and_param_count() -> None:
    cfg = SparkConfig.from_yaml(Path("configs/lab0_baseline_100m.yaml"))
    assert cfg.vocab_size == 49_152
    assert cfg.d_model == 768
    assert cfg.n_layers == 12
    assert cfg.n_heads == 12
    assert cfg.n_kv_heads == 4

    with torch.device("meta"):
        model = SparkModel(cfg)
    total = model.num_parameters(non_embedding=False)
    non_emb = model.num_parameters(non_embedding=True)
    # ~115M total, ~77M non-embedding
    assert 110_000_000 < total < 120_000_000
    assert 74_000_000 < non_emb < 82_000_000


def test_weight_tying_and_untied() -> None:
    tied = SparkModel(_tiny_config(tie_word_embeddings=True))
    untied = SparkModel(_tiny_config(tie_word_embeddings=False))
    assert tied.embed_tokens.weight.data_ptr() == tied.lm_head.weight.data_ptr()
    assert untied.embed_tokens.weight.data_ptr() != untied.lm_head.weight.data_ptr()
    assert untied.num_parameters() - tied.num_parameters() == 256 * 64


def test_forward_backward_all_grads_finite() -> None:
    torch.manual_seed(0)
    model = SparkModel(_tiny_config())
    x = torch.randint(0, 256, (2, 16))
    targets = torch.randint(0, 256, (2, 16))
    targets[:, :4] = -100  # verify ignore_index handling

    logits, loss, caches = model(x, targets=targets)
    assert logits is not None and logits.shape == (2, 16, 256)
    assert loss is not None and torch.isfinite(loss)
    assert caches is None

    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"
