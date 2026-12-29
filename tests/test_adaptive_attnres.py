from pathlib import Path

import torch

from spark.config import SparkConfig
from spark.core.transformer import SparkModel
from spark.data.packing import build_packing_metadata, build_sdpa_doc_mask
from spark.modules.residual.attnres import BlockAttnRes


def _tiny_adaptive_config(**overrides) -> SparkConfig:
    defaults = {
        "vocab_size": 128,
        "max_seq_len": 32,
        "d_model": 64,
        "n_layers": 4,
        "n_heads": 4,
        "n_kv_heads": 2,
        "d_ff": 128,
        "residual_type": "block_attnres",
        "recurrence_type": "adaptive_looped",
        "prelude_layers": 1,
        "core_layers": 1,
        "loop_steps": 4,
        "coda_layers": 1,
        "halt_ponder_weight": 0.01,
        "halt_prior_p": 0.5,
        "halt_early_exit": False,
        "attn_backend": "sdpa",
        "use_fused_ce": False,
    }
    defaults.update(overrides)
    return SparkConfig(**defaults)


def test_block_attnres_init_and_fallback() -> None:
    torch.manual_seed(0)
    # 1. With current_bias=0.0: exact uniform init over [h0, h1, current]
    cfg_uniform = _tiny_adaptive_config(attnres_current_bias=0.0)
    attnres_u = BlockAttnRes(cfg_uniform)

    r = torch.randn(2, 8, 64, requires_grad=True)
    sub = torch.randn(2, 8, 64, requires_grad=True)
    out_plain = attnres_u(r, sub, history=None)
    assert torch.allclose(out_plain, r + sub)

    h0 = torch.randn(2, 8, 64, requires_grad=True)
    h1 = torch.randn(2, 8, 64, requires_grad=True)
    mixed, weights = attnres_u.aggregate(r + sub, history=[h0, h1])
    assert weights is not None and weights.shape == (3, 2, 8)
    assert torch.allclose(weights, torch.full_like(weights, 1.0 / 3.0), atol=1e-6)
    assert torch.allclose(mixed, (h0 + h1 + r + sub) / 3.0, atol=1e-5)

    # 2. With default current_bias=2.0: current stream dominates at init, grads flow everywhere
    cfg_biased = _tiny_adaptive_config(attnres_current_bias=2.0)
    attnres_b = BlockAttnRes(cfg_biased)
    mixed_b, weights_b = attnres_b.aggregate(r + sub, history=[h0, h1])
    assert weights_b is not None
    assert (weights_b[-1] > 0.75).all()
    assert (weights_b[:-1] > 0.05).all()

    mixed_b.sum().backward()
    assert attnres_b.query.grad is not None and torch.isfinite(attnres_b.query.grad).all()
    assert (
        attnres_b.current_bias.grad is not None
        and torch.isfinite(attnres_b.current_bias.grad).all()
    )
    assert h0.grad is not None and h1.grad is not None


def test_toy_yaml_and_forward_backward_all_grads_finite() -> None:
    torch.manual_seed(0)
    cfg = SparkConfig.from_yaml(Path("configs/toy_adaptive_attnres.yaml"))
    assert cfg.recurrence_type == "adaptive_looped"
    assert cfg.residual_type == "block_attnres"
    assert cfg.effective_layers == 1 + 1 * 4 + 1

    model = SparkModel(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    targets = torch.randint(0, cfg.vocab_size, (2, 16))
    targets[:, :3] = -100

    logits, loss, caches = model(x, targets=targets)
    assert logits is not None and logits.shape == (2, 16, cfg.vocab_size)
    assert loss is not None and torch.isfinite(loss)
    assert caches is None

    metrics = model.backbone.last_metrics
    halt_probs = metrics["halt_probs"]
    expected_steps = metrics["expected_steps"]
    assert halt_probs.shape == (2, 16, cfg.loop_steps)
    assert torch.allclose(halt_probs.sum(dim=-1), torch.ones(2, 16), atol=1e-5)
    assert (expected_steps >= 1.0 - 1e-5).all() and (expected_steps <= cfg.loop_steps + 1e-5).all()
    assert "last_iter_attn_weights" in metrics
    assert metrics["last_iter_attn_weights"].shape == (cfg.loop_steps + 1, 2, 16)

    loss.backward()
    for name, p in model.named_parameters():
        # Block-level attn_residual/ffn_residual inside TransformerBlock are only
        # given history=None in this Toy Lab; cross-iteration AttnRes lives in iter_attnres.
        if "attn_residual." in name or "ffn_residual." in name:
            continue
        assert p.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"


def test_adaptive_looped_kv_cache_matches_full_prefill() -> None:
    torch.manual_seed(42)
    cfg = _tiny_adaptive_config()
    model = SparkModel(cfg).eval()
    tokens = torch.randint(1, cfg.vocab_size, (2, 12))

    with torch.no_grad():
        full_logits, _, _ = model(tokens)

        prefill_logits, _, caches = model(tokens[:, :6], use_cache=True)
        assert caches is not None
        assert len(caches) == cfg.effective_layers

        step_logits = [prefill_logits]
        for t in range(6, 12):
            next_logits, _, caches = model(tokens[:, t : t + 1], kv_caches=caches, use_cache=True)
            step_logits.append(next_logits)
        cached_logits = torch.cat(step_logits, dim=1)

    assert full_logits is not None
    max_diff = (full_logits - cached_logits).abs().max().item()
    assert max_diff < 1e-4, f"KV cache mismatch: max_diff={max_diff}"


def test_adaptive_looped_early_exit_reduces_steps() -> None:
    torch.manual_seed(7)
    cfg = _tiny_adaptive_config(loop_steps=5, halt_early_exit=True, halt_threshold=0.95)
    model = SparkModel(cfg).eval()
    # Bias halting gate strongly positive so all tokens halt on step 1.
    with torch.no_grad():
        model.backbone.halt_proj.weight.zero_()
        model.backbone.halt_proj.bias.fill_(8.0)

    tokens = torch.randint(1, cfg.vocab_size, (2, 10))
    with torch.no_grad():
        logits, _, _ = model(tokens)

    assert logits is not None and torch.isfinite(logits).all()
    halt_probs = model.backbone.last_metrics["halt_probs"]
    assert halt_probs.shape[-1] == 1, f"Expected early exit at step 1, got {halt_probs.shape[-1]}"
    assert torch.allclose(halt_probs.sum(dim=-1), torch.ones(2, 10), atol=1e-5)


def test_adaptive_looped_standard_residual_ablation() -> None:
    torch.manual_seed(11)
    cfg = _tiny_adaptive_config(residual_type="standard")
    model = SparkModel(cfg)
    assert model.backbone.iter_attnres is None

    x = torch.randint(0, cfg.vocab_size, (2, 8))
    targets = torch.randint(0, cfg.vocab_size, (2, 8))
    logits, loss, _ = model(x, targets=targets)
    assert logits is not None and loss is not None and torch.isfinite(loss)
    assert "last_iter_attn_weights" not in model.backbone.last_metrics
    loss.backward()


def test_adaptive_looped_compile_fullgraph_no_break() -> None:
    """Verify adaptive_looped + block_attnres compiles with fullgraph=True (zero graph breaks)."""
    torch.manual_seed(0)
    cfg = _tiny_adaptive_config(halt_early_exit=False)
    model = SparkModel(cfg)
    compiled = torch.compile(model, fullgraph=True, backend="eager")

    x = torch.randint(1, cfg.vocab_size, (2, 16))
    x[0, 7] = 0
    targets = torch.randint(0, cfg.vocab_size, (2, 16))
    doc_ids, pos_ids = build_packing_metadata(x, eos_token_id=0)
    mask = build_sdpa_doc_mask(doc_ids)

    logits, loss, _ = compiled(x, position_ids=pos_ids, attn_mask=mask, targets=targets)
    assert logits is not None and logits.shape == (2, 16, cfg.vocab_size)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()


def test_unrolled_block_attnres_grads_kv_cache_and_compile() -> None:
    """Verify UnrolledStack + BlockAttnRes maintains all Lab Invariants."""
    torch.manual_seed(13)
    cfg = _tiny_adaptive_config(
        recurrence_type="unrolled",
        residual_type="block_attnres",
        n_layers=4,
        attnres_block_size=2,
    )
    model = SparkModel(cfg)

    # 1. All parameters (including block-level AttnRes queries) get finite grads
    x = torch.randint(1, cfg.vocab_size, (2, 12))
    targets = torch.randint(0, cfg.vocab_size, (2, 12))
    logits, loss, _ = model(x, targets=targets)
    assert logits is not None and loss is not None and torch.isfinite(loss)
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"

    # 2. KV cache exact equivalence
    model.eval()
    with torch.no_grad():
        full_logits, _, _ = model(x)
        prefill_logits, _, caches = model(x[:, :6], use_cache=True)
        step_logits = [prefill_logits]
        for t in range(6, 12):
            next_logits, _, caches = model(x[:, t : t + 1], kv_caches=caches, use_cache=True)
            step_logits.append(next_logits)
        cached_logits = torch.cat(step_logits, dim=1)
    assert full_logits is not None
    assert (full_logits - cached_logits).abs().max().item() < 1e-4

    # 3. torch.compile(fullgraph=True) zero graph breaks
    model.train()
    compiled = torch.compile(model, fullgraph=True, backend="eager")
    _, loss_c, _ = compiled(x, targets=targets)
    assert loss_c is not None and torch.isfinite(loss_c)
    loss_c.backward()

