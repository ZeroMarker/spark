"""Regression tests for the WikiText CUDA comparisons."""

import pytest
import torch
from torch.nn import functional as F

from spark.config import SparkConfig
from spark.core.transformer import SparkModel
from spark.experiment import require_gpu

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_moe_penalty_training_only():
    device = require_gpu()
    torch.manual_seed(42)
    with torch.device(device):
        cfg = SparkConfig(
            vocab_size=128,
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            n_layers=2,
            max_seq_len=32,
            ffn_type="deepseek_moe",
            moe_expert_d_ff=32,
            moe_num_routed=4,
            moe_top_k=2,
            moe_balance_mode="aux_loss",
        )
        model = SparkModel(cfg)
        x = torch.randint(128, (2, 16))
    logits, loss, _ = model(x, targets=x)
    aux = model.backbone.last_aux_loss
    assert aux.item() > 0
    torch.testing.assert_close(loss, F.cross_entropy(logits.flatten(0, 1), x.flatten()) + aux)
    aux.backward()
    for layer in model.backbone.layers:
        assert layer.ffn.router.weight.grad.norm().item() > 0
        assert layer.ffn.counts.sum().item() == 64
        layer.ffn.balance()
        assert not layer.ffn.bias.any() and not layer.ffn.counts.any()
    model.eval()
    logits, loss, _ = model(x, targets=x)
    assert model.backbone.last_aux_loss is None
    torch.testing.assert_close(loss, F.cross_entropy(logits.flatten(0, 1), x.flatten()))


@torch.no_grad()
@pytest.mark.parametrize("loops", [2, 4])
def test_mla_looped_history(loops):
    device = require_gpu()
    torch.manual_seed(42)
    with torch.device(device):
        cfg = SparkConfig(
            vocab_size=128,
            d_model=128,
            n_heads=4,
            n_kv_heads=2,
            n_layers=4 + 8 // loops,
            d_ff=256,
            max_seq_len=32,
            recurrence_type="looped",
            loop_steps=loops,
            core_layers=8 // loops,
            mixer_type="mla",
            mla_rope_dim=16,
            mla_kv_lora_rank=128,
        )
        model = SparkModel(cfg).eval()
        x = torch.randint(128, (2, 16))
    assert len(model.backbone.layers) == 4 + 8 // loops
    expected = model(x)[0]
    cache = model(x[:, :11], use_cache=True)[2]
    assert len(cache) == cfg.effective_layers == 12
    actual = model(x[:, 11:], kv_caches=cache)[0]
    torch.testing.assert_close(actual, expected[:, 11:], atol=1e-5, rtol=1e-4)


@torch.no_grad()
def test_exit_uses_prefix_only():
    device = require_gpu()
    torch.manual_seed(42)
    with torch.device(device):
        cfg = SparkConfig(
            vocab_size=128,
            d_model=128,
            n_heads=4,
            n_kv_heads=2,
            n_layers=6,
            d_ff=256,
            max_seq_len=128,
            recurrence_type="looped",
            loop_steps=4,
            core_layers=2,
            mixer_type="mla",
            mla_rope_dim=16,
            mla_kv_lora_rank=128,
            loop_step_embedding=True,
            loop_anchor=0.1,
        )
        model = SparkModel(cfg).eval()
        tokens = torch.randint(128, (1, 128))
    stack = model.backbone
    full = model(tokens)[0]
    stack.exit_threshold = 2.0
    torch.testing.assert_close(model(tokens)[0], full)
    score = stack.exit_score.clone()
    tokens[:, 64:] = (tokens[:, 64:] + 1) % 128
    stack.exit_threshold = -2.0
    short = model(tokens)[0]
    torch.testing.assert_close(score, stack.exit_score)
    assert stack.exited
    stack.exit_threshold = None
    stack.execution_order = stack.execution_order[:8] + stack.execution_order[10:]
    torch.testing.assert_close(short, model(tokens)[0])


@torch.no_grad()
def test_depth_gate_autocast():
    from scripts.wiki_depth import evaluate_gate, pack

    device = require_gpu()
    torch.manual_seed(42)
    with torch.device(device):
        cfg = SparkConfig(
            vocab_size=128,
            d_model=128,
            n_heads=4,
            n_kv_heads=2,
            n_layers=6,
            d_ff=256,
            max_seq_len=128,
            recurrence_type="looped",
            loop_steps=4,
            core_layers=2,
            mixer_type="mla",
            mla_rope_dim=16,
            mla_kv_lora_rank=128,
        )
        model = SparkModel(cfg).eval()
        data = torch.randint(128, (12, 1, 129))
    with torch.autocast("cuda", dtype=torch.float16):
        g = evaluate_gate(model, data[:4], data[4:])["paths"]
        _, _, cache = model(data[0, :, :64], use_cache=True)
        restored = []
        for pair in cache:
            restored.append(tuple(q * s for q, s in map(pack, pair)))
        assert model(data[0, :, 64:65], kv_caches=restored)[0].isfinite().all()
    for i, c in enumerate(g["learned"]["choices"]):
        assert g["learned"]["nats"][i] == g["three" if c else "full"]["nats"][i]
