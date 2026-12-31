import pytest
import torch

from scripts.toy_tree_lca import generate_batch
from spark.config import SparkConfig
from spark.core.transformer import SparkModel
from spark.modules.residual.hyperbolic import HyperbolicResidual, _exp, _mobius


@pytest.mark.parametrize("depth", [5, 6])
def test_tree_answers_from_serialized_edges(depth):
    def ancestors(node, parents):
        path = [node]
        while node in parents:
            node = parents[node]
            path.append(node)
        return path

    tokens, lca, gap = generate_batch(64, depth, "cpu")
    for seq, expected, difference in zip(tokens.tolist(), lca.tolist(), gap.tolist(), strict=True):
        parents = dict(zip(seq[1:-4:2], seq[:-4:2], strict=True))
        assert len(parents) == 2**depth - 2
        a = ancestors(seq[-4], parents)
        b = ancestors(seq[-3], parents)
        assert a[0] != b[0]
        assert next(node for node in a if node in b) == expected
        assert abs(len(a) - len(b)) == difference


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_boundary_and_cancellation(dtype):
    residual = HyperbolicResidual(SparkConfig())
    x = torch.randn(4, 24, dtype=dtype) * 1000
    x[0].zero_()
    delta = x.clone()
    delta[1].neg_()
    delta[2].normal_()
    x.requires_grad_()
    delta.requires_grad_()
    out = residual(x, delta)
    assert out.dtype == dtype and torch.isfinite(out).all()
    torch.testing.assert_close(out[:, :12], x[:, :12] + delta[:, :12])
    torch.testing.assert_close(out[:2, 12:], torch.zeros_like(out[:2, 12:]))
    out.float().sum().backward()
    for tensor in (x, delta, residual.gamma):
        assert torch.isfinite(tensor.grad).all()


def test_mobius_formula_and_flat_limit():
    u, v = _exp(torch.randn(2, 4) * 0.25), _exp(torch.randn(2, 4) * 0.25)
    dot = (u * v).sum(-1, keepdim=True)
    uu, vv = u.square().sum(-1, keepdim=True), v.square().sum(-1, keepdim=True)
    reference = ((1 + 2 * dot + vv) * u + (1 - uu) * v) / (1 + 2 * dot + uu * vv)
    torch.testing.assert_close(_mobius(u, v), reference)
    residual = HyperbolicResidual(SparkConfig(hyperbolic_c=1e-10))
    torch.testing.assert_close(residual(u, v), u + v)


@pytest.mark.parametrize("variant", ["hyperbolic_mix", "euclidean_tanh"])
@pytest.mark.parametrize("stack", ["unrolled", "adaptive_looped"])
def test_residual_stack(variant, stack):
    torch.manual_seed(42)
    cfg = SparkConfig(
        vocab_size=32,
        max_seq_len=16,
        n_layers=2,
        d_model=24,
        d_ff=48,
        n_heads=4,
        n_kv_heads=2,
        recurrence_type=stack,
        residual_type=variant,
        prelude_layers=1,
        core_layers=1,
        coda_layers=1,
        loop_steps=2,
    )
    model = SparkModel(cfg)
    tokens = torch.randint(0, 32, (2, 10))
    # Isolate different stacks from the process-wide per-forward compile limit.
    torch.compiler.reset()
    compiled = torch.compile(model, fullgraph=True, backend="eager")
    _, loss, _ = compiled(tokens, targets=tokens)
    loss.backward()
    for param in model.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()
    if variant == "hyperbolic_mix":
        assert any(
            m.gamma.grad.abs() > 0 for m in model.modules() if isinstance(m, HyperbolicResidual)
        )
    model.eval()
    with torch.no_grad():
        expected = model(tokens)[0]
        prefix, _, cache = model(tokens[:, :5], use_cache=True)
        parts = [prefix]
        for chunk in tokens[:, 5:].split(1, 1):
            logits, _, cache = model(chunk, kv_caches=cache, use_cache=True)
            parts.append(logits)
        torch.testing.assert_close(torch.cat(parts, 1), expected, atol=1e-5, rtol=1e-5)
