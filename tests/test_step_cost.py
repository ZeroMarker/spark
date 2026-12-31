import pytest
import torch

from scripts.toy_adaptive_attnres import (
    build_ablation_configs,
    build_common_kwargs,
    run_experiment,
    scheduled_step_cost,
)
from spark.core.transformer import SparkModel


def test_step_cost_boundaries() -> None:
    assert scheduled_step_cost(1, 0.01, 0, 0) == 0.01
    assert scheduled_step_cost(601, 0.01, 600, 0) == 0.01
    assert scheduled_step_cost(1, 0.01, 0, 2) == 0.005
    for step, expected in [
        (1, 0),
        (600, 0),
        (601, 0.01 / 900),
        (1050, 0.005),
        (1500, 0.01),
        (1501, 0.01),
    ]:
        assert scheduled_step_cost(step, 0.01, 600, 900) == pytest.approx(expected)
    for delay, warmup in [(-1, 0), (0, -1)]:
        with pytest.raises(ValueError):
            scheduled_step_cost(1, 0.01, delay, warmup)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU training required")
def test_warmup_training_history() -> None:
    jobs = build_ablation_configs(build_common_kwargs(32, 64), 2, 2.0, 0.01)
    for name, cfg in jobs:
        result = run_experiment(
            name,
            cfg,
            steps=4,
            batch_size=2,
            lr=0.003,
            eval_every=1,
            eval_batch_size=4,
            seed=42,
            device=torch.device("cuda"),
            step_cost_delay=1,
            step_cost_warmup=2,
        )
        expected = [0, 0.005, 0.01, 0.01] if cfg.recurrence_type == "adaptive_looped" else [0] * 4
        assert [s.step_cost_weight for s in result.history] == pytest.approx(expected)
        assert cfg.halt_step_cost_weight == expected[-1]


def test_compiled_step_cost_changes_only_penalty() -> None:
    _, cfg = build_ablation_configs(build_common_kwargs(32, 64), 2, 2.0, 0.01)[-1]
    model = SparkModel(cfg)
    compiled = torch.compile(model, backend="eager", fullgraph=True)
    tokens = torch.randint(0, cfg.vocab_size, (2, 8))
    with torch.no_grad():
        _, full, _ = compiled(tokens, targets=tokens)
        expected_steps = model.backbone.last_metrics["expected_steps"].mean()
        model.backbone.step_cost_weight.zero_()
        _, free, _ = compiled(tokens, targets=tokens)
    torch.testing.assert_close(full - free, 0.01 * expected_steps)
    assert "backbone.step_cost_weight" not in model.state_dict()
