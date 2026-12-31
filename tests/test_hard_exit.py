import pytest
import torch

from scripts.toy_hard_exit import N, datasets, select
from spark.experiment import require_gpu


def test_threshold_selection():
    def row(t, ms, easy, hard):
        return {"threshold": t, "median_ms": ms, "hits": {"easy": easy, "hard": hard}}

    base = row(None, 5, N, N)
    fast = row(0.90, 1, N, N - 21)
    ok = row(0.95, 2, N - 20, N)
    assert select([base, fast]) is None
    assert select([base, fast, ok, row(0.99, 3, N, N)]) == 0.95


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_diagnostic_queries():
    data = datasets(44, require_gpu())
    mixed, labels = data["mixed"]
    for key, hops in (("easy", 1), ("hard", 3)):
        tokens, questions = data[key]
        assert tokens.shape == (N, 18)
        assert torch.equal(tokens[:, :16], mixed[:, :16])
        assert torch.equal(tokens[:, -1], mixed[:, labels[key][0]])
        answer = tokens[:, -1:]
        for _ in range(hops):
            answer = tokens[:, 1:16:2].gather(1, answer)
        assert torch.equal(answer.flatten(), questions[key][1])
