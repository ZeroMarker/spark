"""GPU policy checks. No model or training data is needed to reject a run."""

import json
import sys
from pathlib import Path

import pytest
import torch

from scripts import (
    architecture_pilot,
    architecture_scan,
    dense_pilot,
    dense_scan,
    toy_adaptive_attnres,
    toy_composition,
    toy_composition_plus,
    toy_cuda_graphs,
    toy_gpu_perf,
    toy_hard_exit,
    toy_memory_update,
    toy_rg_memory,
    toy_tree_lca,
    toy_triton_scale,
    wiki_compare,
    wiki_depth,
    wiki_loops,
    wiki_transfer,
)
from spark.experiment import require_gpu


@pytest.mark.parametrize(
    "entry",
    [
        architecture_pilot,
        architecture_scan,
        dense_pilot,
        dense_scan,
        toy_adaptive_attnres,
        toy_composition,
        toy_composition_plus,
        toy_cuda_graphs,
        toy_gpu_perf,
        toy_hard_exit,
        toy_memory_update,
        toy_rg_memory,
        toy_tree_lca,
        toy_triton_scale,
        wiki_compare,
        wiki_depth,
        wiki_loops,
        wiki_transfer,
    ],
)
def test_missing_cuda_stops_before_output(entry, monkeypatch, tmp_path):
    output = tmp_path / "result.json"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sys, "argv", [entry.__name__, "--output-json", str(output)])
    with pytest.raises(RuntimeError, match="CUDA GPU"):
        entry.main()
    assert not output.exists()


def test_explicit_cpu_rejected_even_with_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with pytest.raises(RuntimeError, match="CUDA GPU"):
        require_gpu(torch.device("cpu"))


def test_only_gpu_experiments_are_archived():
    for path in Path("results").rglob("*.json"):
        report = json.loads(path.read_text())
        meta = report.get("meta", report)
        assert torch.device(meta["device"]).type == "cuda", path


def test_dense_training_rejects_cpu():
    with pytest.raises(RuntimeError, match="CUDA GPU"):
        dense_pilot.train("bf16", 128, 42, device="cpu")


def test_composition_train_rejects_cpu():
    with pytest.raises(RuntimeError, match="CUDA GPU"):
        toy_composition.train("shared", 42, 1, "cpu")


def test_composition_plus_rejects_cpu():
    with pytest.raises(RuntimeError, match="CUDA GPU"):
        toy_composition.fit("shared", 42, 1, "cpu", supervise=True)
    with pytest.raises(RuntimeError, match="CUDA GPU"):
        toy_composition_plus.evaluate(None, 42, "cpu")
