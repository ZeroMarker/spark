"""Static checks of the Toy E command grammar, without tensors or model calls."""

import pytest

from scripts.toy_composition import OPS, programs


@pytest.mark.parametrize("length", range(2, 9))
def test_order_partition(length):
    ordinary = set(programs(length, False))
    held = set(programs(length, True))
    assert ordinary and held and ordinary.isdisjoint(held)
    assert len(ordinary) + len(held) == 3**length
    assert all("01" not in "".join(map(str, p)) for p in ordinary)
    assert all("01" in "".join(map(str, p)) for p in held)


def test_permutation_definitions():
    assert all(sorted(op) == list(range(6)) for op in OPS)
    assert OPS[-1] == tuple(range(6))
    assert list(programs(2, True)) == [(0, 1)]


def test_incompatible_baseline_rejected():
    from scripts.report_composition_plus import compare_baseline

    with pytest.raises(ValueError, match="Different seed"):
        compare_baseline({"seed": 42}, {"seed": 43})


def test_cpu_report_rejected():
    from scripts.report_composition_plus import summarize

    with pytest.raises(ValueError, match="CUDA metadata"):
        summarize({"device": "cpu"})
