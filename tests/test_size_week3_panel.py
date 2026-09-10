from __future__ import annotations

from typing import Any

import pytest

from scripts.size_week3_panel import choose


class _FakeModel:
    """Cost that grows linearly with the panel, so the search has a known answer."""

    def __init__(self, hours_per_gene: float = 0.1) -> None:
        self.hours_per_gene = hours_per_gene
        self.calls = 0

    def hours(self, genes: list[str], *, gpu_workers: int) -> dict[str, Any]:
        self.calls += 1
        seeds_per_worker = -(-3 // max(1, min(gpu_workers, 3)))
        return {
            "panel_size": len(genes),
            "runnable_arms_per_seed": 1,
            "evidence_ready": False,
            "confirmed_genes_in_panel": 0,
            "gpu_workers": gpu_workers,
            "seeds_per_worker": seeds_per_worker,
            "raw_hours_per_worker": len(genes) * self.hours_per_gene * seeds_per_worker,
            "projected_hours_per_worker": len(genes) * self.hours_per_gene * seeds_per_worker,
        }


GENES = [f"G{index:04d}" for index in range(500)]


def test_chooses_the_largest_panel_inside_the_budget() -> None:
    model = _FakeModel(hours_per_gene=0.1)
    # 1 worker -> 3 seeds each -> 0.3 h per gene -> 24 h buys 80 genes.
    decision = choose(model, GENES, budget_hours=24.0, gpu_workers=1, minimum_panel=8)
    assert decision["status"] == "fits"
    assert decision["chosen_panel_size"] == 80
    assert decision["projection"]["projected_hours_per_worker"] <= 24.0
    assert 0 <= decision["headroom_hours"] < 0.3


def test_more_gpus_buy_a_bigger_panel() -> None:
    model = _FakeModel(hours_per_gene=0.1)
    one = choose(model, GENES, budget_hours=24.0, gpu_workers=1, minimum_panel=8)
    three = choose(model, GENES, budget_hours=24.0, gpu_workers=3, minimum_panel=8)
    assert three["chosen_panel_size"] == 3 * one["chosen_panel_size"]


def test_a_fast_machine_takes_the_whole_universe_and_says_so() -> None:
    decision = choose(
        _FakeModel(hours_per_gene=0.0001), GENES, budget_hours=24.0, gpu_workers=1, minimum_panel=8
    )
    assert decision["chosen_panel_size"] == len(GENES)
    assert decision["used_whole_universe"] is True


def test_budget_too_small_for_the_floor_is_reported_not_rounded_down() -> None:
    decision = choose(
        _FakeModel(hours_per_gene=10.0), GENES, budget_hours=1.0, gpu_workers=1, minimum_panel=8
    )
    assert decision["status"] == "misses_deadline"
    assert decision["chosen_panel_size"] is None
    assert "floor projects" in decision["reason"]


def test_search_is_logarithmic_not_linear() -> None:
    model = _FakeModel(hours_per_gene=0.001)
    choose(model, GENES, budget_hours=24.0, gpu_workers=1, minimum_panel=8)
    # 500 genes: a binary search probes ~10 sizes plus the floor check.
    assert model.calls <= 12


def test_minimum_panel_larger_than_the_universe_is_refused() -> None:
    with pytest.raises(ValueError, match="exceeds"):
        choose(_FakeModel(), GENES[:5], budget_hours=24.0, gpu_workers=1, minimum_panel=8)


def test_zero_budget_is_refused() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        choose(_FakeModel(), GENES, budget_hours=0.0, gpu_workers=1, minimum_panel=8)
