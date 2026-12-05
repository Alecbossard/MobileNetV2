import numpy as np
import pytest

from catalog.metrics import paired_family_intervals, rank_order, recall_at_budget, review_budget


def test_five_percent_budget_uses_floor_and_recall_uses_all_positives():
    ids = [f"{i:02}" for i in range(39)]
    scores = np.arange(39)
    labels = [0] * 36 + [1, 0, 1]
    assert review_budget(len(ids)) == 1
    assert recall_at_budget(labels, scores, ids) == pytest.approx(0.5)
    assert recall_at_budget(labels[:19], scores[:19], ids[:19]) == 0


def test_ties_have_stable_id_order_and_finite_scores_are_required():
    assert rank_order([0.75, 0.75, 0.8], ["b", "a", "c"]).tolist() == [2, 1, 0]
    with pytest.raises(ValueError, match="finite"):
        rank_order([0.5, np.nan], ["a", "b"])


def test_paired_bootstrap_resamples_entire_families_and_reuses_draws():
    # Each family has 20 rows and exactly one positive. The best model catches
    # either family's positive while the bad model spends the whole budget on negatives.
    ids = [f"{i:02}" for i in range(40)]
    families = ["a"] * 20 + ["b"] * 20
    labels = np.zeros(40, dtype=int)
    labels[[0, 20]] = 1
    scores = {"best": labels, "copy": labels.copy(), "bad": 1 - labels}
    pairs = paired_family_intervals(labels, scores, ids, families, repeats=100, seed=7)
    assert [pair["recall_delta"] for pair in pairs] == [0, 1, 1]
    assert [pair["ci95"] for pair in pairs] == [[0, 0], [1, 1], [1, 1]]
