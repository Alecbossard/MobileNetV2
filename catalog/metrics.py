"""Ranking metrics for a fixed review budget."""

from itertools import combinations

import numpy as np
from sklearn.metrics import average_precision_score

REVIEW_FRACTION = 0.05


def review_budget(n_rows, fraction=REVIEW_FRACTION):
    if not 0 <= fraction <= 1:
        raise ValueError("review fraction must be in [0, 1]")
    return int(np.floor(n_rows * fraction))


def rank_order(scores, ids):
    scores = np.asarray(scores, dtype=float)
    ids = np.asarray(ids, dtype=str)
    if scores.ndim != 1 or ids.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError("ranking requires one finite score per ID")
    return np.lexsort((ids, -scores))


def average_precision(labels, scores):
    return float(average_precision_score(labels, scores))


def recall_at_budget(labels, scores, ids, fraction=REVIEW_FRACTION):
    labels = np.asarray(labels, dtype=int)
    order = rank_order(scores, ids)
    if labels.shape != order.shape:
        raise ValueError("ranking requires one label per ID")
    positives = labels.sum()
    if positives == 0:
        return 0.0
    reviewed = order[:review_budget(len(labels), fraction)]
    return float(labels[reviewed].sum() / positives)


def paired_family_intervals(labels, scores_by_model, ids, families, repeats, seed):
    """Resample whole families once per replicate, then reuse their counts for every model."""
    labels = np.asarray(labels, dtype=int)
    _, family_index = np.unique(families, return_inverse=True)
    if labels.shape != family_index.shape or len(labels) == 0 or repeats < 1:
        raise ValueError("family bootstrap requires nonempty aligned input and positive repeats")
    n_families = int(family_index.max()) + 1
    orders = {name: rank_order(scores, ids) for name, scores in scores_by_model.items()}
    estimates = {name: [] for name in orders}
    rng = np.random.default_rng(seed)
    for _ in range(repeats):
        counts = np.bincount(rng.integers(n_families, size=n_families), minlength=n_families)
        row_weights = counts[family_index]
        positives = row_weights @ labels
        if positives == 0:
            continue
        budget = review_budget(int(row_weights.sum()))
        for name, order in orders.items():
            ranked_weights = row_weights[order]
            weight_before = np.cumsum(ranked_weights) - ranked_weights
            reviewed_weights = np.clip(budget - weight_before, 0, ranked_weights)
            estimates[name].append(float((reviewed_weights @ labels[order]) / positives))

    intervals = []
    for first, second in combinations(orders, 2):
        delta = np.asarray(estimates[first]) - np.asarray(estimates[second])
        bounds = np.quantile(delta, [0.025, 0.975]).tolist() if len(delta) else None
        intervals.append({
            "first": first,
            "second": second,
            "recall_delta": recall_at_budget(labels, scores_by_model[first], ids)
            - recall_at_budget(labels, scores_by_model[second], ids),
            "ci95": bounds,
            "replicates": len(delta),
        })
    return intervals
