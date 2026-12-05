"""Freeze the review protocol, then evaluate the held-out ABO families."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from catalog.metrics import (
    REVIEW_FRACTION,
    average_precision,
    paired_family_intervals,
    rank_order,
    review_budget,
)

MODALITIES = ("image", "title", "attributes")
MISSING_SCENARIOS = {"complete": (), **{f"no_{name}": (name,) for name in MODALITIES}}
BOOTSTRAP_REPEATS = 2000
BOOTSTRAP_SEED = 510596377


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def frozen_protocol(root, bundle):
    selection_path = bundle / "selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    manifest_hash = file_hash(root / "manifest.jsonl")
    if selection["manifest_sha256"] != manifest_hash:
        raise ValueError("The manifest differs from the one used for model selection.")
    bundle_hashes = {name: file_hash(bundle / name) for name in selection["artifact_sha256"]}
    if bundle_hashes != selection["artifact_sha256"]:
        raise ValueError("The model bundle differs from the one used for model selection.")
    return {
        "version": 1,
        "manifest_sha256": manifest_hash,
        "selection_sha256": file_hash(selection_path),
        "bundle_sha256": bundle_hashes,
        "selected_on_validation": selection["selected"],
        "test_split": "test",
        "review_fraction": REVIEW_FRACTION,
        "review_count": "floor(fraction * number of rows)",
        "ranking": "score descending, opaque row ID ascending",
        "stratum_recall": "within each full-queue selection, count reviewed positives over all positives of that kind",
        "scenarios": {name: list(omitted) for name, omitted in MISSING_SCENARIOS.items()},
        "bootstrap": {
            "seed": BOOTSTRAP_SEED,
            "replicates": BOOTSTRAP_REPEATS,
            "interval": "paired family bootstrap percentile 2.5/97.5, first minus second",
        },
        "method_sha256": {
            path.name: file_hash(path)
            for path in (Path(__file__).with_name(name) for name in ("benchmark.py", "metrics.py", "model.py"))
        },
    }


def summarize(rows, labels, scores, ids):
    order = rank_order(scores, ids)
    reviewed = order[:review_budget(len(rows))]
    reviewed_positives = int(labels[reviewed].sum())
    positives = int(labels.sum())
    kinds = np.asarray([row["kind"] for row in rows])
    by_kind = {}
    for kind in sorted(set(kinds)):
        mask = kinds == kind
        positive_count = int(labels[mask].sum())
        flagged_count = int(mask[reviewed].sum())
        by_kind[kind] = {
            "rows": int(mask.sum()),
            "reviewed": flagged_count,
            "recall": flagged_count / positive_count if positive_count else None,
        }
    return {
        "reviewed_positives": reviewed_positives,
        "recall_at_5pct": reviewed_positives / positives,
        "precision_at_5pct": reviewed_positives / len(reviewed) if len(reviewed) else None,
        "average_precision": average_precision(labels, scores),
        "by_kind": by_kind,
    }


def save_test_details(root, rows, score_sets, ids, selected):
    complete = score_sets["complete"]
    with (root / "test_scores.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "family", "label", "kind", *(
            f"{scenario}/{name}" for scenario, scores in score_sets.items() for name in scores
        )])
        for index, row in enumerate(rows):
            scores = [float(score[index]) for scenario in score_sets.values() for score in scenario.values()]
            writer.writerow([row["id"], row["family"], row["label"], row["kind"], *scores])

    scores = complete[selected]
    order = rank_order(scores, ids)
    budget = review_budget(len(rows))
    cases = []
    missed_types = Counter()
    false_positives = 0
    for rank, index in enumerate(order, 1):
        row = rows[index]
        if rank <= budget and not row["label"] and false_positives < 4:
            category = "false_positive"
            false_positives += 1
        elif rank > budget and row["label"] and missed_types[row["kind"]] < 2:
            category = "false_negative"
            missed_types[row["kind"]] += 1
        else:
            continue
        cases.append({
            "category": category,
            "rank": rank,
            "score": float(scores[index]),
            "listing": row,
        })
    write_json(root / "error_cases.json", cases)


def evaluate(root, bundle, output):
    protocol = frozen_protocol(root, bundle)
    protocol_path = output / "protocol.json"
    if not protocol_path.exists() or json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
        raise ValueError("Missing or stale test protocol. Freeze it before evaluating.")

    from catalog.model import CatalogScorer

    with (root / "manifest.jsonl").open(encoding="utf-8") as stream:
        rows = [row for line in stream if (row := json.loads(line))["split"] == "test"]
    ids = [row["id"] for row in rows]
    labels = np.asarray([row["label"] for row in rows], dtype=int)
    families = [row["family"] for row in rows]
    if not rows or len(set(ids)) != len(rows) or set(labels) != {0, 1}:
        raise ValueError("test requires unique rows and both classes")

    selection = json.loads((bundle / "selection.json").read_text(encoding="utf-8"))
    scorer = CatalogScorer(bundle, cache_dir=root / "cache")
    features = scorer.features(rows, image_root=root)
    score_sets = {}
    scenarios = {}
    for scenario, omitted in MISSING_SCENARIOS.items():
        scores = {
            name: scorer.predict(features, variant=name, omit=omitted)
            for name in selection["variants"]
        }
        score_sets[scenario] = scores
        scenarios[scenario] = {
            name: summarize(rows, labels, values, ids) for name, values in scores.items()
        }

    selected = selection["selected"]
    result = {
        "protocol_sha256": file_hash(protocol_path),
        "selected": selected,
        "test": {
            "rows": len(rows),
            "families": len(set(families)),
            "positives": int(labels.sum()),
            "budget": review_budget(len(rows)),
            "present_at_source": {
                name: int(features["presence"][:, index].sum()) for index, name in enumerate(MODALITIES)
            },
            "kind_counts": dict(sorted(Counter(row["kind"] for row in rows).items())),
        },
        "validation": selection["validation"],
        "scenarios": scenarios,
        "paired_family_deltas": {
            scenario: paired_family_intervals(
                labels, scores, ids, families, BOOTSTRAP_REPEATS, BOOTSTRAP_SEED
            )
            for scenario, scores in score_sets.items()
        },
        "runtime": {"python": platform.python_version(), "system": platform.platform()},
    }
    save_test_details(root, rows, score_sets, ids, selected)
    write_json(output / "benchmark.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/catalog"))
    parser.add_argument("--bundle", type=Path, default=Path("models/catalog"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--freeze", action="store_true", help="Record the protocol without scoring test rows.")
    args = parser.parse_args()
    if args.freeze:
        path = args.output / "protocol.json"
        write_json(path, frozen_protocol(args.root, args.bundle))
        print(f"Frozen test protocol: {path}")
    else:
        evaluate(args.root, args.bundle, args.output)
        print(f"Benchmark results: {args.output / 'benchmark.json'}")


if __name__ == "__main__":
    main()
