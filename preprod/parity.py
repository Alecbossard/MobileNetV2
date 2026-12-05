"""Freeze a held-out ABO HTTP fixture and verify offline score/rank parity."""

import argparse
from pathlib import Path

import httpx

from preprod.deploy import DEFAULT_STATE, REPLICAS, fingerprint, read_json, sha256, verify_release, write_json


SCORE_ATOL = 1e-6
RESULTS_DIR = Path("results/preproduction")


def choose_rows(rows):
    complete = {}
    for row in rows:
        complete.setdefault(row["kind"], row)
    expected_kinds = ("clean", "attribute_edit", "photo_swap")
    originals = [complete[kind] for kind in expected_kinds]
    return originals + [
        {**original, "id": f"fixture-missing-{field}", field: None}
        for original, field in zip(originals, ("image", "title", "attributes"), strict=True)
    ]


def freeze(source, data, state):
    from catalog.demo import load_test_rows, to_listing
    from catalog.metrics import rank_order
    from catalog.model import CatalogScorer

    release = verify_release(state / "releases" / "v1")
    source_hashes = {name: sha256(source / name) for name in release["files"]}
    if source_hashes != release["files"]:
        raise ValueError("Offline reference does not match the deployed checkpoint")
    manifest_hash = sha256(data / "manifest.jsonl")
    if manifest_hash != read_json(source / "selection.json")["manifest_sha256"]:
        raise ValueError("Held-out ABO manifest does not match the checkpoint selection")
    rows = choose_rows(load_test_rows(data))
    scorer = CatalogScorer(source)
    scores = scorer.predict(scorer.features(rows, image_root=data))
    ids = [row["id"] for row in rows]
    payload = {"listings": [to_listing(row, data) for row in rows]}
    expected = [
        {"id": ids[index], "rank": rank, "score": float(scores[index])}
        for rank, index in enumerate(rank_order(scores, ids), start=1)
    ]
    fixture = {"model": scorer.selected, "manifest_sha256": manifest_hash,
               "bundle_sha256": release["bundle_sha256"], "score_atol": SCORE_ATOL,
               "payload_sha256": fingerprint(payload), "payload": payload, "offline_ranked": expected}
    path = state / "parity_fixture.json"
    if path.exists():
        raise FileExistsError(f"Fixture is already frozen at {path}")
    write_json(path, fixture)
    return {"fixture_sha256": sha256(path), "manifest_sha256": manifest_hash,
            "payload_sha256": fixture["payload_sha256"], "rows": len(rows)}


def check(state, output, replica, release):
    path = state / "parity_fixture.json"
    fixture = read_json(path)
    metadata = verify_release(state / "releases" / release)
    if fingerprint(fixture["payload"]) != fixture["payload_sha256"] or metadata["bundle_sha256"] != fixture["bundle_sha256"]:
        raise ValueError("Frozen fixture payload or checkpoint hash does not match")
    url = f"http://127.0.0.1:{REPLICAS[replica]}"
    with httpx.Client(base_url=url, timeout=10, trust_env=False) as client:
        ready = client.get("/ready")
        ready.raise_for_status()
        identity = ready.json()
        response = client.post("/score", json=fixture["payload"])
        response.raise_for_status()
        result = response.json()
    if (identity["replica"], identity["release"], identity["release_sha256"], identity["bundle_sha256"]) != (
        replica, release, metadata["release_sha256"], fixture["bundle_sha256"]
    ) or (response.headers.get("X-Catalog-Replica"), response.headers.get("X-Catalog-Release")) != (replica, release):
        raise ValueError("HTTP response release and replica identity disagree with deployment")
    expected = fixture["offline_ranked"]
    actual = result["ranked"]
    if result["model"] != fixture["model"] or [(r["rank"], r["id"]) for r in actual] != [(r["rank"], r["id"]) for r in expected]:
        raise ValueError("Offline and online ranking differ")
    max_error = max(abs(a["score"] - e["score"]) for a, e in zip(actual, expected, strict=True))
    if max_error > SCORE_ATOL:
        raise ValueError(f"Offline and online scores differ by {max_error} (limit {SCORE_ATOL})")
    verification = {**identity, "fixture_sha256": sha256(path), "payload_sha256": fixture["payload_sha256"],
                    "offline_ranked": expected, "online_ranked": actual, "max_absolute_score_error": max_error,
                    "score_atol": SCORE_ATOL, "exact_rank_parity": True}
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / f"parity-{replica}-{release}.json", verification)
    return verification


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    freeze_parser = actions.add_parser("freeze")
    freeze_parser.add_argument("--source", type=Path, required=True)
    freeze_parser.add_argument("--data", type=Path, required=True)
    freeze_parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    check_parser = actions.add_parser("check")
    check_parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    check_parser.add_argument("--output", type=Path, default=RESULTS_DIR)
    check_parser.add_argument("--replica", choices=REPLICAS, required=True)
    check_parser.add_argument("--release", choices=("v1", "v2"), required=True)
    args = parser.parse_args()
    if args.action == "freeze":
        result = freeze(args.source, args.data, args.state)
        print(f"Frozen {result['rows']} ABO rows. Fixture SHA-256 {result['fixture_sha256']}")
    else:
        result = check(args.state, args.output, args.replica, args.release)
        print(f"{args.replica}/{args.release} exact ranking parity; max score error {result['max_absolute_score_error']:.3g}")


if __name__ == "__main__":
    main()
