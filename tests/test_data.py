import json
import os
from pathlib import Path

import pytest

from catalog.data import SPLITS, verify_splits


def independent_rows():
    return [
        {
            "id": f"example-{index}",
            "kind": "clean",
            "split": split,
            "family": f"family-{index}",
            "image": f"images/{index}.jpg",
            "image_id": f"image-{index}",
            "image_sha256": str(index),
            "source_item_id": f"listing-{index}",
        }
        for index, split in enumerate(SPLITS)
    ]


@pytest.mark.parametrize("key", ["family", "image_id", "image_sha256", "source_item_id"])
def test_partition_verifier_rejects_leaked_identity(key):
    rows = independent_rows()
    verify_splits(rows)
    rows[2][key] = rows[0][key]
    with pytest.raises(ValueError, match="Partition overlap"):
        verify_splits(rows)


def test_partition_verifier_rejects_cross_partition_donors():
    rows = independent_rows()
    rows.append({
        **rows[2],
        "id": "test-edit",
        "kind": "attribute_edit",
        "donor_item_id": rows[0]["source_item_id"],
    })
    with pytest.raises(ValueError, match="Donor crosses"):
        verify_splits(rows)


def test_prepared_abo_partitions_and_counterfactuals():
    root = Path(os.environ.get("CATALOG_DATA_DIR", "data/catalog"))
    manifest = root / "manifest.jsonl"
    if not manifest.exists():
        pytest.skip("Prepare the ABO data to verify real partitions")
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    verify_splits(rows, root=root)
    clean = {row["source_item_id"]: row for row in rows if row["kind"] == "clean"}
    for row in rows:
        anchor = clean[row["source_item_id"]]
        assert row["title"] == anchor["title"]
        if row["kind"] == "clean":
            assert row["label"] == 0
            continue
        donor = clean[row["donor_item_id"]]
        assert row["label"] == 1
        assert anchor["attributes"]["color"] != donor["attributes"]["color"]
        assert anchor["attributes"]["product_type"] == donor["attributes"]["product_type"]
        if row["kind"] == "photo_swap":
            assert row["image"] == donor["image"]
            assert row["attributes"] == anchor["attributes"]
        else:
            assert row["kind"] == "attribute_edit"
            assert row["image"] == anchor["image"]
            assert row["attributes"] == {**anchor["attributes"], "color": donor["attributes"]["color"]}
