import base64
import os
from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from catalog.api import MAX_BATCH_SIZE, create_app
from catalog.demo import load_test_rows, to_listing


class ExampleScorer:
    selected = "test_model"

    def score(self, rows):
        return [0.8 if row["image"] else 0.3 for row in rows]


@pytest.fixture
def client():
    return TestClient(create_app(ExampleScorer()))


def encoded_image(image_format="PNG"):
    buffer = BytesIO()
    Image.new("RGB", (5, 5), (128, 12, 0)).save(buffer, format=image_format)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def test_incomplete_listings_are_ranked_with_stable_ties(client):
    response = client.post("/score", json={"listings": [
        {"id": "b", "title": "Blue kettle"},
        {"id": "c", "image_base64": encoded_image()},
        {"id": "a", "attributes": {" COLOR ": " blue "}},
    ]})
    assert response.status_code == 200
    assert response.json() == {"model": "test_model", "ranked": [
        {"id": "c", "score": 0.8, "rank": 1},
        {"id": "a", "score": 0.3, "rank": 2},
        {"id": "b", "score": 0.3, "rank": 3},
    ]}


@pytest.mark.parametrize("listings", [
    [],
    [{"id": str(index), "title": "Kettle"} for index in range(MAX_BATCH_SIZE + 1)],
    [{"id": "x", "title": " "}],
    [{"id": "x", "attributes": {"color": " "}}],
    [{"id": "x", "title": "A"}, {"id": "x", "title": "B"}],
    [{"id": "x", "title": "A", "attributes": {"color": 10}}],
    [{"id": "x", "attributes": {"unknown": "present"}}],
    [{"id": "x", "attributes": {"COLOR": "blue", "color": "red"}}],
    [{"id": "x", "attributes": {" color ": "blue", "color": "red"}}],
    [{"id": "x", "title": "A", "image": "unknown-field"}],
    [{"id": "x", "title": "A", "image_base64": "not base64"}],
    [{"id": "x", "title": "A", "image_base64": "dGVzdA=="}],
    [{"id": "x", "title": "A", "image_base64": encoded_image("GIF")}],
])
def test_invalid_requests_are_rejected(client, listings):
    response = client.post("/score", json={"listings": listings})
    assert response.status_code == 422
    assert response.json()["detail"]


def test_real_abo_api_and_offline_rankings_match():
    root = Path(os.environ.get("CATALOG_DATA_DIR", "data/catalog"))
    bundle = Path(os.environ.get("CATALOG_MODEL_DIR", "models/catalog"))
    if not (root / "manifest.jsonl").is_file() or not bundle.is_dir():
        pytest.skip("Prepare ABO and train the catalog models to run the real HTTP parity check")

    from catalog.metrics import rank_order
    from catalog.model import CatalogScorer

    by_kind = {}
    for row in load_test_rows(root):
        by_kind.setdefault(row["kind"], row)
    full_rows = list(by_kind.values())
    rows = full_rows + [
        {**full_rows[index % len(full_rows)], "id": f"missing-{field}", field: None}
        for index, field in enumerate(("image", "title", "attributes"))
    ]
    scorer = CatalogScorer(bundle)
    ids = [row["id"] for row in rows]
    offline_scores = scorer.predict(scorer.features(rows, image_root=root))
    offline_order = rank_order(offline_scores, ids)

    with TestClient(create_app(scorer)) as client:
        response = client.post("/score", json={"listings": [to_listing(row, root) for row in rows]})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["model"] == scorer.selected
    api_scores = {entry["id"]: entry["score"] for entry in result["ranked"]}
    assert [api_scores[listing_id] for listing_id in ids] == pytest.approx(offline_scores, abs=1e-6)
    assert [entry["id"] for entry in result["ranked"]] == [ids[index] for index in offline_order]
