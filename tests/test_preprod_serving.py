"""Verify private serving contracts without loading the MobileNet artifact."""

import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from catalog.api import create_app
from preprod.deploy import matches_release, prepare, record_matches, sha256, verify_release
from preprod.service import ServiceIdentity


class Scorer:
    selected = "concat"

    def score(self, rows):
        if rows[0]["id"] == "server-failure":
            raise RuntimeError("fixture failure details")
        return [0.25] * len(rows)


def test_replica_identity_and_status_specific_score_accounting():
    identity = ServiceIdentity("a", "v2", "bundle-hash", "release-hash", {"tf_intra_threads": 2})
    with TestClient(create_app(Scorer(), identity=identity)) as client:
        ready = client.get("/ready").json()
        assert ready == {"status": "ready", "model": "concat", **identity.as_dict()}
        assert client.get("/health").json() == {**ready, "status": "ok"}
        assert client.get("/version").json() == {key: value for key, value in ready.items() if key != "status"}
        ok = client.post("/score", json={"listings": [{"id": "b", "title": "x"}, {"id": "a", "title": "x"}]})
        invalid = client.post("/score", json={"listings": []})
        failed = client.post("/score", json={"listings": [{"id": "server-failure", "title": "x"}]})
        assert [response.status_code for response in (ok, invalid, failed)] == [200, 422, 500]
        for response in (ok, invalid, failed):
            assert response.headers["X-Catalog-Replica"] == "a"
            assert response.headers["X-Catalog-Release"] == "v2"
        assert [row["id"] for row in ok.json()["ranked"]] == ["a", "b"]
        assert failed.json() == {"detail": "catalog scoring failed"}
        metrics = client.get("/metrics").json()

    assert metrics["requests"] == 3
    assert metrics["success_requests"] == 1
    assert metrics["client_errors"] == 1
    assert metrics["server_errors"] == 1
    assert metrics["successful_listings"] == 2
    assert metrics["latency_window_requests"] == 3
    assert metrics["requests_per_second"] > 0
    assert metrics["latency_p95_ms"] >= metrics["latency_median_ms"] >= 0


def fake_bundle(root):
    root.mkdir()
    hashes = {}
    for name in ("concat.keras", "encoder.weights.h5", "transforms.joblib"):
        path = root / name
        path.write_text(name, encoding="utf-8")
        hashes[name] = sha256(path)
    selection = root / "selection.json"
    selection.write_text(json.dumps({"selected": "concat", "artifact_sha256": hashes}), encoding="utf-8")
    return {"selection_sha256": sha256(selection), "bundle_sha256": hashes}


def test_original_hashes_pin_artifacts_and_runtime_versions(tmp_path: Path):
    source = tmp_path / "source"
    protocol_data = fake_bundle(source)
    protocol = tmp_path / "original_protocol.json"
    protocol.write_text(json.dumps(protocol_data), encoding="utf-8")
    state = tmp_path / "state"
    releases = prepare(source, state, protocol)
    v1, v2 = releases["v1"], releases["v2"]
    assert v1["bundle_sha256"] == v2["bundle_sha256"]
    assert v1["release_sha256"] != v2["release_sha256"]
    assert v1["runtime_profile"]["tf_intra_threads"] < v2["runtime_profile"]["tf_intra_threads"]
    assert prepare(source, state, protocol) == releases
    (state / "releases" / "v2" / "concat.keras").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hashes disagree"):
        verify_release(state / "releases" / "v2")
    protocol_data["selection_sha256"] = "different-selection"
    protocol.write_text(json.dumps(protocol_data), encoding="utf-8")
    with pytest.raises(ValueError, match="original frozen protocol"):
        prepare(source, tmp_path / "fresh", protocol)


def test_ready_identity_requires_release_hash_and_owned_pid(tmp_path):
    release = {"release": "v1", "bundle_sha256": "weights", "release_sha256": "version",
               "runtime_profile": {"tf_intra_threads": 1}}
    ready = {**release, "replica": "b", "pid": 10}
    record = tmp_path / "replica-b.json"
    assert matches_release(ready, "b", release)
    assert not matches_release({**ready, "release_sha256": "else"}, "b", release)
    assert not record_matches(record, ready)
    record.write_text(json.dumps(ready), encoding="utf-8")
    assert record_matches(record, ready)
    assert not record_matches(record, {**ready, "pid": 11})


def test_failed_start_cleans_its_launch_even_with_a_stale_record(tmp_path, monkeypatch):
    from preprod import deploy

    source = tmp_path / "source"
    fake_bundle(source)
    state = tmp_path / "state"
    prepare(source, state)
    record = state / "replica-a.json"
    record.write_text('{"pid": 11}', encoding="utf-8")
    process = type("Launch", (), {"pid": 22, "poll": lambda self: None})()
    timestamps = iter((0, 60))
    cleaned = []
    monkeypatch.setattr(deploy, "fetch", lambda replica: None)
    monkeypatch.setattr(deploy, "port_open", lambda replica: False)
    monkeypatch.setattr(deploy.subprocess, "Popen", lambda *args, **kwargs: process)
    monkeypatch.setattr(deploy.time, "monotonic", lambda: next(timestamps))
    monkeypatch.setattr(deploy, "terminate_launch", cleaned.append)
    with pytest.raises(RuntimeError, match="failed to become ready"):
        deploy.start(state, "a", "v1")
    assert cleaned == [process]
    assert json.loads(record.read_text(encoding="utf-8"))["pid"] == 11
