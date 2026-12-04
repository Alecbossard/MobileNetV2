import keras
import numpy as np

from catalog.model import MODALITIES, AvailabilityGatedFusion, build_head, model_inputs


def test_fusion_renormalizes_only_over_present_sources():
    gate = AvailabilityGatedFusion()
    sources = [np.full((3, 1), value, dtype=np.float32) for value in (4, 8, 9999)]
    mask = np.array([[1, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=np.float32)
    gate((sources, mask))
    gate.reliability.set_weights([np.zeros((6, 3), dtype=np.float32), np.log([3, 1, 100]).astype(np.float32)])
    np.testing.assert_allclose(gate((sources, mask)), [[3, 2, 0], [4, 0, 0], [0, 0, 0]], atol=1e-6)
    sources[2][:] *= 100
    np.testing.assert_allclose(gate((sources, mask)), [[3, 2, 0], [4, 0, 0], [0, 0, 0]], atol=1e-6)


def test_fusion_head_round_trip_preserves_missing_scores(tmp_path):
    features = {name: np.ones((3, 2), dtype=np.float32) for name in MODALITIES}
    features["presence"] = np.array([[1, 0, 1], [0, 0, 1], [1, 1, 1]], dtype=np.float32)
    inputs = model_inputs(features, MODALITIES, omit=("attributes",))
    head = build_head(features, MODALITIES, gated=True)
    file = tmp_path / "head.keras"
    head.save(file)
    restored = keras.models.load_model(file, compile=False)
    expected = head(inputs, training=False).numpy()
    assert np.isfinite(expected).all()
    np.testing.assert_allclose(restored(inputs, training=False), expected, atol=1e-7)
