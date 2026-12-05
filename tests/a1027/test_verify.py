import hashlib
import json

import pytest

from geopolicy_a1027.verify import decode, verify_dataset


def test_frozen_corpus_rejects_same_size_corruption(tmp_path):
    filename = "episode_001000.h5"
    episode = tmp_path / filename
    original = b"frozen episode bytes"
    episode.write_bytes(original)
    record = {
        "episode_id": 1000, "scene_seed": 1000, "split": "train", "frames": 90,
        "resolution": 128, "object_id": 0, "goal_id": 1, "control_hz": 20, "success": True,
        "path": f"artifacts/dataset/{filename}", "bytes": len(original),
        "sha256": hashlib.sha256(original).hexdigest(),
    }
    manifest = tmp_path / "frozen.json"
    manifest.write_text(json.dumps({"episodes": [record]}), encoding="utf-8")
    (tmp_path / "manifest.json").write_text(json.dumps([record]), encoding="utf-8")
    assert verify_dataset(tmp_path, manifest)[1]["bytes_hashed"] == len(original)

    episode.write_bytes(original[::-1])
    with pytest.raises(ValueError, match="Frozen SHA-256 differs"):
        verify_dataset(tmp_path, manifest)


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "1e1000"])
def test_nonfinite_json_does_not_pass_metrics_gate(value):
    with pytest.raises(ValueError, match="Nonfinite JSON number"):
        decode(f'{{"error": {value}}}')
