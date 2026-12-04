import numpy as np
import pytest

from geopolicy_v5.selector import action, features, fuse
from geopolicy_v5.sequential import split_ids, train
from geopolicy_v5.task import CONDITIONS, Task, scene


def _detection(pixels, xyz=None):
    return {"pixels": pixels, "xyz": xyz}


def test_fusion_includes_only_observed_color():
    fixed = [_detection(40, [0.01, 0.02, 0.821]), _detection(0)]
    wrist = [_detection(120, [0.05, 0.06, 0.821]), _detection(180, [0.08, 0.04, 0.821])]
    np.testing.assert_allclose(fuse(fixed, wrist, 0), [0.04, 0.05, 0.821])
    assert fuse(fixed, None, 1) is None
    assert fuse(fixed, wrist, 1) == wrist[1]["xyz"]
    assert features(fixed, target=0) == (1, 0)
    assert features(wrist, target=1) == (3, 2)


def test_split_validation_refuses_overlap_and_preserves_strata():
    config = {
        "splits": {
            "train": {"first": 601000, "count": 16},
            "validation": {"first": 605000, "count": 8},
            "test": {"first": 608000, "count": 8},
        },
    }
    ids = split_ids(config)
    actual = {(scene(i).target, scene(i).condition) for i in ids["test"]}
    assert actual == {(target, cond) for target in (0, 1) for cond in CONDITIONS}
    config["splits"]["validation"]["first"] = 601008
    with pytest.raises(ValueError, match="overlap"):
        split_ids(config)


def test_costed_q_uses_different_decisions_for_same_target_visibility():
    blank = [_detection(0), _detection(0)]
    distractor_visible = [_detection(0), _detection(170, [0.03, -0.07, 0.821])]
    rows = [
        {"scene_id": 1, "state": features(blank, 0), "rewards": [0.0, -0.1]},
        {"scene_id": 2, "state": features(distractor_visible, 0), "rewards": [0.0, 0.9]},
    ]
    config = {"feedback_episodes": 128, "exploration_epsilon": 0.25}
    checkpoint, history = train(rows, config, seed=3)
    identical, same_history = train(rows, config, seed=3)
    assert checkpoint == identical and history == same_history
    assert len(history) == config["feedback_episodes"]
    assert not action(checkpoint, blank, 0)
    assert action(checkpoint, distractor_visible, 0)


@pytest.mark.simulation
def test_occluded_target_requires_wrist_and_true_placement():
    spec = scene(600002)
    with Task() as task:
        fixed, wrist = task.observe(spec, "fixed"), task.observe(spec, "wrist")
        assert fixed[spec.target]["pixels"] == 0
        assert wrist[spec.target]["pixels"] > 0
        assert not task.rollout(spec, fuse(fixed, None, spec.target))["physical_success"]
        success = task.rollout(spec, fuse(fixed, wrist, spec.target))
        assert success["physical_success"]
        assert success["physical_dwell_s"] == pytest.approx(1.0, abs=1e-8)
        assert not task.rollout(spec, spec.positions[1 - spec.target])["physical_success"]
