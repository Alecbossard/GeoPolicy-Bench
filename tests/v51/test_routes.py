from collections import Counter

import numpy as np
import pytest

from geopolicy_v51.routes import retrieve, split_ids
from geopolicy_v51.routes_model import features, fit
from geopolicy_v51.routes_task import RouteTask, lane_observation, route_scene


def test_reserved_scene_blocks_are_balanced_and_disjoint():
    config = {"profile": "final", "splits": {
        "train": [630000, 6], "validation": [631002, 6], "test": [632004, 6],
    }}
    for scene_ids in split_ids(config).values():
        counts = Counter((route_scene(i).blocked_lane, route_scene(i).target) for i in scene_ids)
        assert counts == Counter((side, color) for side in (-1, 0, 1) for color in (0, 1))
    config["splits"]["test"] = [630000, 6]
    with pytest.raises(ValueError, match="overlap"):
        split_ids(config)


def test_demonstrations_use_the_observed_lane_and_exclude_self():
    observation = {"pick": [0.08, 0, 0.821], "center": [-0.04, 0, 0.9],
                   "blocker": [-0.04, 0.125, 0.9], "blocked_lane": 1}
    goal = [-0.16, 0, 0.825]
    context = features(observation, goal)[:4].tolist()
    near_but_incompatible = {"scene_id": 1, "sensed_lane": -1, "lane": [1, 1], "context": context}
    eligible = {"scene_id": 2, "sensed_lane": 1, "lane": [-1, -1], "context": context}
    assert retrieve([near_but_incompatible, eligible], observation, goal) == eligible
    assert retrieve([near_but_incompatible, eligible], observation, goal, exclude=2) is None
    assert lane_observation(observation["center"], observation["blocker"]) == 1
    assert lane_observation(observation["center"], None) == 0
    assert lane_observation(None, observation["blocker"]) is None


@pytest.mark.parametrize("kind", ["bc", "diffusion"])
def test_waypoint_policy_prediction_is_seeded_and_bounded(kind):
    examples = [(np.zeros(8, dtype=np.float32), np.full(2, lane, dtype=np.float32))
                for lane in (-1.0, 1.0)]
    model, curve = fit(kind, examples, seed=3, updates=2, batch_size=2)
    sampled = model.predict([examples[0][0]], seed=17)
    assert sampled.shape == (1, 2)
    assert np.abs(sampled).max() <= 1
    np.testing.assert_array_equal(sampled, model.predict([examples[0][0]], seed=17))
    assert [row["update"] for row in curve] == [1, 2]


@pytest.mark.simulation
def test_observed_gap_supports_placement_and_blocked_routes_make_contact():
    spec = route_scene(629000)
    with RouteTask() as task:
        observation = task.observe_gate(spec)
        assert observation["blocked_lane"] == 1
        clear = task.route_rollout(spec, observation["pick"], [-0.125, -0.125])
        blocked = task.route_rollout(spec, observation["pick"], [0.125, 0.125])
        straight = task.route_rollout(spec, observation["pick"], [0.0, 0.0])
    assert clear["safe_success"] and clear["gate_contact_steps"] == 0
    for result in (blocked, straight):
        assert result["failure_stage"] == "gate_contact"
        assert not result["safe_success"]
