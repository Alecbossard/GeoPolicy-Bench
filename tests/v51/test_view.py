from dataclasses import replace
import json

import numpy as np
import pytest

from geopolicy_v51.view import ROOT, freeze_legacy, validate_config
from geopolicy_v51.view_policy import Observation, fit_value, frozen_rule, price_matched, value_score
from geopolicy_v51.view_scene import available_before_ask, fixed_detection, scenario, wrist_detection


@pytest.fixture
def config():
    return json.loads((ROOT / "configs/v51/view_protocol.json").read_text(encoding="utf-8"))


def test_pre_acquisition_packet_cannot_disclose_latent_wrist(config):
    case = scenario(621000, 6, config)
    flipped = replace(case, wrist_usable=not case.wrist_usable)
    observed = [{"pixels": 100, "xyz": [0.03, -0.07, 0.821]}] * 2
    fixed = fixed_detection(observed, case)
    first, second = available_before_ask(case, fixed), available_before_ask(flipped, fixed)
    assert first == second
    assert set(Observation.__slots__) == {"target", "pixel_support", "wrist_probe", "price"}
    assert wrist_detection(observed, case) != wrist_detection(observed, flipped)
    assert first.target_pixels == 0 and first.distractor_pixels > 0


def test_frozen_v5_contextual_rule_matches_both_legacy_policies():
    _, proof = freeze_legacy()
    assert proof["v5_agreements"] == {"rl": 96, "dqn_costly_features": 96}
    assert len(proof["v5_checkpoints"]) == 6


def test_budgets_are_matched_inside_each_price_stratum():
    four_contexts = [(0, 100), (100, 100), (0, 0), (100, 0)]
    obs = [Observation(0, context, 1, fee) for fee in (0.05, 0.30) for context in four_contexts]
    scores = [0.2, 0.3, 0.8, 0.1, 0.1, 0.3, 0.6, 0.1]
    result = price_matched(obs, scores, list(range(len(obs))))
    assert result == [False, False, True, False, False, False, True, False]
    for fee in (0.05, 0.30):
        assert sum(ask for ask, value in zip(result, obs) if value.price == fee) == sum(
            frozen_rule(value) for value in obs if value.price == fee
        )


def test_physical_uplift_model_can_distinguish_the_same_fixed_packet():
    obs = [
        Observation(0, (0, 100), 0, 0.30), Observation(0, (0, 100), 1, 0.30),
        Observation(0, (100, 100), 0, 0.30), Observation(0, (100, 100), 1, 0.30),
    ]
    outcomes = np.array([[0, 0], [0, 1], [1, 1], [1, 1]], dtype=float)
    weights = fit_value(obs, outcomes, np.tile(np.arange(len(obs)), 4), 0.5)
    assert value_score(obs[0], weights) < 0 < value_score(obs[1], weights)
    assert value_score(obs[2], weights) < 0
    assert value_score(replace(obs[1], price=0.05), weights) == pytest.approx(value_score(obs[1], weights) + 0.25)


def test_config_refuses_intersecting_splits_and_modified_baseline(config):
    validate_config(config)
    config["split"]["validation"]["first"] = config["split"]["train"]["first"]
    with pytest.raises(ValueError, match="disjoint"):
        validate_config(config)
    config["frozen_rule"] = "ask if needed"
    with pytest.raises(ValueError, match="frozen"):
        validate_config(config)
