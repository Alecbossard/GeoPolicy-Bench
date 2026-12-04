from copy import deepcopy

import pytest

from scripts.v5.analyze_sequential import summarize


@pytest.fixture
def rows():
    queries = {
        "fixed": (0, 0), "always_fuse": (1, 1),
        "heuristic": (1, 1), "dqn_costly_features": (0, 1), "rl": (0, 1),
        "random_equal_budget": (1, 0), "heuristic_equal_budget": (0, 1),
    }
    return [
        {
            "method": method, "seed": seed, "scene_id": scene,
            "condition": ("nominal", "fixed_blocked")[scene],
            "physical_success": scene == 0 or bool(asked),
            "views_requested": asked, "wall_s": 0.1, "sim_time_s": 1.0,
            "perception_s": 0.02, "failure_stage": "no_detection",
            "reward": float(scene == 0 or bool(asked)) - asked * 0.1,
            "target": 0,
            "fixed": [{"pixels": 0 if scene else 145}, {"pixels": 150}],
            "wrist": [{"pixels": 140}, {"pixels": 140}] if asked else None,
        }
        for method, allocation in queries.items()
        for seed in range(2)
        for scene, asked in enumerate(allocation)
    ]


def test_paired_contrast_at_equal_view_budget(rows):
    report = summarize(rows, n_bootstrap=32)
    assert report["methods"]["rl"]["overall"]["successes"] == 4
    contrast = report["contrasts"]["rl_minus_random_equal_budget"]
    assert contrast["physical_success"] == {"estimate": 0.5, "interval95": [0.5, 0.5]}
    assert contrast["views_requested"]["estimate"] == 0


def test_reject_duplicate_and_unmatched_budget(rows):
    with pytest.raises(ValueError, match="Duplicate rollout"):
        summarize([*rows, rows[0]], n_bootstrap=2)
    modified = deepcopy(rows)
    next(row for row in modified if row["method"] == "random_equal_budget")["views_requested"] = 0
    with pytest.raises(ValueError, match="Unequal view budgets"):
        summarize(modified, n_bootstrap=2)
