"""Run the frozen V5.1 view-value experiment with the V5 Panda controller."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from functools import partial
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import mujoco
import numpy as np

from geopolicy_v5.task import Task

from .view_policy import (
    Observation, fit_linucb, fit_value, frozen_rule, health_rule,
    legacy_score, linucb_score, price_matched, value_score,
)
from .view_scene import DESIGN, capture_fixed, complete_pair, scenario


ROOT = Path(__file__).resolve().parents[2]
LEGACY = ROOT / "results/v5/sequential"
RULE_TEXT = "ask iff target_pixels == 0 and distractor_pixels > 0"
MATCHED = ("value", "linucb", "health_rule", "v5_q", "v5_dqn", "uniform")
CONTRASTS = (
    ("value_matched", "frozen_rule"),
    ("value_matched", "health_rule_matched"),
    ("value_matched", "linucb_matched"),
    ("value_matched", "v5_q_matched"),
    ("value_matched", "v5_dqn_matched"),
    ("value_matched", "uniform_matched"),
    ("value", "frozen_rule"),
    ("value", "always_fuse"),
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def digest(path, *, canonical=False):
    data = path.read_bytes()
    if canonical:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def validate_config(config):
    if config["frozen_rule"] != RULE_TEXT:
        raise ValueError("The V5 contextual rule must remain frozen")
    splits = config["split"]
    if set(splits) != {"train", "validation", "test"}:
        raise ValueError("Expected three splits")
    ids = {key: list(range(value["first"], value["first"] + value["count"])) for key, value in splits.items()}
    allocated = [scene_id for split in ids.values() for scene_id in split]
    if min(allocated, default=0) < 620000 or len(set(allocated)) != len(allocated):
        raise ValueError("Splits must be disjoint and in the V5.1 reserved range")
    if any(not ids[name] for name in ids):
        raise ValueError("Every split must be nonempty")
    if config["scope"] == "final" and any(len(values) % len(DESIGN) for values in ids.values()):
        raise ValueError("Final split sizes must be multiples of the visibility design")
    prices = config["announced_price_units"]
    delays = config["announced_delay_s"]
    if len(prices) != 2 or len(set(prices)) != 2 or len(delays) != 2 or min(*prices, *delays) <= 0:
        raise ValueError("Expected two distinct prices and two positive delays")
    if len(config["fit_seeds"]) != 3 or len(set(config["fit_seeds"])) != 3:
        raise ValueError("Expected three distinct fit seeds")
    return ids


def freeze_legacy():
    protocol = read(LEGACY / "protocol.json")
    groups = {}
    verified = {}
    for family, stem in (("v5_q", "selector"), ("v5_dqn", "dqn")):
        groups[family] = []
        for seed in range(3):
            name = f"{stem}_seed{seed}.json"
            path = LEGACY / name
            sha = digest(path)
            if sha != protocol["checkpoint_sha256"][name]:
                raise ValueError(f"V5 checkpoint changed: {name}")
            verified[name] = sha
            groups[family].append(read(path))
    v5_rows = (json.loads(row) for row in (LEGACY / "test_rollouts.jsonl").read_text(encoding="utf-8").splitlines())
    agreements = Counter()
    seen = Counter()
    for row in v5_rows:
        if row["method"] in {"rl", "dqn_costly_features"}:
            obs = Observation(row["target"], tuple(det["pixels"] for det in row["fixed"]), 0, 0.1)
            seen[row["method"]] += 1
            if frozen_rule(obs) == bool(row["views_requested"]):
                agreements[row["method"]] += 1
    if seen != {"rl": 96, "dqn_costly_features": 96} or seen != agreements:
        raise ValueError("The frozen rule no longer agrees with the V5 reference")
    return groups, {"rule_text": RULE_TEXT, "v5_checkpoints": verified, "v5_agreements": dict(agreements)}


def collect(task, cases, packets, output, label):
    rows = []
    with output.open("w", encoding="utf-8", newline="\n") as file:
        for index, (case, packet) in enumerate(zip(cases, packets)):
            fixed, obs, reset_s, fixed_s = packet
            result = complete_pair(task, case, fixed, (reset_s, fixed_s))
            result["observation"] = asdict(obs)
            file.write(json.dumps(result, allow_nan=False) + "\n")
            file.flush()
            rows.append(result)
            if (index + 1) % 8 == 0 or index + 1 == len(cases):
                print(f"{label} physics {index + 1}/{len(cases)}", flush=True)
    return rows


def scenarios(scene_ids, config):
    rng = np.random.default_rng(np.random.SeedSequence([config["sensor_seed"], scene_ids[0], 91]))
    return [scenario(scene_ids[index], int(index), config) for index in rng.permutation(len(scene_ids))]


def guarantees(task, cases):
    controls = []
    for case in cases[:2]:
        scene = case.scene
        pass_outcome = task.rollout(scene, scene.positions[scene.target])
        wrong_outcome = task.rollout(scene, scene.positions[1 - scene.target])
        abstain = task.rollout(scene, None)
        if not pass_outcome["physical_success"] or wrong_outcome["physical_success"] or abstain["physical_success"]:
            raise ValueError("The physical success control failed")
        controls.append({
            "scene_id": scene.scene_id, "correct_target": pass_outcome,
            "wrong_target": wrong_outcome, "abstain": abstain,
        })
    return controls


def train_models(observations, rows, config):
    outcomes = np.array([[action["rollout"]["physical_success"] for action in row["alternatives"]] for row in rows], dtype=float)
    models = []
    for seed in config["fit_seeds"]:
        rng = np.random.default_rng(seed)
        sample = rng.integers(len(rows), size=len(rows))
        value = fit_value(observations, outcomes, sample, config["value_ridge"])
        linucb, actions = fit_linucb(observations, outcomes, sample, config["linucb_alpha"], rng)
        models.append({
            "seed": seed, "sample_scene_ids": [rows[i]["scene_id"] for i in sample],
            "value_coefficients": value.tolist(), "linucb_coefficients": linucb.tolist(),
            "paired_feedback_count": 2 * len(sample), "linucb_selected_arms": actions,
        })
    return models


def decision_plan(observations, models, legacy):
    """Plan all decisions from minimal observations before test wrist reads."""

    all_plans = []
    for index, model in enumerate(models):
        rng = np.random.default_rng(model["seed"] + 2000)
        order = rng.permutation(len(observations)).tolist()
        scorers = {
            "fixed": lambda obs: -1., "always_fuse": lambda obs: 1.,
            "frozen_rule": lambda obs: 1. if frozen_rule(obs) else -1.,
            "health_rule": health_rule, "uniform": lambda obs: 0.,
            "value": partial(value_score, weights=np.array(model["value_coefficients"])),
            "linucb": partial(linucb_score, weights=np.array(model["linucb_coefficients"])),
            "v5_q": partial(legacy_score, checkpoint=legacy["v5_q"][index]),
            "v5_dqn": partial(legacy_score, checkpoint=legacy["v5_dqn"][index]),
        }
        for method, scorer in scorers.items():
            start = perf_counter()
            scores = [scorer(obs) for obs in observations]
            score_wall_s = (perf_counter() - start) / len(observations)
            if method != "uniform":
                all_plans.append({
                    "seed": model["seed"], "method": method,
                    "decisions": [value > 0 for value in scores],
                    "scores": scores, "decision_wall_s_per_scene": score_wall_s,
                })
            if method in MATCHED:
                start = perf_counter()
                decisions = price_matched(observations, scores, order)
                rank_s = (perf_counter() - start) / len(observations)
                all_plans.append({
                    "seed": model["seed"], "method": method + "_matched",
                    "decisions": decisions, "scores": scores,
                    "decision_wall_s_per_scene": score_wall_s + rank_s,
                })
    return all_plans


def policy_rows(plans, pairs):
    rows = []
    for plan in plans:
        for pair, ask, score in zip(pairs, plan["decisions"], plan["scores"]):
            observed = pair["alternatives"][int(ask)]
            rows.append({
                "seed": plan["seed"], "method": plan["method"], "scene_id": pair["scene_id"],
                "price": pair["observation"]["price"], "ask": ask, "score": score,
                "physical_success": observed["rollout"]["physical_success"],
                "failure_stage": observed["rollout"]["failure_stage"],
                "cost": observed["observed_acquisition_cost"],
                "utility": int(observed["rollout"]["physical_success"]) - observed["observed_acquisition_cost"],
                "total_wall_s": observed["assembled_total_wall_s"] + plan["decision_wall_s_per_scene"],
                "sim_task_plus_announced_delay_s": observed["sim_task_plus_announced_delay_s"],
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=["smoke", "run"])
    parser.add_argument("--config", type=Path, default=ROOT / "configs/v51/view_protocol.json")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    config = read(args.config)
    output = args.out or ROOT / ("artifacts/v51/view-smoke" if args.profile == "smoke" else "results/v51/view")
    if args.profile == "smoke":
        config["scope"] = "smoke"
        config["split"] = {
            "train": {"first": 626000, "count": 8},
            "validation": {"first": 626100, "count": 4},
            "test": {"first": 626200, "count": 8},
        }
        config["bootstrap_draws"] = 100
    ids = validate_config(config)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Use an empty output directory: {output}")
    legacy, frozen = freeze_legacy()
    frozen.update({
        "utc": datetime.now(timezone.utc).isoformat(),
        "files": {
            name: digest(Path(__file__).with_name(name), canonical=True)
            for name in ("view.py", "view_policy.py", "view_scene.py", "view_stats.py")
        },
        "config": config,
    })
    dump(output / "frozen_rule.json", frozen)
    host = {"platform": platform.platform(), "python": platform.python_version(),
            "numpy": np.__version__, "mujoco": mujoco.__version__}
    with Task() as task:
        collected = {}
        for label in ("train", "validation"):
            cases = scenarios(ids[label], config)
            if label == "validation":
                dump(output / "physical_controls.json", guarantees(task, cases))
            packets = [capture_fixed(task, case) for case in cases]
            pairs = collect(task, cases, packets, output / f"{label}_pairs.jsonl", label)
            collected[label] = (pairs, [packet[1] for packet in packets])
        train_pairs, train_obs = collected["train"]
        validation_pairs, validation_obs = collected["validation"]
        models = train_models(train_obs, train_pairs, config)
        dump(output / "checkpoints.json", models)
        dump(output / "validation_policies.json", policy_rows(decision_plan(validation_obs, models, legacy), validation_pairs))
        dump(output / "frozen_test_protocol.json", {
            "utc": datetime.now(timezone.utc).isoformat(), "config": config, "host": host,
            "frozen_rule_sha256": digest(output / "frozen_rule.json", canonical=True),
            "checkpoint_sha256": digest(output / "checkpoints.json", canonical=True),
            "available_to_selector": list(Observation.__slots__),
            "primary_contrast": config["primary_contrast"],
            "training_unique_rollout_calls": sum(row["unique_rollout_calls"] for row in train_pairs),
            "physical_controls": 6,
        })
        test_cases = scenarios(ids["test"], config)
        fixed_packets = [capture_fixed(task, case) for case in test_cases]
        test_observations = [packet[1] for packet in fixed_packets]
        plans = decision_plan(test_observations, models, legacy)
        dump(output / "decisions_before_wrist.json", plans)
        test_pairs = collect(task, test_cases, fixed_packets, output / "test_pairs.jsonl", "test")
    selected = policy_rows(plans, test_pairs)
    dump(output / "test_policies.json", selected)
    from .view_stats import summarize
    summary = summarize(test_pairs, selected, config)
    dump(output / "summary.json", summary)
    print(json.dumps({
        "physical_work": summary["physical_work"],
        "successes_and_requests": {method: [item["successes"], item["requests"]]
                                   for method, item in summary["methods"].items()},
    }), flush=True)


if __name__ == "__main__":
    main()
