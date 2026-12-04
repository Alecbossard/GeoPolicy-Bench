"""Verify V5.1 view protocol identity and the realized price-matched decisions."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path, canonical=True):
    data = path.read_bytes()
    if canonical:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(directory):
    protocol = read(directory / "frozen_test_protocol.json")
    frozen = read(directory / "frozen_rule.json")
    require(datetime.fromisoformat(frozen["utc"]) < datetime.fromisoformat(protocol["utc"]),
            "The reference rule must be frozen before the test protocol")
    require(digest(directory / "frozen_rule.json") == protocol["frozen_rule_sha256"],
            "Frozen rule hash mismatch")
    require(digest(directory / "checkpoints.json") == protocol["checkpoint_sha256"],
            "Checkpoint hash mismatch")
    for filename, match in frozen["v5_checkpoints"].items():
        require(digest(ROOT / "results/v5/sequential" / filename, canonical=False) == match,
                f"Legacy checkpoint changed: {filename}")
    for filename, match in frozen["files"].items():
        require(digest(ROOT / "src/geopolicy_v51" / filename) == match,
                f"Frozen source changed: {filename}")
    require(protocol["config"] == frozen["config"], "Protocol config changed")
    available = {"target", "pixel_support", "wrist_probe", "price"}
    require(set(protocol["available_to_selector"]) == available, "Unexpected selector inputs")

    split_ids = {}
    captured = {}
    for split, selection in protocol["config"]["split"].items():
        path = directory / f"{split}_pairs.jsonl"
        with path.open(encoding="utf-8") as file:
            split_records = [json.loads(row) for row in file]
        split_ids[split] = {row["scene_id"] for row in split_records}
        require(split_ids[split] == set(range(selection["first"], selection["first"] + selection["count"])),
                f"Unexpected scene split: {split}")
        require(len(split_records) == len(split_ids[split]), f"Repeated physical scene: {split}")
        captured[split] = split_records
    require(len(set.union(*split_ids.values())) == sum(len(ids) for ids in split_ids.values()), "Scene leakage")
    pairs = captured["test"]
    plans = read(directory / "decisions_before_wrist.json")
    rows = read(directory / "test_policies.json")
    index = {(row["seed"], row["method"], row["scene_id"]): row for row in rows}
    methods = {
        "fixed", "always_fuse", "frozen_rule", "v5_q", "v5_dqn", "health_rule",
        "linucb", "value", "value_matched", "linucb_matched", "health_rule_matched",
        "v5_q_matched", "v5_dqn_matched", "uniform_matched",
    }
    seeds = protocol["config"]["fit_seeds"]
    expected_plans = {(seed, method) for seed in seeds for method in methods}
    require(len(plans) == len(expected_plans)
            and {(plan["seed"], plan["method"]) for plan in plans} == expected_plans,
            "Incomplete frozen method and seed grid")
    require(set(index) == {(seed, method, scene) for seed, method in expected_plans
                           for scene in split_ids["test"]} and len(index) == len(rows),
            "Incomplete decision matrix")

    counts = defaultdict(Counter)
    observed_methods = defaultdict(list)
    for plan in plans:
        require(len(plan["decisions"]) == len(pairs), "Incomplete pre-acquisition plan")
        for i, pair in enumerate(pairs):
            observed = pair["observation"]
            require(set(observed) == available, "Unexpected feature leakage in an observation")
            key = plan["seed"], plan["method"], pair["scene_id"]
            realized = index[key]
            ask = plan["decisions"][i]
            require(type(ask) is bool, "Non-binary acquisition decision")
            require(realized["ask"] == ask, "Realized decision differs from the pre-acquisition decision")
            branch = pair["alternatives"][int(ask)]
            require(realized["physical_success"] == branch["rollout"]["physical_success"]
                    and realized["cost"] == branch["observed_acquisition_cost"],
                    "Realized outcome does not match the preselected physical branch")
            counts[plan["seed"], plan["method"]][observed["price"]] += int(ask)
            observed_methods[plan["method"]].append(realized)
    for key, tally in counts.items():
        seed, method = key
        if method.endswith("_matched"):
            require(tally == counts[seed, "frozen_rule"], f"View/price budget mismatch: {key}")

    summary = read(directory / "summary.json")
    require(set(summary["methods"]) == methods, "Summary differs from the frozen methods")
    require(summary["physical_work"] == {
        "held_out_scenes": len(pairs), "seeds": seeds, "policy_rows": len(rows),
        "unique_rollout_calls": sum(pair["unique_rollout_calls"] for pair in pairs),
        "nonempty_rollout_calls": sum(pair["nonempty_rollout_calls"] for pair in pairs),
    }, "Summary rollout accounting differs")
    for method, observed in observed_methods.items():
        published = summary["methods"][method]
        require((published["n"], published["successes"], published["requests"], published["cost_units"])
                == (len(observed), sum(row["physical_success"] for row in observed),
                    sum(row["ask"] for row in observed), math.fsum(row["cost"] for row in observed)),
                f"Summary outcomes differ for {method}")

    effective_contexts = defaultdict(list)
    for pair in pairs:
        obs = pair["observation"]
        support = obs["pixel_support"]
        target = obs["target"]
        feature_key = (support[target] == 0, support[1-target] > 0, obs["wrist_probe"],
                       min(support[target] / 200, 1), min(support[1-target] / 200, 1), obs["price"])
        effective_contexts[feature_key].append(pair)
    mixed = [
        {"observable_inputs": list(features), "scene_ids": [row["scene_id"] for row in items],
         "poignet_utilisable": [row["latent_visibility"]["wrist_usable"] for row in items],
         "placements_avec_fusion": [row["alternatives"][1]["rollout"]["physical_success"] for row in items]}
        for features, items in effective_contexts.items()
        if len({row["latent_visibility"]["wrist_usable"] for row in items}) == 2
    ]
    return {
        "protocol_and_sources_verified": True,
        "decisions_and_budgets_verified": len(rows),
        "captured_unique_scene_count": {split: len(records) for split, records in captured.items()},
        "exact_effective_contexts_with_different_latent_wrist": mixed,
        "observable_inputs_order": ["target_missing", "distractor_visible", "wrist_probe",
                                    "scaled_target_pixels", "scaled_distractor_pixels", "price"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "results/v51/view")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(verify(args.directory), indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8", newline="\n")
    print(result)


if __name__ == "__main__":
    main()
