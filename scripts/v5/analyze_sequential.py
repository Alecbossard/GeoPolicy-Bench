"""Recompute the paired V5 view-selection estimates from final raw rollouts."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import median


def load_rollouts(path):
    payload = path.read_bytes()
    rows = [json.loads(line) for line in payload.splitlines() if line.strip()]
    return rows, hashlib.sha256(payload.replace(b"\r\n", b"\n")).hexdigest()


def index_rollouts(rows):
    methods = defaultdict(dict)
    scene_conditions = {}
    for row in rows:
        key = (row["seed"], row["scene_id"])
        method = row["method"]
        condition = row["condition"]
        if scene_conditions.setdefault(row["scene_id"], condition) != condition:
            raise ValueError(f"Different conditions for scene {row['scene_id']}")
        if key in methods[method]:
            raise ValueError(f"Duplicate rollout {method}/{key}")
        if type(row["physical_success"]) is not bool or row["views_requested"] not in (0, 1):
            raise ValueError(f"Invalid outcome or wrist count {method}/{key}")
        for field in ("wall_s", "sim_time_s", "perception_s"):
            if not math.isfinite(row[field]) or row[field] < 0:
                raise ValueError(f"Invalid {field} in {method}/{key}")
        methods[method][key] = row

    required = {"fixed", "always_fuse", "heuristic", "rl", "dqn_costly_features",
                "random_equal_budget", "heuristic_equal_budget"}
    if not required.issubset(methods):
        raise ValueError(f"Missing methods: {sorted(required - methods.keys())}")
    seeds = sorted({seed for seed, _ in methods["rl"]})
    scenes = sorted(scene_conditions)
    expected = {(seed, scene) for seed in seeds for scene in scenes}
    for method, records in methods.items():
        if records.keys() != expected:
            raise ValueError(f"Incomplete paired grid for {method}")

    for method, limit in (("fixed", 0), ("always_fuse", 1)):
        if any(row["views_requested"] != limit for row in methods[method].values()):
            raise ValueError(f"Unexpected wrist count for {method}")
    for seed in seeds:
        counts = {
            method: sum(methods[method][seed, scene]["views_requested"] for scene in scenes)
            for method in ("rl", "random_equal_budget", "heuristic_equal_budget")
        }
        if len(set(counts.values())) != 1:
            raise ValueError(f"Unequal view budgets for seed {seed}: {counts}")
    return methods, seeds, scene_conditions


def cell(records):
    count = len(records)
    return {
        "rollouts": count,
        "successes": sum(row["physical_success"] for row in records),
        "wrist_views": sum(row["views_requested"] for row in records),
        "wall_median_s": median(row["wall_s"] for row in records),
        "simulation_median_s": median(row["sim_time_s"] for row in records),
        "perception_median_s": median(row["perception_s"] for row in records),
        "mean_reward": math.fsum(row["reward"] for row in records) / count,
        "failures": dict(sorted(Counter(
            row["failure_stage"] for row in records if not row["physical_success"]
        ).items())),
    }


def quantile(sorted_values, probability):
    index = (len(sorted_values) - 1) * probability
    before, after = math.floor(index), math.ceil(index)
    return sorted_values[before] + (index - before) * (sorted_values[after] - sorted_values[before])


def contrast(first, second, samples, metric):
    differences = {key: first[key][metric] - second[key][metric] for key in first}
    deltas = sorted(math.fsum(differences[key] for key in sample) / len(sample) for sample in samples)
    return {
        "estimate": math.fsum(differences.values()) / len(differences),
        "interval95": [quantile(deltas, 0.025), quantile(deltas, 0.975)],
    }


def diagnostics(methods, scenes):
    fixed = defaultdict(list)
    wrist = defaultdict(list)
    for records in methods.values():
        for (_, scene_id), row in records.items():
            fixed[scene_id].append(row["fixed"])
            if row["wrist"] is not None:
                wrist[scene_id].append(row["wrist"])
    tabular = list(methods["rl"].values())
    matches_rule = sum(
        row["views_requested"] == (
            row["fixed"][row["target"]]["pixels"] == 0
            and row["fixed"][1 - row["target"]]["pixels"] > 0
        )
        for row in tabular
    )
    fusion = methods["always_fuse"]
    paired_success = [row for key, row in methods["rl"].items()
                      if row["physical_success"] and fusion[key]["physical_success"]]
    return {
        "scenes_with_inconsistent_fixed_packet": [
            scene for scene in sorted(scenes) if any(packet != fixed[scene][0] for packet in fixed[scene])
        ],
        "scenes_with_inconsistent_requested_wrist_packet": [
            scene for scene in sorted(scenes) if any(packet != wrist[scene][0] for packet in wrist[scene])
        ],
        "post_hoc_contextual_rule_matches": matches_rule,
        "post_hoc_contextual_rule_decisions": len(tabular),
        "rl_and_always_fuse_successes": len(paired_success),
        "rl_and_always_fuse_success_wall_median_difference_s": median([
            row["wall_s"] - fusion[row["seed"], row["scene_id"]]["wall_s"] for row in paired_success
        ]) if paired_success else None,
    }


def summarize(rows, n_bootstrap=4000):
    if n_bootstrap < 1:
        raise ValueError("Bootstrap draw count must be positive")
    methods, seeds, scene_conditions = index_rollouts(rows)
    strata = defaultdict(list)
    for scene, condition in sorted(scene_conditions.items()):
        strata[condition].append(scene)
    strata = dict(sorted(strata.items()))
    rng = random.Random(20261203)
    samples = []
    for _ in range(n_bootstrap):
        seed_draw = rng.choices(seeds, k=len(seeds))
        scene_draw = [
            scene for group in strata.values() for scene in rng.choices(group, k=len(group))
        ]
        samples.append([(seed, scene) for seed in seed_draw for scene in scene_draw])
    arms = {}
    contrasts = {}
    for method, records in sorted(methods.items()):
        arms[method] = {
            "overall": cell(list(records.values())),
            "by_condition": {
                condition: cell([records[seed, scene] for seed in seeds for scene in group])
                for condition, group in strata.items()
            },
            "by_seed": {str(seed): cell([records[seed, scene] for scene in scene_conditions])
                        for seed in seeds},
        }
        if method != "rl":
            contrasts[f"rl_minus_{method}"] = {
                metric: contrast(methods["rl"], records, samples, metric)
                for metric in ("physical_success", "views_requested", "wall_s", "perception_s")
            }
    cost_sensitivity = {
        str(cost): {
            method: (arm["overall"]["successes"] - cost * arm["overall"]["wrist_views"])
            / arm["overall"]["rollouts"]
            for method, arm in arms.items()
        }
        for cost in (0.0, 0.05, 0.1, 0.25, 0.5, 1.0)
    }
    return {
        "scene_ids_by_condition": strata,
        "seeds": seeds,
        "bootstrap_draws": n_bootstrap,
        "methods": arms,
        "contrasts": contrasts,
        "fixed_policy_cost_sensitivity": cost_sensitivity,
        "diagnostics": diagnostics(methods, scene_conditions),
    }


def plot(summary, path):
    import matplotlib.pyplot as plt
    import numpy as np

    arms = summary["methods"]
    condition_labels = {
        "nominal": "Nominal", "fixed_partial": "Fixed partial",
        "fixed_blocked": "Fixed blackout", "both_blocked": "Both blackout",
    }
    observed = summary["scene_ids_by_condition"]
    conditions = [condition for condition in condition_labels if condition in observed]
    conditions += sorted(set(observed) - set(conditions))
    labels = {
        "fixed": "Fixed", "always_fuse": "Always fuse", "heuristic": "Heuristic",
        "dqn_costly_features": "DQN", "rl": "RL",
        "heuristic_equal_budget": "Heuristic · matched",
        "random_equal_budget": "Random · matched",
    }
    methods = [method for method in labels if method in arms]
    methods += sorted(set(arms) - set(methods))

    def percentage(method, condition, key):
        cell = arms[method]["by_condition"][condition]
        return 100 * cell[key] / cell["rollouts"]

    def matrix(key):
        return np.array([[percentage(m, c, key) for c in conditions] for m in methods])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True)
    for ax, title, values, colors in zip(
        axes, ("Stable placement (%)", "Wrist camera requested (%)"),
        (matrix("successes"), matrix("wrist_views")), ("Blues", "Purples")
    ):
        ax.imshow(values, vmin=0, vmax=100, cmap=colors, aspect="auto")
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xticks(range(len(conditions)), [condition_labels.get(c, c) for c in conditions])
        ax.set_yticks(range(len(methods)), [labels.get(m, m) for m in methods])
        for (row, column), value in np.ndenumerate(values):
            ax.text(column, row, f"{value:.1f}".removesuffix(".0"), ha="center", va="center",
                    color="white" if value >= 55 else "black")
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.savefig(path, dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", type=Path,
                        default=Path("results/v5/sequential/test_rollouts.jsonl"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    rows, sha256 = load_rollouts(args.rollouts)
    summary = {"canonical_rollout_sha256": sha256, **summarize(rows)}
    formatted = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(formatted, encoding="utf-8", newline="\n")
    else:
        print(formatted, end="")
    if args.figure:
        plot(summary, args.figure)


if __name__ == "__main__":
    main()
