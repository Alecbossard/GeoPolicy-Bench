"""Recompute paired, cost-matched estimates from released V5.1 records."""

import argparse
from collections import defaultdict
import json
from math import fsum
from pathlib import Path

import numpy as np


METRICS = ("physical_success", "cost", "utility", "total_wall_s")


def metric_summary(rows):
    n = len(rows)
    return {
        "n": n,
        "successes": sum(row["physical_success"] for row in rows),
        "requests": sum(row["ask"] for row in rows),
        "cost_units": fsum(row["cost"] for row in rows),
        "mean_utility": float(np.mean([row["utility"] for row in rows])),
        "median_total_wall_s": float(np.median([row["total_wall_s"] for row in rows])),
        "mean_total_wall_s": float(np.mean([row["total_wall_s"] for row in rows])),
        "mean_sim_plus_announced_delay_s": float(np.mean([row["sim_task_plus_announced_delay_s"] for row in rows])),
    }


def observables(pair):
    obs = pair["observation"]
    target, support = obs["target"], obs["pixel_support"]
    return (bool(support[target]), bool(support[1 - target]), obs["wrist_probe"], obs["price"])


def verify_coverage(pairs, rows, maps, seeds, methods):
    scene_ids = {row["scene_id"] for row in pairs}
    if len(scene_ids) != len(pairs) or len(maps) != len(rows):
        raise ValueError("Duplicate physical scene or policy decision")
    if len(rows) != len(scene_ids) * len(seeds) * len(methods):
        raise ValueError("Incomplete paired policy rows")
    price_strata = defaultdict(list)
    for pair in pairs:
        price_strata[pair["observation"]["price"]].append(pair["scene_id"])
    for seed in seeds:
        for scene in scene_ids:
            if any((method, seed, scene) not in maps for method in methods):
                raise ValueError("Unmatched method, seed or scene")
        for method in methods:
            if method.endswith("_matched"):
                for strat_ids in price_strata.values():
                    ask = sum(maps[method, seed, scene]["ask"] for scene in strat_ids)
                    budget = sum(maps["frozen_rule", seed, scene]["ask"] for scene in strat_ids)
                    if ask != budget:
                        raise ValueError(f"{method} violates its price-specific budget")


def ambiguity_summary(pairs):
    groups = defaultdict(list)
    exact = defaultdict(list)
    for pair in pairs:
        obs = pair["observation"]
        groups[observables(pair)].append(pair)
        exact[obs["target"], tuple(obs["pixel_support"]), obs["wrist_probe"], obs["price"]].append(pair)
    rows = []
    for key, group in sorted(groups.items()):
        fixed = [row["alternatives"][0]["rollout"]["physical_success"] for row in group]
        wrist = [row["alternatives"][1]["rollout"]["physical_success"] for row in group]
        rows.append({
            "target_visible": key[0], "distractor_visible": key[1],
            "wrist_probe": key[2], "price": key[3], "n": len(group),
            "wrist_usable": sum(row["latent_visibility"]["wrist_usable"] for row in group),
            "fixed_successes": sum(fixed), "fusion_successes": sum(wrist),
            "rescues": sum(after and not before for before, after in zip(fixed, wrist)),
            "harms": sum(before and not after for before, after in zip(fixed, wrist)),
        })

    def mixed(groups):
        return sum(
            len({p["latent_visibility"]["wrist_usable"] for p in group}) == 2
            for group in groups.values()
        )

    return {"by_observable_stratum": rows, "mixed_coarse_groups": mixed(groups),
            "mixed_exact_observation_groups": mixed(exact)}


def summarize(pairs, rows, config):
    from .view import CONTRASTS

    scenes = [pair["scene_id"] for pair in pairs]
    seeds = config["fit_seeds"]
    methods = sorted({row["method"] for row in rows})
    maps = {(row["method"], row["seed"], row["scene_id"]): row for row in rows}
    verify_coverage(pairs, rows, maps, seeds, methods)
    by_method = {}
    strata = defaultdict(list)
    for idx, pair in enumerate(pairs):
        strata[observables(pair)].append(idx)
    for method in methods:
        group = [row for row in rows if row["method"] == method]
        by_method[method] = metric_summary(group)
        by_method[method]["by_seed"] = {
            str(seed): metric_summary([row for row in group if row["seed"] == seed])
            for seed in seeds
        }
        by_method[method]["by_price"] = {
            str(price): metric_summary([row for row in group if row["price"] == price])
            for price in config["announced_price_units"] if any(row["price"] == price for row in group)
        }

    rng = np.random.default_rng(config["bootstrap_seed"])
    count = config["bootstrap_draws"]
    sampled_seeds = rng.integers(len(seeds), size=(count, len(seeds)))
    sampled_scenes = np.concatenate([
        rng.choice(indices, size=(count, len(indices)), replace=True) for indices in strata.values()
    ], axis=1)
    contrasts = {}
    for first, reference in CONTRASTS:
        metrics = {}
        for metric in METRICS:
            delta = np.array([
                [float(maps[first, seed, scene][metric]) - float(maps[reference, seed, scene][metric]) for scene in scenes]
                for seed in seeds
            ])
            samples = delta[sampled_seeds[:, :, None], sampled_scenes[:, None, :]].mean(axis=(1, 2))
            metrics[metric] = {
                "mean_delta": float(delta.mean()),
                "interval_95": np.quantile(samples, [.025, .975]).tolist(),
            }
        contrasts[f"{first}_minus_{reference}"] = metrics

    return {
        "physical_work": {
            "held_out_scenes": len(scenes), "seeds": seeds,
            "policy_rows": len(rows),
            "unique_rollout_calls": sum(row["unique_rollout_calls"] for row in pairs),
            "nonempty_rollout_calls": sum(row["nonempty_rollout_calls"] for row in pairs),
        },
        "methods": by_method, "ambiguity": ambiguity_summary(pairs), "paired_contrasts": contrasts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    protocol = json.loads((args.directory / "frozen_test_protocol.json").read_text(encoding="utf-8"))
    rows = json.loads((args.directory / "test_policies.json").read_text(encoding="utf-8"))
    with (args.directory / "test_pairs.jsonl").open(encoding="utf-8") as file:
        paired = [json.loads(row) for row in file]
    stats = summarize(paired, rows, protocol["config"])
    expected = json.loads((args.directory / "summary.json").read_text(encoding="utf-8"))
    if stats != expected:
        raise ValueError("Stored table differs from the computed estimates")
    print(json.dumps({"statistics_verified": True, **stats["physical_work"]}))


if __name__ == "__main__":
    main()
