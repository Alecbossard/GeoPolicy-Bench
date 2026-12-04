"""Fit and test the value of an optional RGB-D observation under sensor noise."""

import argparse
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from geopolicy_v5.selector import fuse
from geopolicy_v5.task import Task, scene


ROOT = Path(__file__).resolve().parents[2]
METHODS = ("fixed", "always_fuse", "frozen_v5", "diagnostic_v51", "informed", "linear", "quadratic")


@dataclass(frozen=True, slots=True)
class Context:
    target_support: int
    distractor_support: int
    fixed_error_proxy_m: float
    wrist_health: float
    wrist_clearance: float
    price: float


def write(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(value, out, indent=2, allow_nan=False)
        out.write("\n")


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def measurement(task, scene_id, config):
    rng = np.random.default_rng(np.random.SeedSequence([config["geometry_seed"], scene_id]))
    spec = replace(scene(scene_id), target=int(rng.integers(2)), condition="nominal")
    task.reset(spec)
    started = perf_counter()
    fixed = task.observe(spec, "fixed")
    arm = fixed[spec.target]
    theta = rng.uniform(0, 2 * np.pi)
    bias = rng.uniform(0, 0.05)
    position_error = np.array([np.cos(theta), np.sin(theta), 0]) * bias
    proxy = float(np.clip(bias + rng.normal(0, 0.01), 0, 0.06))
    health, clearance = (float(value) for value in rng.uniform(0, 1, 2))
    # These are noisy telemetry covariates sampled before rendering the optional view.
    # Wrist return is an independent draw conditional on them, never given to the policy.
    usable = bool(rng.random() < 0.08 + 0.84 * health * clearance)
    if arm["pixels"]:
        arm["xyz"] = (np.asarray(arm["xyz"]) + position_error).tolist()
    for candidate in fixed:
        if rng.random() < 0.20:
            candidate.update(pixels=0, xyz=None)
    price = float(config["price_units"][scene_id % len(config["price_units"])])
    observation = Context(
        arm["pixels"], fixed[1 - spec.target]["pixels"], proxy, health, clearance, price)
    return spec, observation, fixed, usable, perf_counter() - started


def paired_outcomes(task, measurements, path, split):
    rows = []
    with path.open("x", encoding="utf-8", newline="\n") as file:
        for spec, obs, fixed, usable, fixed_s in measurements:
            task.reset(spec)
            started = perf_counter()
            wrist = task.observe(spec, "wrist") if usable else None
            wrist_s = perf_counter() - started
            picks = (fuse(fixed, None, spec.target), fuse(fixed, wrist, spec.target))
            found = {}
            branches = []
            for acquired, pick in enumerate(picks):
                key = None if pick is None else tuple(pick)
                if key not in found:
                    task.reset(spec)
                    found[key] = task.rollout(spec, pick)
                outcome = found[key]
                branches.append({
                    "placement": outcome["physical_success"], "stage": outcome["failure_stage"],
                    "sim_time_s": outcome["sim_time_s"], "pick": pick,
                    "elapsed_wall_s": fixed_s + outcome["wall_s"] + acquired * wrist_s,
                })
            row = {"scene_id": spec.scene_id, "context": asdict(obs), "latent_wrist_usable": usable,
                   "branches": branches, "distinct_rollouts": len(found)}
            rows.append(row)
            file.write(json.dumps(row, allow_nan=False) + "\n")
            file.flush()
            if len(rows) % 8 == 0:
                print(f"{split} {len(rows)}/{len(measurements)} paired scenes", flush=True)
    return rows


def features(observations, kind):
    values = np.array([
        [float(not obs.target_support), float(bool(obs.distractor_support)),
         min(obs.target_support / 200, 1), obs.fixed_error_proxy_m / 0.06,
         obs.wrist_health, obs.wrist_clearance]
        for obs in observations
    ])
    cols = [np.ones(len(values)), *values.T]
    if kind == "quadratic":
        cols.extend(values[:, i] * values[:, j] for i, j in itertools.combinations_with_replacement(range(6), 2))
    return np.column_stack(cols)


def heuristic_scores(observations):
    informed = []
    for obs in observations:
        lack_of_confidence = max(float(not obs.target_support), min(obs.fixed_error_proxy_m / 0.035, 1))
        informed.append(lack_of_confidence * obs.wrist_health * obs.wrist_clearance - obs.price)
    return {
        "frozen_v5": [float(not obs.target_support and obs.distractor_support > 0) for obs in observations],
        "diagnostic_v51": [
            float(not obs.target_support) * (0.75 if obs.wrist_health >= 0.5 else 0.25) - obs.price
            for obs in observations
        ],
        "informed": informed,
    }


def allocate(observations, scores, fraction, tie_break):
    decisions = np.zeros(len(observations), dtype=bool)
    for price in sorted({obs.price for obs in observations}):
        order = sorted((i for i, obs in enumerate(observations) if obs.price == price),
                       key=lambda i: (-scores[i], tie_break[i]))
        decisions[order[:int(fraction * len(order))]] = True
    return decisions


def placements(rows):
    return np.array([[branch["placement"] for branch in row["branches"]] for row in rows], dtype=float)


def fit_models(train, validation, config):
    train_obs = [Context(**row["context"]) for row in train]
    validation_obs = [Context(**row["context"]) for row in validation]
    y = placements(train)
    valid_y = placements(validation)
    prices = np.array([obs.price for obs in validation_obs])
    models = []
    for seed in config["fit_seeds"]:
        rng = np.random.default_rng(seed)
        ids = rng.integers(len(train), size=len(train))
        ties = rng.permutation(len(validation))
        weights = {}
        for kind in ("linear", "quadratic"):
            train_x = features(train_obs, kind)[ids]
            valid_x = features(validation_obs, kind)
            utility = []
            for ridge in config["ridge_penalties"]:
                penalty = ridge * np.eye(train_x.shape[1])
                penalty[0, 0] = 0
                beta = np.linalg.solve(train_x.T @ train_x + penalty, train_x.T @ (y[ids, 1] - y[ids, 0]))
                scores = np.clip(valid_x @ beta, -1, 1) - prices
                ask = allocate(validation_obs, scores, config["price_budget_fraction"], ties)
                score = np.mean(valid_y[np.arange(len(validation)), ask.astype(int)] - ask * prices)
                utility.append((float(score), ridge, beta.tolist()))
            metric, ridge, beta = max(utility, key=lambda item: (item[0], item[1]))
            weights[kind] = {"validation_mean_utility": metric, "ridge": ridge, "beta": beta}
        models.append({"seed": seed, "weights": weights})
    return models


def decide(observations, models, fraction):
    prices = np.array([obs.price for obs in observations])
    plans = []
    for model in models:
        ties = np.random.default_rng(model["seed"] + 1000).permutation(len(observations))
        scores = heuristic_scores(observations)
        for kind, fitted in model["weights"].items():
            scores[kind] = np.clip(features(observations, kind) @ fitted["beta"], -1, 1) - prices
        decisions = {method: allocate(observations, rank, fraction, ties).tolist()
                     for method, rank in scores.items()}
        plans.append({"seed": model["seed"], "decisions": {
            "fixed": [False] * len(observations), "always_fuse": [True] * len(observations), **decisions
        }})
    return plans


def summarize(plans, rows, config):
    outcome = placements(rows)
    price = np.array([row["context"]["price"] for row in rows])
    metrics, per_method = {}, {}
    for method in METHODS:
        ask = np.array([plan["decisions"][method] for plan in plans], dtype=bool)
        success = np.where(ask, outcome[:, 1], outcome[:, 0])
        for bucket in sorted(set(price)):
            expected = int(config["price_budget_fraction"] * sum(price == bucket))
            if method not in ("fixed", "always_fuse") and not np.all(ask[:, price == bucket].sum(axis=1) == expected):
                raise ValueError(f"Budget mismatch for {method} at {bucket}")
        durations = [rows[index]["branches"][int(acquired)]["elapsed_wall_s"]
                     for seed_options in ask for index, acquired in enumerate(seed_options)]
        per_method[method] = success
        metrics[method] = {"n": int(success.size), "successes": int(success.sum()), "views": int(ask.sum()),
                           "cost": float((ask * price).sum()), "mean_wall_s": float(np.mean(durations))}
    rng = np.random.default_rng(config["bootstrap_seed"])
    trials = config["bootstrap_draws"]
    seed_draws = rng.integers(len(plans), size=(trials, len(plans)))
    scene_draws = np.concatenate([
        rng.choice(inds, size=(trials, len(inds)), replace=True)
        for bucket in sorted(set(price)) for inds in [np.flatnonzero(price == bucket)]
    ], axis=1)
    difference = per_method["quadratic"] - per_method["informed"]
    distribution = difference[seed_draws[:, :, None], scene_draws[:, None, :]].mean(axis=(1, 2))
    return {"test_scenes": len(rows), "physical_rollout_calls": sum(row["distinct_rollouts"] for row in rows),
            "seeds": config["fit_seeds"], "methods": metrics,
            "primary_contrast": {"effect": float(difference.mean()),
                                 "interval_95": np.quantile(distribution, [0.025, 0.975]).tolist()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/v52/view.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_bytes())
    split_ids = {name: range(first, first + size) for name, (first, size) in config["splits"].items()}
    if len(set().union(*split_ids.values())) != sum(map(len, split_ids.values())):
        raise ValueError("Overlapping train, validation and test splits")
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise FileExistsError(args.output)
    write(args.output / "frozen.json", {"recorded_utc": datetime.now(timezone.utc).isoformat(),
                                      "config": config, "source_sha256_lf": digest(Path(__file__)),
                                      "context_fields": list(Context.__slots__)})
    with Task() as task:
        fitted = {}
        for label in ("train", "validation"):
            captured = [measurement(task, scene_id, config) for scene_id in split_ids[label]]
            fitted[label] = paired_outcomes(task, captured, args.output / f"{label}.jsonl", label)
        models = fit_models(fitted["train"], fitted["validation"], config)
        write(args.output / "models.json", models)
        test = [measurement(task, scene_id, config) for scene_id in split_ids["test"]]
        plans = decide([item[1] for item in test], models, config["price_budget_fraction"])
        write(args.output / "decisions_before_wrist.json", plans)
        truth = paired_outcomes(task, test, args.output / "test.jsonl", "test")
    summary = summarize(plans, truth, config)
    write(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
