"Train and evaluate a causal action-conditioned cube forecast on local episodes."

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .world_features import episode_records, load_observations
from .world_reporting import counterfactual_report, forecast_report, render_demo, save_json


HISTORY = 6
HORIZON = 8
SEEDS = (40, 41, 42)


@dataclass
class Windows:
    history: np.ndarray
    plan: np.ndarray
    target: np.ndarray
    initial: np.ndarray
    scene: np.ndarray

    @property
    def anchor(self):
        return self.history[:, -1, :3]


def factual_windows(features, actions, positions, scene, stride):
    """Observations end at t, commands start at t, and labels start at t+1."""
    frames = np.arange(HISTORY - 1, len(positions) - HORIZON, stride)
    history_offsets = np.arange(1 - HISTORY, 1)
    action_offsets = np.arange(HORIZON)
    return Windows(
        history=features[frames[:, None] + history_offsets],
        plan=actions[frames[:, None] + action_offsets],
        target=positions[frames[:, None] + action_offsets + 1],
        initial=positions[frames],
        scene=np.full(len(frames), scene, dtype=int),
    )


def concatenate_windows(windows):
    return Windows(
        **{
            field: np.concatenate([getattr(window, field) for window in windows])
            for field in Windows.__dataclass_fields__
        }
    )


def prepare_factual(files, observations, labels):
    windows = {key: [] for key in ("train", "tune", "test")}
    for path, record, split in files:
        features, actions = observations[path.stem]
        positions = labels[path.stem].astype(np.float32)
        if positions.shape != (len(features), 3) or actions.shape != (len(features), 7):
            raise ValueError(f"Unaligned replay, observations or actions in {path.stem}")
        if not (np.isfinite(positions).all() and np.isfinite(actions).all()):
            raise ValueError(f"Nonfinite labels or commands in {path.stem}")
        windows[split].append(factual_windows(features, actions, positions, record["scene_seed"], stride=2))
    return {split: concatenate_windows(items) for split, items in windows.items()}


def prepare_branches(data, files, observations, labels):
    """Pair multiple measured futures to one recorded observation per state."""
    expected = {"horizon": HORIZON, "history_frames": HISTORY, "coordinate_frame": "world", "control_hz": 20}
    if any(data.get(key) != value for key, value in expected.items()) or not data.get("recorded_suffix_exact"):
        raise ValueError(f"Branch reference expected {expected} and an exact factual replay")
    episodes = {row["episode_id"]: (path.stem, row["scene_seed"]) for path, row, split in files if split == "test"}
    windows = []
    details = []
    seen = set()
    for group in data["groups"]:
        episode_id, frame = group["episode_id"], group["frame"]
        if (episode_id, frame) in seen:
            raise ValueError(f"Duplicate branch state {episode_id}:{frame}")
        seen.add((episode_id, frame))
        stem, scene = episodes[episode_id]
        features, recorded_actions = observations[stem]
        replayed = labels[stem].astype(np.float32)
        if not HISTORY - 1 <= frame < len(features) - HORIZON:
            raise ValueError(f"Missing observation history for {episode_id}:{frame}")
        history = features[frame - HISTORY + 1 : frame + 1]
        initial = np.asarray(group["initial_position_m"], dtype=np.float32)
        if initial.shape != (3,) or not np.array_equal(initial, replayed[frame]):
            raise ValueError(f"Replay labels and branch origin disagree for {episode_id}:{frame}")
        branches = group["branches"]
        actions = np.asarray([branch["actions"] for branch in branches], dtype=np.float32)
        targets = np.asarray([branch["positions_m"] for branch in branches], dtype=np.float32)
        names = [branch["name"] for branch in branches]
        if (
            len(branches) < 2
            or len(set(names)) != len(branches)
            or "recorded" not in names
            or actions.shape != (len(branches), HORIZON, 7)
            or targets.shape != (len(branches), HORIZON, 3)
            or len(np.unique(actions.reshape(len(branches), -1), axis=0)) < 2
            or not np.isfinite(actions).all()
            or not np.isfinite(targets).all()
        ):
            raise ValueError(f"Invalid branch pair for {episode_id}:{frame}")
        state_hash = group["initial_integration_sha256"]
        if any(branch["initial_integration_sha256"] != state_hash for branch in branches):
            raise ValueError(f"Branches have different starting states for {episode_id}:{frame}")
        recorded = names.index("recorded")
        if not (
            np.array_equal(actions[recorded], recorded_actions[frame : frame + HORIZON])
            and np.array_equal(targets[recorded], replayed[frame + 1 : frame + HORIZON + 1])
        ):
            raise ValueError(f"Recorded branch and factual replay disagree for {episode_id}:{frame}")
        windows.append(
            Windows(
                np.repeat(history[None], len(branches), axis=0),
                actions,
                targets,
                np.repeat(initial[None], len(branches), axis=0),
                np.full(len(branches), scene, dtype=int),
            )
        )
        details.append(
            dict(episode_id=episode_id, frame=frame, branch_names=names, scene_seed=int(scene), stage=group["phase"])
        )
    if not windows:
        raise ValueError("Measured branches are required")
    return concatenate_windows(windows), details


class Forecast(nn.Module):
    """Encode the observation history once, then consume future commands causally."""

    def __init__(self, feature_count, use_actions):
        super().__init__()
        self.use_actions = use_actions
        self.register_buffer("feature_mean", torch.zeros(feature_count))
        self.register_buffer("feature_scale", torch.ones(feature_count))
        self.encoder = nn.Sequential(
            nn.Linear(HISTORY * feature_count, 96),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(96, 64),
            nn.Tanh(),
        )
        self.transitions = nn.GRU(14, 64, batch_first=True)
        self.output = nn.Sequential(nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, 3))

    def forward(self, history, commands):
        anchor = history[:, -1, :3]
        standardized = ((history - self.feature_mean) / self.feature_scale).clamp(-8, 8)
        hidden = self.encoder(standardized.flatten(start_dim=1)).unsqueeze(0)
        if not self.use_actions:
            commands = torch.zeros_like(commands)
        inputs = torch.cat((commands, commands.cumsum(dim=1) / HORIZON), dim=-1)
        encoded, _ = self.transitions(inputs, hidden)
        return anchor[:, None, :] + 0.10 * self.output(encoded)


def forecast(model, windows):
    model.eval()
    with torch.inference_mode():
        return torch.cat(
            [
                model(torch.from_numpy(history), torch.from_numpy(plan))
                for history, plan in zip(
                    np.array_split(windows.history, (len(windows.history) + 511) // 512),
                    np.array_split(windows.plan, (len(windows.plan) + 511) // 512),
                    strict=True,
                )
            ]
        ).numpy()


def train(train_data, tune_data, use_actions, seed, max_epochs):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    history, plan, target = map(torch.from_numpy, (train_data.history, train_data.plan, train_data.target))
    model = Forecast(history.shape[-1], use_actions)
    model.feature_mean.copy_(history.mean(dim=(0, 1)))
    model.feature_scale.copy_(history.std(dim=(0, 1)).clamp_min(1e-3))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best = None
    best_loss = float("inf")
    curve = []
    for epoch in range(max_epochs):
        model.train()
        for batch in torch.randperm(len(history), generator=generator).split(256):
            error = nn.functional.smooth_l1_loss(
                model(history[batch], plan[batch]) / 0.10,
                target[batch] / 0.10,
                beta=0.1,
                reduction="none",
            )
            # Weight late predictions without ignoring short-horizon behavior.
            loss = 0.5 * (error.mean() + error[:, -1].mean())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        result = forecast(model, tune_data)
        loss_m = float(np.linalg.norm(result[:, -1] - tune_data.target[:, -1], axis=-1).mean())
        curve.append(loss_m * 1000)
        if loss_m < best_loss:
            best_loss = loss_m
            best = {key: value.detach().clone() for key, value in model.state_dict().items()}
            best_epoch = epoch
        if epoch - best_epoch >= 8:
            break
    model.load_state_dict(best)
    return model, {"epochs": len(curve), "best_epoch": best_epoch + 1, "tune_h8_mean_mm": curve, "parameters": sum(p.numel() for p in model.parameters())}


def run(dataset, label_path, branch_path, output, epochs, threads, feature_workers, rebuild):
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(threads)
    files, manifest_hash = episode_records(dataset)
    observations = load_observations(files, manifest_hash, output / "features", feature_workers, rebuild)
    branch_data = json.loads(branch_path.read_text(encoding="utf-8"))
    with np.load(label_path, allow_pickle=False) as labels:
        factual = prepare_factual(files, observations, labels)
        branches, details = prepare_branches(branch_data, files, observations, labels)
    save_dir = output / "models"
    save_dir.mkdir(exist_ok=True)
    datasets = {"test": factual["test"], "branches": branches}
    predictions = {
        split: {"persistence": np.repeat(data.anchor[:, None, :], HORIZON, axis=1)}
        for split, data in datasets.items()
    }
    trained = {}
    individual = {}
    for name in ("action_conditioned", "no_action"):
        trained[name], individual[name] = {}, {}
        collected = {split: [] for split in datasets}
        for seed in SEEDS:
            model, log = train(factual["train"], factual["tune"], name == "action_conditioned", seed, epochs)
            trained[name][seed] = log
            checkpoint = save_dir / f"{name}_{seed}.pt"
            torch.save(model.state_dict(), checkpoint)
            # Check every delivered checkpoint through the same prediction entry point.
            reloaded = Forecast(factual["train"].history.shape[-1], use_actions=name == "action_conditioned")
            reloaded.load_state_dict(torch.load(checkpoint, weights_only=True))
            for split, data in datasets.items():
                collected[split].append(forecast(reloaded, data))
            individual[name][seed] = {
                split: float(np.linalg.norm(items[-1][:, -1] - datasets[split].target[:, -1], axis=-1).mean() * 1000)
                for split, items in collected.items()
            }
            print(f"{name}, seed {seed}, selected epoch {log['best_epoch']}, H8 errors mm {individual[name][seed]}", flush=True)
        for split in datasets:
            predictions[split][name] = np.mean(collected[split], axis=0)

    branch_metrics, rows = counterfactual_report(branches, predictions["branches"], details)
    details_by_split = {
        split: {
            "scene_seeds": sorted({int(row["scene_seed"]) for _, row, name in files if name == split}),
            "windows": len(data.initial),
        }
        for split, data in factual.items()
    }
    report = {
        "protocol": {
            "training_seeds": list(SEEDS),
            "history_frames": HISTORY,
            "forecast_steps": HORIZON,
            "control_hz": 20,
            "factual_stride_frames": 2,
            "max_epochs": epochs,
            "dataset_manifest_sha256": manifest_hash,
            "replay_labels_sha256": hashlib.sha256(label_path.read_bytes()).hexdigest(),
            "branches_sha256": hashlib.sha256(branch_path.read_bytes()).hexdigest(),
            "torch": torch.__version__,
            "splits": details_by_split,
            "prediction": "mean of the three runs per learned baseline",
        },
        "training": trained,
        "single_model_h8_mean_mm": individual,
        "factual": forecast_report(factual["test"], predictions["test"]),
        "counterfactual": branch_metrics,
    }
    report["counterfactual"]["excluded_scenes"] = branch_data["exclusions"]
    save_json(output / "metrics.json", report)
    save_json(output / "branch_predictions.json", rows)
    render_demo(output / "world.png", report, rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True, help="Local directory containing manifest.json and HDF5 episodes")
    parser.add_argument("--labels", type=Path, required=True, help="Replay labels .npz from world_branches")
    parser.add_argument("--branches", type=Path, required=True, help="Measured branches.json from world_branches")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--feature-workers", type=int, default=3)
    parser.add_argument("--rebuild-features", action="store_true")
    args = parser.parse_args(argv)
    if min(args.epochs, args.threads, args.feature_workers) < 1:
        parser.error("epochs, threads and feature-workers must be positive")
    run(args.dataset_root, args.labels, args.branches, args.output, args.epochs, args.threads, args.feature_workers, args.rebuild_features)


if __name__ == "__main__":
    main()
