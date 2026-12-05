"Matched forecast metrics and the held-out world model demonstration."

import itertools
import json

import numpy as np


MODEL_NAMES = ("persistence", "no_action", "action_conditioned")
HORIZONS = (1, 4, 8)
MOTION_M = 0.020


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def distribution(values_m):
    values = np.asarray(values_m) * 1000
    if not len(values):
        return {"count": 0}
    return {
        "count": len(values),
        "mean_mm": float(values.mean()),
        "median_mm": float(np.median(values)),
        "p90_mm": float(np.quantile(values, 0.90)),
        "rmse_mm": float(np.sqrt(np.mean(values**2))),
    }


def paired_scene_intervals(errors, scenes):
    rng = np.random.default_rng(128)
    heldout = np.unique(scenes)
    resampled = rng.integers(len(heldout), size=(3000, len(heldout)))
    output = {}
    for baseline in ("persistence", "no_action"):
        delta = errors["action_conditioned"][:, -1] - errors[baseline][:, -1]
        scene_means = np.array([delta[scenes == scene].mean() for scene in heldout]) * 1000
        interval = np.quantile(scene_means[resampled].mean(axis=-1), [0.025, 0.975])
        output[baseline] = {
            "equal_scene_mean_delta_mm": float(scene_means.mean()),
            "percentile_95_interval_mm": interval.tolist(),
        }
    return output


def forecast_report(data, predictions):
    errors = {name: np.linalg.norm(prediction - data.target, axis=-1) for name, prediction in predictions.items()}
    moving = np.linalg.norm(data.target[:, -1] - data.initial, axis=-1) >= MOTION_M
    return {
        "endpoint_errors": {
            name: {f"h{step}": distribution(error[:, step - 1]) for step in HORIZONS}
            for name, error in errors.items()
        },
        "endpoint_h8_moving_at_least_20mm": {name: distribution(error[moving, -1]) for name, error in errors.items()},
        "endpoint_h8_moving_less_than_20mm": {name: distribution(error[~moving, -1]) for name, error in errors.items()},
        "paired_h8_scene_bootstrap_action_minus_baseline": paired_scene_intervals(errors, data.scene),
        "rgbd_initial_position_error": distribution(np.linalg.norm(data.anchor - data.initial, axis=-1)),
    }


def counterfactual_report(data, predictions, groups):
    branch_metrics = forecast_report(data, predictions)
    cursor = 0
    action_delta = []
    model_delta = {name: [] for name in MODEL_NAMES}
    branch_rows = []
    by_name = {}
    by_stage = {}
    for group in groups:
        names = group["branch_names"]
        rows = np.arange(cursor, cursor + len(names))
        observed = data.target[rows]
        for i, j in itertools.combinations(rows, r=2):
            action_delta.append(data.target[j, -1] - data.target[i, -1])
            for name, trajectory in predictions.items():
                model_delta[name].append(trajectory[j, -1] - trajectory[i, -1])
        for name in ("persistence", "no_action"):
            trajectory = predictions[name][rows]
            if not np.allclose(trajectory, trajectory[0], atol=1e-7, rtol=0):
                raise ValueError(f"{name} changed with action for identical observations in {group}")
        for i, name in enumerate(names):
            by_name.setdefault(name, []).append(rows[i])
        by_stage.setdefault(group.get("stage") or "unspecified", []).extend(rows.tolist())
        branch_rows.append(
            {
                **group,
                "initial_world_m": data.initial[cursor].tolist(),
                "rgbd_anchor_world_m": data.anchor[cursor].tolist(),
                "true_world_m": observed.tolist(),
                "predicted_world_m": {name: prediction[rows].tolist() for name, prediction in predictions.items()},
            }
        )
        cursor += len(names)
    action_delta = np.array(action_delta)
    displacement = np.linalg.norm(action_delta, axis=-1)
    moving = displacement >= MOTION_M
    response = {}
    for name, delta in model_delta.items():
        delta = np.asarray(delta)
        predicted_motion = np.linalg.norm(delta, axis=-1)
        agrees = (predicted_motion >= 0.001) & (np.sum(delta * action_delta, axis=-1) > 0)
        response[name] = {
            "delta_h8_error": distribution(np.linalg.norm(delta - action_delta, axis=-1)),
            "delta_h8_error_true_separation_at_least_20mm": distribution(np.linalg.norm(delta[moving] - action_delta[moving], axis=-1)),
            "predicted_h8_separation": distribution(predicted_motion),
            "positive_direction_rate_on_separated_pairs": float(np.mean(agrees[moving])) if moving.any() else None,
        }
    errors = {name: np.linalg.norm(prediction[:, -1] - data.target[:, -1], axis=-1) for name, prediction in predictions.items()}
    interventions = [row for branch, rows in by_name.items() if branch != "recorded" for row in rows]
    branch_metrics.update(
        {
            "states": len(groups),
            "branches": cursor,
            "paired_true_h8_separation": distribution(displacement),
            "pairs_separated_at_least_20mm": int(moving.sum()),
            "paired_action_response": response,
            "h8_by_action": {
                branch: {name: distribution(error[rows]) for name, error in errors.items()} for branch, rows in by_name.items()
            },
            "h8_interventions_only": {name: distribution(error[interventions]) for name, error in errors.items()},
            "h8_by_stage": {
                stage: {name: distribution(error[rows]) for name, error in errors.items()} for stage, rows in by_stage.items()
            },
            "h8_by_stage_and_action": {
                stage: {
                    branch: {
                        name: distribution(error[np.intersect1d(stage_rows, branch_rows)])
                        for name, error in errors.items()
                    }
                    for branch, branch_rows in by_name.items()
                }
                for stage, stage_rows in by_stage.items()
            },
        }
    )
    return branch_metrics, branch_rows


def render_demo(path, report, rows):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplot_mosaic(
        [["summary", "lateral"], ["summary", "vertical"]],
        figsize=(12, 5.8),
        layout="constrained",
    )
    summary, lateral, vertical = (axes[name] for name in ("summary", "lateral", "vertical"))
    steps = np.arange(2)
    display = ["Persistence", "Sans action", "Avec action"]
    colors = ("#94a3b8", "#0f766e", "#c2410c")
    for i, (name, label, color) in enumerate(zip(MODEL_NAMES, display, colors, strict=True)):
        values = [report[split]["endpoint_errors"][name]["h8"]["mean_mm"] for split in ("factual", "counterfactual")]
        bars = summary.bar(steps + (i - 1) * 0.22, values, width=0.22, color=color, label=label)
        summary.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
    summary.set_xticks(steps, ["Trajectoires enregistrées", "Branches depuis le même état"])
    summary.set_ylabel("Erreur 3D moyenne à 0,40 s (mm)")
    summary.set_ylim(top=summary.get_ylim()[1] * 1.15)
    summary.legend(loc="upper center", ncol=3, fontsize=9, frameon=False)
    summary.spines[["top", "right"]].set_visible(False)
    # Share the presentation scene across experiments when that scene has branches.
    demo_scene = min((row["episode_id"] for row in rows), key=lambda scene: (scene != 100012, scene))
    row = max((row for row in rows if row["episode_id"] == demo_scene), key=lambda x: x["frame"])
    time = np.arange(1, 9) * 0.05
    initial = np.asarray(row["initial_world_m"])
    normalized_id = str(row["episode_id"]).zfill(6)
    action_labels = {
        "recorded": "Plan enregistré",
        "hold_motion": "Mouvement nul",
        "plus_y": "Correction +y",
        "minus_y": "Correction −y",
        "open_gripper": "Pince ouverte",
    }
    actual = (np.asarray(row["true_world_m"]) - initial) * 1000
    predicted = (np.asarray(row["predicted_world_m"]["action_conditioned"]) - initial) * 1000
    for axis, coordinate in ((lateral, 1), (vertical, 2)):
        for i, name in enumerate(row["branch_names"]):
            line = axis.plot(time, actual[i, :, coordinate], "-", label=action_labels.get(name, name), linewidth=1.8)[0]
            axis.plot(time, predicted[i, :, coordinate], "--", linewidth=1.8, color=line.get_color())
        axis.spines[["top", "right"]].set_visible(False)
    style = [
        Line2D([0], [0], color="#243449", linestyle="-", label="MuJoCo"),
        Line2D([0], [0], color="#243449", linestyle="--", label="Prévision avec action"),
    ]
    handles, labels = vertical.get_legend_handles_labels()
    fig.legend(handles + style, labels + [line.get_label() for line in style], loc="outside lower center", ncol=4, fontsize=8)
    lateral.set_title(f"Scène {normalized_id}, état {row['frame']}")
    lateral.set_ylabel("Déplacement latéral (mm)")
    lateral.tick_params(labelbottom=False)
    vertical.set_xlabel("Temps après l’état commun (s)")
    vertical.set_ylabel("Déplacement vertical (mm)")
    fig.savefig(path, dpi=150)
    plt.close(fig)
