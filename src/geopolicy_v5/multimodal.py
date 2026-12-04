"""Run a held-out Panda study of retrieval, speech noise and waypoint policies."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np
import torch

from .retrieval import (
    COLORS, GALLERY_CAPTIONS, SIDES, DemoIndex, Demonstration, direct_color,
    family, relevant_rank, side_of, test_phrase, word_errors,
)
from .speech import (
    MODEL_NAME, MODEL_SHA256, SAMPLE_RATE, Transcriber, fir_python,
    load_native_fir, noisy_pcm, prepare_vosk, sha256, synthesize, write_wav,
)
from .task import Task, scene
from .trajectories import KINDS, condition, load_policy, offsets_teacher, train


BOUNDS = {"train": (610000, 611000), "validation": (611000, 612000), "test": (612000, 613000)}
VOICES = ("en-us", "en-us+f3")
SPEEDS = (145, 165)
TOP_K = (1, 3, 5)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def split_ids(config):
    expected = {"train", "validation", "test"} if config["stage"] == "final" else {"train", "validation"}
    if config["stage"] not in {"smoke", "final"} or set(config["splits"]) != expected:
        raise ValueError("Final runs require train, validation and test; smoke uses only train and validation")
    ids = {}
    for split, (start, count) in config["splits"].items():
        lower, upper = BOUNDS[split]
        if not (lower <= start < start + count <= upper and count % 8 == 0):
            raise ValueError(f"{split} must fit in [{lower}, {upper}) in blocks of eight")
        ids[split] = list(range(start, start + count))
    return ids


def caption(spec):
    return GALLERY_CAPTIONS[spec.scene_id % len(GALLERY_CAPTIONS)].format(
        color=COLORS[spec.target], side=SIDES[side_of(spec.positions[spec.target])],
    )


def collect(task, ids, split):
    examples, rows = [], []
    for key in ids:
        spec = scene(key)
        observations = task.observe(spec, "wrist")
        pick = observations[spec.target]["xyz"]
        offsets = offsets_teacher(spec, pick) if pick is not None else None
        row = task.rollout(spec, pick, offsets=offsets)
        entry = {
            "split": split, "scene_id": key, "condition": spec.condition,
            "color": spec.target, "pick_xyz": pick, "known_goal_xyz": spec.goal.tolist(),
            "observations": observations, "caption": caption(spec), "outcome": row,
        }
        rows.append(entry)
        if row["physical_success"]:
            examples.append(Demonstration(
                key, spec.target, caption(spec), pick, spec.goal.tolist(), offsets.tolist(),
            ))
    return examples, rows


def train_cases(gallery):
    features, targets = [], []
    for entry in gallery.examples:
        spec = scene(entry.scene_id)
        # Reconstruct the camera packet from collection in the driver. This
        # conditional entry already has the measured target coordinate.
        visual = [{"xyz": None}, {"xyz": None}]
        visual[entry.color] = {"xyz": entry.pick_xyz}
        related = gallery.rank(entry.caption, visual, spec.goal, exclude=entry.scene_id)
        for demo in (None, related[0] if related else None):
            features.append(condition(entry.pick_xyz, spec.goal, demo))
            targets.append(entry.offsets)
    return features, targets


def validation_loss(model, validation, index, seed):
    modes = {}
    for assisted in (False, True):
        inputs, truth = [], []
        for example in validation:
            packets = [{"xyz": None}, {"xyz": None}]
            packets[example.color] = {"xyz": example.pick_xyz}
            ranked = index.rank(example.caption, packets, example.goal)
            demo = ranked[0] if assisted and ranked else None
            inputs.append(condition(example.pick_xyz, example.goal, demo))
            truth.append(example.offsets)
        prediction = model.predict(inputs, seed)
        modes["with_demo" if assisted else "without_demo"] = float(
            np.mean(np.abs(prediction - truth)) * 1000
        )
    return modes


class Physics:
    """One deterministic MuJoCo replay per distinct scene/input/action sequence."""

    def __init__(self, task):
        self.task = task
        self.cache = {}

    def rollout(self, spec, observations, color, offsets=None):
        pick = observations[color]["xyz"] if color is not None else None
        data = np.asarray(offsets, dtype=np.float64) if pick is not None and offsets is not None else None
        key = (spec.scene_id, color if pick is not None else None, data.tobytes() if data is not None else None)
        if key not in self.cache:
            self.cache[key] = self.task.rollout(spec, pick, offsets=data)
        return self.cache[key]


def action_record(spec, observations, physics, index, phrase, method):
    demo, rank = None, None
    if method == "direct":
        color = direct_color(phrase, observations)
    else:
        ranked = index.rank(
            phrase, observations if method == "scene" else None,
            spec.goal if method == "scene" else None,
        )
        expected_family = family(spec.positions[spec.target], spec.goal)
        rank = relevant_rank(ranked, spec.target, expected_family)
        demo = ranked[0] if ranked else None
        color = demo.color if demo else None
    outcome = physics.rollout(spec, observations, color, demo.offsets if demo else None)
    return {
        "method": method, "demo_id": demo.scene_id if demo else None,
        "color_predicted": color, "color_correct": color == spec.target,
        "relevant_rank": rank, "outcome": outcome,
    }


def text_queries(position, spec):
    for distribution in (0, 1):
        query_id = 2 * position + distribution
        phrase, intent = test_phrase(query_id, spec)
        yield {
            "query_id": query_id, "scene_id": spec.scene_id,
            "occlusion": spec.condition, "intent": intent, "reference": phrase,
            "target_color": spec.target, "target_family": family(spec.positions[spec.target], spec.goal),
        }


def speech_scene(position, spec, transcription, synthesizer, native, snr_levels, audio_directory, *, balance_voices):
    transcripts, pcm_manifest = [], []
    voice_shift = position // 4 + position // 8 if balance_voices else 0
    voice = VOICES[(position + voice_shift) % len(VOICES)]
    speed = SPEEDS[(position // len(VOICES)) % len(SPEEDS)]
    for common in text_queries(position, spec):
        phrase = common["reference"]
        distribution = common["query_id"] % 2
        raw = synthesize(synthesizer, phrase, voice, speed)
        for snr in snr_levels:
            seed = 91_000 + 2 * spec.scene_id + distribution
            pcm = noisy_pcm(raw, snr, seed)
            fixture = f"{spec.scene_id}-{distribution}-{snr if snr is not None else 'clean'}"
            relative_path = f"{fixture}.wav"
            path = audio_directory / relative_path
            write_wav(path, pcm)
            pcm_manifest.append({
                **common, "file": relative_path, "voice": voice, "speed_wpm": speed,
                "snr_db": snr, "noise_seed": seed, "sample_count": len(pcm),
                "sha256": sha256(path), "origin": "synthetic_eSpeak_NG",
            })
            filtered = native(pcm) if native else fir_python(pcm)
            if native and not np.array_equal(filtered, fir_python(pcm)):
                raise ValueError(f"Native FIR parity failed for {fixture}")
            for treatment, samples in (("raw", pcm), ("fir5", filtered)):
                hypothesis = transcription(samples)
                errors, word_count = word_errors(phrase, hypothesis)
                transcripts.append({
                    **common, "snr_db": snr, "treatment": treatment,
                    "transcript": hypothesis, "word_errors": errors,
                    "reference_words": word_count, "file": relative_path,
                })
    return transcripts, pcm_manifest


def language_experiment(cases, physics, index, audio_jobs):
    written, spoken, pcm_manifest = [], [], []
    for position, ((spec, observations), job) in enumerate(zip(cases, audio_jobs, strict=True)):
        for common in text_queries(position, spec):
            written.extend(
                {**common, **action_record(spec, observations, physics, index, common["reference"], method)}
                for method in ("direct", "text", "scene")
            )
        hypotheses, audio = job.result()
        spoken.extend({
            **row, **action_record(spec, observations, physics, index, row["transcript"], "scene"),
        } for row in hypotheses)
        pcm_manifest.extend(audio)
        if (position + 1) % 8 == 0:
            print(f"Language experiment {position + 1}/{len(cases)} scenes", flush=True)
    return written, spoken, pcm_manifest


def learned_experiment(cases, physics, index, model, rollout_seed):
    rows = []
    for position, (spec, observations) in enumerate(cases):
        # Fix the pick in both conditions using the same text-only color words
        # or camera-grounded side parser. Vary only the supplied waypoint example.
        phrase, _ = test_phrase(2 * position, spec)
        color = direct_color(phrase, observations)
        pick = observations[color]["xyz"] if color is not None else None
        ranked = index.rank(phrase, observations, spec.goal)
        demo = ranked[0] if ranked else None
        prediction_seed = rollout_seed * 1_000_000 + spec.scene_id
        for arm in ("without_demo", "with_demo"):
            retrieved = demo if arm == "with_demo" else None
            prediction_seconds = None
            predicted = None
            if pick is not None:
                started = perf_counter()
                predicted = model.predict([condition(pick, spec.goal, retrieved)], prediction_seed)[0]
                prediction_seconds = perf_counter() - started
            outcome = physics.rollout(spec, observations, color, predicted)
            rows.append({
                "scene_id": spec.scene_id, "occlusion": spec.condition,
                "seed": rollout_seed, "method": model.kind, "arm": arm,
                "demo_id": retrieved.scene_id if retrieved else None,
                "predicted_offsets": predicted.tolist() if predicted is not None else None,
                "prediction_wall_s": prediction_seconds, "outcome": outcome,
            })
    return rows


def tabulate(rows, columns):
    cells = defaultdict(list)
    for row in rows:
        cells[tuple(row[column] for column in columns)].append(row)
    result = []
    for values, entries in cells.items():
        cell = {
            **dict(zip(columns, values)), "n": len(entries),
            "successes": sum(row["outcome"]["physical_success"] for row in entries),
        }
        cell["success_rate"] = cell["successes"] / cell["n"]
        if "relevant_rank" in entries[0] and entries[0]["method"] != "direct":
            for k in TOP_K:
                hits = sum(row["relevant_rank"] is not None and row["relevant_rank"] <= k for row in entries)
                cell[f"recall_at_{k}"] = hits / len(entries)
        if "word_errors" in entries[0]:
            cell["wer"] = sum(row["word_errors"] for row in entries) / sum(
                row["reference_words"] for row in entries
            )
        result.append(cell)
    return result


def ensure_empty_destinations(*directories):
    for directory in directories:
        if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
            raise ValueError(f"Destination must be empty or absent: {directory}")


def run(args):
    ensure_empty_destinations(args.out, args.artifacts)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    ids = split_ids(config)
    evaluate_split = "test" if config["stage"] == "final" else "validation"
    audio_assets = args.audio_assets.resolve()
    synthesizer = ["wsl", "-e", "bash", "scripts/v5/espeak_wsl.sh"] if args.espeak_wsl else [args.espeak]
    synth_version = subprocess.run(
        [*synthesizer, "--version"], check=True, capture_output=True, text=True, timeout=30
    ).stdout.strip().splitlines()[0].split("  Data at:")[0]
    transcriber = Transcriber(prepare_vosk(audio_assets))
    native = load_native_fir(args.native_fir) if args.native_fir else None
    torch.set_num_threads(1)
    args.artifacts.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    with Task() as task:
        demonstrations, train_rows = collect(task, ids["train"], "train")
        write_json(args.out / "train_teacher.json", train_rows)
        index = DemoIndex(demonstrations)
        write_json(args.out / "gallery.json", [asdict(example) for example in index.examples])
        print(f"Gallery contains {len(demonstrations)}/{len(train_rows)} successful executed demonstrations", flush=True)
        validation, validation_rows = collect(task, ids["validation"], "validation")
        write_json(args.out / "validation_teacher.json", validation_rows)
        if not validation:
            raise RuntimeError("The waypoint validation split contains no successful rollouts")
        inputs, targets = train_cases(index)
        models, training = [], []
        for seed in config["seeds"]:
            for kind in KINDS:
                fit_started = perf_counter()
                model, curve = train(
                    kind, inputs, targets, seed=seed, updates=config["updates"],
                    batch_size=config["batch_size"],
                )
                checkpoint = args.artifacts / f"{kind}_seed{seed}.pt"
                torch.save({"kind": kind, "weights": model.state_dict()}, checkpoint)
                training.append({
                    "seed": seed, "method": kind, "updates": config["updates"],
                    "batch_size": config["batch_size"], "training_items": len(inputs),
                    "parameters": sum(parameter.numel() for parameter in model.parameters()),
                    "wall_s": perf_counter() - fit_started, "checkpoint": checkpoint.name,
                    "checkpoint_sha256": sha256(checkpoint), "trajectory_loss": curve,
                    "validation_mae_mm": validation_loss(model, validation, index, seed),
                })
                models.append((seed, model))
        write_json(args.out / "training.json", training)
        evaluation = []
        for key in ids[evaluate_split]:
            spec = scene(key)
            evaluation.append((spec, task.observe(spec, "wrist")))
        physics = Physics(task)
        audio_workers = config.get("audio_workers", 1)
        with ThreadPoolExecutor(max_workers=audio_workers) as pool:
            jobs = [
                pool.submit(speech_scene, position, spec, transcriber, synthesizer, native,
                            config["snr_db"], args.artifacts / "audio",
                            balance_voices=config["stage"] == "final")
                for position, (spec, _) in enumerate(evaluation)
            ]
            learned = []
            for seed, model in models:
                learned.extend(learned_experiment(evaluation, physics, index, model, seed))
                write_json(args.out / "learned_rollouts.json", learned)
                print(f"Waypoint evaluation {model.kind} seed {seed} complete", flush=True)
            written, spoken, audio = language_experiment(evaluation, physics, index, jobs)
        write_json(args.out / "written_rollouts.json", written)
        write_json(args.out / "spoken_rollouts.json", spoken)
        write_json(args.out / "audio_manifest.json", audio)
    summary = {
        "config": config, "observed_split": evaluate_split, "scene_ids": ids,
        "device": "cpu", "hardware": {
            "os": platform.platform(), "python": platform.python_version(),
            "torch": torch.__version__, "mujoco": importlib.metadata.version("mujoco"),
        },
        "speech": {
            "synthesizer": synth_version, "recognizer": "Vosk " + importlib.metadata.version("vosk"),
            "acoustic_model": MODEL_NAME, "model_sha256": MODEL_SHA256, "sample_rate_hz": SAMPLE_RATE,
            "fir_implementation": "C verified against Python" if native else "Python",
        },
        "gallery_size": len(demonstrations), "validation_examples": len(validation),
        "unique_evaluation_rollouts": len(physics.cache), "experiment_wall_s": perf_counter() - started,
        "written": tabulate(written, ("method",)),
        "written_per_intent": tabulate(written, ("intent", "method")),
        "spoken": tabulate(spoken, ("snr_db", "treatment")),
        "learned": tabulate(learned, ("method", "arm")),
        "learned_per_seed": tabulate(learned, ("method", "arm", "seed")),
    }
    write_json(args.out / "summary.json", summary)
    print(json.dumps({key: summary[key] for key in ("written", "spoken", "learned")}, indent=2), flush=True)


def replay(args):
    spec = scene(args.scene_id)
    model = load_policy(args.checkpoint)
    with Task() as task:
        observations = task.observe(spec, "wrist")
        phrase = args.phrase
        color = direct_color(phrase, observations)
        pick = observations[color]["xyz"] if color is not None else None
        offsets = None
        if pick is not None:
            offsets = model.predict([condition(pick, spec.goal)], args.seed * 1_000_000 + spec.scene_id)[0]
        print(json.dumps(task.rollout(spec, pick, offsets=offsets), indent=2))


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    experiment = commands.add_parser("run")
    experiment.add_argument("--config", type=Path, required=True)
    experiment.add_argument("--out", type=Path, required=True)
    experiment.add_argument("--artifacts", type=Path, required=True)
    experiment.add_argument("--audio-assets", type=Path, default=Path("artifacts/v5/speech"))
    experiment.add_argument("--espeak", default="espeak-ng")
    experiment.add_argument("--espeak-wsl", action="store_true")
    experiment.add_argument("--native-fir", type=Path)
    experiment.set_defaults(function=run)
    example = commands.add_parser("replay", help="Replay a trained waypoint policy without a retrieved demo")
    example.add_argument("--checkpoint", type=Path, required=True)
    example.add_argument("--scene-id", type=int, required=True)
    example.add_argument("--phrase", required=True)
    example.add_argument("--seed", type=int, default=0)
    example.set_defaults(function=replay)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
