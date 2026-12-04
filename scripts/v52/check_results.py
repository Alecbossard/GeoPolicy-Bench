"""Recalculate the archived V5.2 summaries and check the frozen experiment grids."""

import json
from pathlib import Path

import grabo
import view


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results/v52"


def load(path):
    return json.loads(path.read_bytes())


def read_rows(path):
    return [json.loads(row) for row in path.read_bytes().splitlines()]


def require(flag, detail):
    if not flag:
        raise ValueError(detail)


def check_view():
    directory = RESULTS / "view"
    frozen = load(directory / "frozen.json")
    config = load(ROOT / "configs/v52/view.json")
    require(frozen["config"] == config and frozen["source_sha256_lf"] == view.digest(Path(view.__file__)),
            "Frozen view source or configuration differs")
    available = set(frozen["context_fields"])
    require(available == set(view.Context.__slots__), "Unexpected policy inputs")
    splits = {}
    seen = set()
    for name, (first, count) in config["splits"].items():
        rows = read_rows(directory / f"{name}.jsonl")
        observed = {row["scene_id"] for row in rows}
        require(len(rows) == count and observed == set(range(first, first + count)) and seen.isdisjoint(observed),
                f"Invalid {name} split")
        require(all(set(row["context"]) == available for row in rows), "Outcomes entered a policy context")
        splits[name] = rows
        seen.update(observed)
    test = splits["test"]
    models = load(directory / "models.json")
    require([model["seed"] for model in models] == config["fit_seeds"], "Incorrect frozen model seeds")
    plans = load(directory / "decisions_before_wrist.json")
    recalculated_plans = view.decide([view.Context(**row["context"]) for row in test],
                                     models, config["price_budget_fraction"])
    require(plans == recalculated_plans, "Test actions do not follow the frozen pre-acquisition models")
    summary = view.summarize(plans, test, config)
    require(summary == load(directory / "summary.json"), "View summary differs from raw evidence")
    return summary


def check_speech():
    directory = RESULTS / "grabo"
    frozen = load(directory / "frozen.json")
    config = load(ROOT / "configs/v52/grabo.json")
    require(frozen["config"] == config and frozen["source_sha256_lf"] == view.digest(Path(grabo.__file__)),
            "Frozen speech source or configuration differs")
    require(set(config["test_speakers"]).isdisjoint(config["fit_speakers"]), "Speaker leakage")
    rows = read_rows(directory / "rows.jsonl")
    count = frozen["selected_clips"]
    require([row["case"] for row in rows] == list(range(1, count + 1)), "Irregular frozen clip ids")
    require({row["speaker"] for row in rows} == set(range(1, 1 + len(config["test_speakers"]))),
            "Some held-out speakers are absent")
    require(all(set(row) == {"case", "speaker", "multiword", "unseen_form", "reference_words", "errors", "ranks"}
                for row in rows), "Raw archive should only store metrics and anonymized ranks")
    summary = grabo.summarize(rows)
    require(summary == load(directory / "summary.json"), "Speech summary differs from raw evidence")
    return summary


if __name__ == "__main__":
    print(json.dumps({"view": check_view(), "speech": check_speech()}, indent=2))
