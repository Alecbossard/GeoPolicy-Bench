"""Recalculate the archived V5.1 speech scores without models or audio downloads."""

from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def edit_counts(reference, hypothesis):
    first, second = [re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower()) for text in (reference, hypothesis)]
    table = [[i + j for j in range(len(second) + 1)] for i in range(len(first) + 1)]
    for i, word in enumerate(first, 1):
        for j, candidate in enumerate(second, 1):
            table[i][j] = min(table[i - 1][j] + 1, table[i][j - 1] + 1,
                              table[i - 1][j - 1] + int(word != candidate))
    return table[-1][-1], len(first)


def audit(results):
    config_path = ROOT / "configs/v51/speech_protocol.json"
    frozen = read(results / "frozen.json")
    config = read(config_path)
    summary = read(results / "summary.json")
    require(frozen["profile"] == summary["profile"] == "final", "Expected a final run")
    require(frozen["config_sha256_lf"] == digest(config_path), "Frozen configuration differs")
    require(frozen["source_sha256_lf"] == digest(ROOT / "src/geopolicy_v51/speech.py"), "Frozen implementation differs")
    require(frozen["gallery_sha256_lf"] == digest(ROOT / "results/v5/multimodal/final/gallery.json"), "Frozen demo gallery differs")
    require(frozen["archives"] == config["archives"], "Frozen archive metadata differ")

    cases = {item["scene_id"]: item for item in frozen["cases"]}
    require(len(cases) == config["expected_test_clips"], "Unexpected final case count")
    speakers = [item["speaker"] for item in cases.values() if item["source"] == "gsc"]
    require(len(set(speakers)) == len(speakers) == 2 * config["gsc_per_side"],
            "Expected all Google speakers to be distinct")
    timer_cases = [item for item in cases.values() if item["source"] == "timers"]
    timers_speakers = {case["speaker"] for case in timer_cases}
    require(len(timers_speakers) == 10 and None not in timers_speakers
            and len({case["reference"] for case in timer_cases}) == len(timer_cases),
            "Expected ten identified Timers speakers and unique test formulations")
    for speaker in timers_speakers:
        require(sorted(case["anchor"] for case in timer_cases if case["speaker"] == speaker) == ["green", "red"],
                "Expected one request per intent for each Timers speaker")
    require(summary["observed_test_speakers"] == {"gsc": len(speakers), "timers": len(timers_speakers)},
            "Summary speaker counts differ")
    by_case = {scene: {} for scene in cases}
    for line in (results / "rows.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        case = cases[row["scene_id"]]
        for field in ("speaker", "member", "reference", "source", "anchor"):
            require(case[field] == row[field], f"Case metadata differ for {field}")
        arms = by_case[row["scene_id"]]
        require(row["origin"] not in arms, "Duplicate case and modality")
        arms[row["origin"]] = row
        if row["origin"] != "reference_text":
            require((row["word_errors"], row["reference_words"])
                    == edit_counts(row["reference"], row["hypothesis"]), "Word score differs")
    require(all(set(arms) == {"human", "tts_v5_recipe", "reference_text"} for arms in by_case.values()),
            "Final modalities are not paired by scene")
    human_digests = {arms["human"]["sha256_audio"] for arms in by_case.values()}
    require(len(human_digests) == len(cases) and all(re.fullmatch(r"[0-9a-f]{64}", digest)
                                                   for digest in human_digests),
            "Expected different versioned WAVs for each human case")

    result = {}
    require(set(summary["metrics"]) == {item["source"] for item in cases.values()},
            "Summary does not cover every corpus")
    for source, cells in summary["metrics"].items():
        require(set(cells) == {"human", "tts_v5_recipe", "reference_text"},
                f"Summary does not cover every modality for {source}")
        subset = [arms for scene, arms in by_case.items() if cases[scene]["source"] == source]
        paired = Counter()
        for arms in subset:
            human = arms["human"]["outcome"]["physical_success"]
            synthetic = arms["tts_v5_recipe"]["outcome"]["physical_success"]
            paired["both" if human and synthetic else "human_only" if human else
                   "synthetic_only" if synthetic else "neither"] += 1
        for origin, recorded in cells.items():
            rows = [arms[origin] for arms in subset]
            edits = sum(row["word_errors"] or 0 for row in rows)
            references = sum(row["reference_words"] or 0 for row in rows)
            recalculated = {
                "n": len(rows),
                "anchored": sum(row["inferred_anchor"] is not None for row in rows),
                "correct_anchor": sum(row["anchor"] == row["inferred_anchor"] for row in rows),
                "placement_successes": sum(row["outcome"]["physical_success"] for row in rows),
                "recall_hits": {
                    str(k): sum(row["relevant_rank"] in range(1, k + 1) for row in rows)
                    for k in (1, 3, 5)
                },
                "word_errors": edits if references else None,
                "reference_words": references if references else None,
                "word_edit_rate": edits / references if references else None,
            }
            require(recorded == recalculated, f"Summary mismatch: {source}, {origin}")
        result[source] = {
            "cases": len(subset),
            "placement_human_vs_synthetic": {key: paired[key] for key in
                                              ("both", "human_only", "synthetic_only", "neither")},
        }
    return {"cases": len(cases), "paired_rows": 3 * len(cases),
            "verified_test_speaker_ids": {"gsc": len(speakers), "timers": len(timers_speakers)},
            "audit": result}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results/v51/speech/final")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rendered = json.dumps(audit(args.results), indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8", newline="\n")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
