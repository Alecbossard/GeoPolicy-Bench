"""Evaluate full semantic frames from held-out, human-spoken robot commands."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import tarfile
from xml.etree import ElementTree as ET
import zipfile

from geopolicy_v5.speech import Transcriber, sha256
from geopolicy_v51.speech import to_pcm


ROOT = Path(__file__).resolve().parents[2]


def normalize(text):
    return " ".join(re.findall(r"[^\W_]+", text.lower(), re.UNICODE))


def command_frame(xml):
    data = ET.fromstring(xml)
    action = data.findtext("thisframe")
    if not action:
        raise ValueError("Missing annotated robot action")
    slots = sorted((item.tag, " ".join((item.text or "").split())) for item in data.findall("./data/*"))
    return json.dumps([action.strip(), slots], ensure_ascii=False, separators=(",", ":"))


def corpus(archive, allowed):
    entries = defaultdict(dict)
    with tarfile.open(archive, "r|gz") as source:
        for item in source:
            parts = PurePosixPath(item.name).parts
            if not item.isfile() or len(parts) != 6 or parts[2] not in allowed:
                continue
            speaker, category, recording, name = parts[2:]
            stem = PurePosixPath(name).stem
            row = entries[speaker, recording, stem]
            if category == "transcriptions" and name.endswith(".txt"):
                row["reference"] = normalize(source.extractfile(item).read().decode("utf-8-sig"))
            elif category == "framedir" and name.endswith(".xml"):
                row["frame"] = command_frame(source.extractfile(item).read())
            elif category == "spchdatadir" and name.lower().endswith(".wav"):
                row["audio"] = item.name
    return [
        {"speaker": speaker, "recording": recording, **sample}
        for (speaker, recording, _), sample in sorted(entries.items())
        if sample.keys() == {"reference", "frame", "audio"} and sample["reference"]
    ]


def terms(text, family):
    if family == "word":
        return Counter(text.split())
    padded = f" {text} "
    return Counter(padded[i:i + n] for n in (2, 3, 4)
                   for i in range(len(padded) - n + 1))


class TemplateIndex:
    def __init__(self, examples, family):
        self.family = family
        tokenized = [(terms(text, family), frame) for text, frame in examples]
        document_counts = Counter(term for bag, _ in tokenized for term in bag)
        self.idf = {term: math.log((1 + len(tokenized)) / (1 + count)) + 1
                    for term, count in document_counts.items()}
        self.templates = [(self.vector(bag), frame) for bag, frame in tokenized]

    def vector(self, bag):
        weighted = {term: count * self.idf[term] for term, count in bag.items() if term in self.idf}
        norm = math.sqrt(sum(weight ** 2 for weight in weighted.values()))
        return {term: weight / norm for term, weight in weighted.items()}

    def rank(self, text):
        vector = self.vector(terms(text, self.family))
        best = defaultdict(float)
        for template, frame in self.templates:
            score = sum(weight * template.get(term, 0) for term, weight in vector.items())
            if score > best[frame]:
                best[frame] = score
        return sorted((frame for frame, score in best.items() if score > 0),
                      key=lambda frame: (-best[frame], frame))


def edit_distance(reference, hypothesis):
    right = hypothesis.split()
    previous = list(range(len(right) + 1))
    for token in reference.split():
        current = [previous[0] + 1]
        for index, other in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[index] + 1, previous[index - 1] + (token != other)))
        previous = current
    return previous[-1]


def summarize(rows):
    report = {}
    for name in ("all", "unseen_form", "multiword"):
        items = [row for row in rows if name == "all" or row[name]]
        total_words = sum(row["reference_words"] for row in items)
        word_errors = sum(row["errors"] for row in items)
        report[name] = {
            "clips": len(items), "reference_words": total_words, "word_errors": word_errors,
            "wer": word_errors / total_words if total_words else None,
            "frame_retrieval_hits": {
                arm: {str(k): sum(row["ranks"][arm] is not None and row["ranks"][arm] <= k for row in items)
                      for k in (1, 3, 5)}
                for arm in ("human_word", "human_char", "reference_word", "reference_char")
            },
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/v52/grabo.json")
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_bytes())
    train_ids, test_ids = map(set, (config["fit_speakers"], config["test_speakers"]))
    if train_ids & test_ids or not train_ids or not test_ids:
        raise ValueError("Need separate nonempty participant groups")
    model_name = config["model"]["name"]
    archive_path = args.assets / config["archive"]["filename"]
    model_zip = args.assets / f"{model_name}.zip"
    if sha256(archive_path) != config["archive"]["sha256"] or sha256(model_zip) != config["model"]["sha256"]:
        raise ValueError("Corpus or acoustic model checksum mismatch")
    entries = corpus(archive_path, train_ids | test_ids)
    train = sorted({(row["reference"], row["frame"]) for row in entries if row["speaker"] in train_ids})
    known_forms = {reference for reference, _ in train}
    known_frames = {frame for _, frame in train}
    samples = defaultdict(list)
    for row in entries:
        if row["speaker"] in test_ids:
            samples[row["speaker"], row["recording"]].append(row)
    cases = []
    for _, rows in sorted(samples.items()):
        rank = lambda row: hashlib.sha256(f"{config['selection_seed']}/{row['audio']}".encode()).hexdigest()
        cases.extend(sorted(rows, key=rank)[:config["samples_per_recording"]])
    if {row["speaker"] for row in cases} != test_ids or any(row["frame"] not in known_frames for row in cases):
        raise ValueError("Test source contains missing speakers or unseen labels")
    # Keep data metadata local and publish only anonymized numbers/semantic ranks.
    case_index = {row["audio"]: (i, row) for i, row in enumerate(cases, 1)}
    anonymous_ids = {speaker: i for i, speaker in enumerate(sorted(test_ids), 1)}
    indices = {family: TemplateIndex(train, family) for family in ("word", "char")}
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise FileExistsError(args.output)
    frozen = {"config": config, "source_sha256_lf": hashlib.sha256(
        Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "utc": datetime.now(timezone.utc).isoformat(), "selected_clips": len(cases),
        "train_text_frame_pairs": len(train), "supported_frames": len(known_frames),
        "selection_sha256": hashlib.sha256("\n".join(sorted(case_index)).encode()).hexdigest()}
    (args.output / "frozen.json").write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8", newline="\n")
    with zipfile.ZipFile(model_zip) as bundle:
        bundle.extractall(args.assets)
    recognize = Transcriber(args.assets / model_name)
    tested = []
    with tarfile.open(archive_path, "r|gz") as source:
        for member in source:
            selected = case_index.get(member.name)
            if selected is None:
                continue
            case, row = selected
            reference = row["reference"]
            hypothesis = normalize(recognize(to_pcm(source.extractfile(member).read())))
            ranks = {}
            for input_kind, text in (("human", hypothesis), ("reference", reference)):
                for family, index in indices.items():
                    ranked = index.rank(text)
                    ranks[f"{input_kind}_{family}"] = ranked.index(row["frame"]) + 1 if row["frame"] in ranked else None
            tested.append({"case": case, "speaker": anonymous_ids[row["speaker"]],
                           "multiword": len(reference.split()) > 1, "unseen_form": reference not in known_forms,
                           "reference_words": len(reference.split()), "errors": edit_distance(reference, hypothesis),
                           "ranks": ranks})
            if len(tested) % 20 == 0:
                print(f"Evaluated {len(tested)}/{len(cases)} human commands", flush=True)
    if len(tested) != len(cases):
        raise ValueError("Some frozen test files did not decode")
    with (args.output / "rows.jsonl").open("x", encoding="utf-8", newline="\n") as out:
        out.writelines(json.dumps(row) + "\n" for row in sorted(tested, key=lambda row: row["case"]))
    report = summarize(tested)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
