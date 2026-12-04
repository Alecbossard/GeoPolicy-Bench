"""Paired human, V5 eSpeak and clean-text command evaluation for GeoPolicy V5.1."""

from argparse import ArgumentParser
import ast
import csv
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tarfile
from time import perf_counter
from urllib.request import Request, urlopen
import wave
import zipfile

import numpy as np
from scipy.signal import resample_poly

from geopolicy_v5.retrieval import COLORS, SIDES, DemoIndex, Demonstration, side_of, word_errors, words
from geopolicy_v5.speech import MODEL_NAME, MODEL_SHA256, SAMPLE_RATE, Transcriber, noisy_pcm, prepare_vosk, sha256, synthesize


ROOT = Path(__file__).resolve().parents[2]
GSC_RE = re.compile(r"(left|right)/([0-9a-f]{8})_nohash_\d+\.wav")
V5_VOICES = ("en-us", "en-us+f3")
V5_SPEEDS = (145, 165)
TIMER_INTENTS = {"SetAlarm": ("alarm", "green"), "SetTimer": ("timer", "red")}


@dataclass(frozen=True)
class Case:
    source: str
    member: str | None
    speaker: str | None
    reference: str
    anchor: str
    scene_id: int


def translate_transcript(source, hypothesis):
    """Only unambiguous anchors in the transcript can trigger retrieval."""
    vocabulary = set(words(hypothesis))
    if source == "gsc":
        matches = vocabulary & set(SIDES)
    elif source == "timers":
        matches = {color for word, color in TIMER_INTENTS.values() if word in vocabulary}
    else:
        raise ValueError(f"Unknown speech corpus: {source}")
    return next(iter(matches)) if len(matches) == 1 else None


def to_pcm(payload):
    """Convert 16/24-bit integer WAV to mono, preserving in-recording noise."""
    with wave.open(io.BytesIO(payload), "rb") as wav:
        width, channels, hz = wav.getsampwidth(), wav.getnchannels(), wav.getframerate()
        raw = wav.readframes(wav.getnframes())
    if width == 2:
        decoded = np.frombuffer(raw, dtype="<i2")
    elif width == 3:
        components = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        decoded = components @ np.array([1, 256, 65_536], dtype=np.int32)
        decoded = (decoded ^ (1 << 23)) - (1 << 23)
    else:
        raise ValueError(f"Unrecognized PCM width: {width}")
    signal = decoded.reshape(-1, channels).mean(axis=1)
    if hz != SAMPLE_RATE:
        factor = math.gcd(hz, SAMPLE_RATE)
        signal = resample_poly(signal, SAMPLE_RATE // factor, hz // factor)
    return noisy_pcm(signal, None, noise_seed=0)


def download_asset(metadata, directory):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / metadata["filename"]
    if not path.exists():
        part = path.with_suffix(path.suffix + ".partial")
        with urlopen(metadata["url"], timeout=45) as source, part.open("wb") as target:
            shutil.copyfileobj(source, target, 1024 * 1024)
        if sha256(part) != metadata["sha256"]:
            raise ValueError(f"Downloaded SHA-256 differs: {part}")
        part.replace(path)
    if sha256(path) != metadata["sha256"]:
        raise ValueError(f"Cached SHA-256 differs: {path}")
    return path


def select_gsc(names, count, seed, first):
    candidates = sorted((name, match[1], match[2]) for name in names
                        if (match := GSC_RE.fullmatch(name.removeprefix("./"))))
    cases, used = [], set()
    for side in sorted(SIDES):
        choices = sorted((item for item in candidates if item[1] == side),
                         key=lambda item: hashlib.sha256(f"{seed}/{item[0]}".encode()).hexdigest())
        start = len(cases)
        for name, anchor, speaker in choices:
            if speaker in used:
                continue
            used.add(speaker)
            cases.append(Case("gsc", name, speaker, anchor, anchor, first + len(cases)))
            if len(cases) - start == count:
                break
        if len(cases) - start != count:
            raise ValueError(f"Insufficient distinct official test speakers for {side}")
    return cases


class RangeZip(io.RawIOBase):
    """Seek the official ZIP64 archive with public HTTP byte ranges."""

    def __init__(self, source):
        self.source = source
        self.offset = 0
        self.cache_offset = 0
        self.cache = b""

    def tell(self):
        return self.offset

    def seek(self, offset, whence=0):
        self.offset = offset + {0: 0, 1: self.offset, 2: self.source["size"]}[whence]
        if self.offset < 0:
            raise ValueError("Negative archive offset")
        return self.offset

    def read(self, n=-1):
        start, size = self.offset, self.source["size"]
        end = size if n < 0 else min(start + n, size)
        if start >= end:
            return b""
        if not (self.cache_offset <= start and end <= self.cache_offset + len(self.cache)):
            through = min(size, max(start + 131_072, end))
            request = Request(self.source["url"], headers={"Range": f"bytes={start}-{through - 1}"})
            with urlopen(request, timeout=45) as reply:
                if reply.status != 206 or reply.headers["Content-Range"] != f"bytes {start}-{through - 1}/{size}":
                    raise IOError(f"Archive did not honor requested range {start}–{through}")
                self.cache = reply.read()
            if len(self.cache) != through - start:
                raise IOError("Truncated archive range")
            self.cache_offset = start
        self.offset = end
        return self.cache[start - self.cache_offset:end - self.cache_offset]


def select_timers(test, development, seed, first):
    dev_speakers = {row["speakerId"] for row in development}
    words_used = {row["transcription"].lower() for row in development}
    speakers = sorted({row["speakerId"] for row in test})
    if not set(speakers).isdisjoint(dev_speakers):
        raise ValueError("Official Timers test and development speakers overlap")
    eligible = []
    for row in test:
        intent = ast.literal_eval(row["semantics"])["intent"]
        if intent in TIMER_INTENTS:
            eligible.append((row, intent))
    cases = []
    for speaker in speakers:
        for intent, (_, anchor) in TIMER_INTENTS.items():
            choices = [row for row, label in eligible if label == intent and row["speakerId"] == speaker
                       and row["transcription"].lower() not in words_used]
            if not choices:
                raise ValueError(f"No held-out form for {speaker}/{intent}")
            row = min(choices, key=lambda row: hashlib.sha256(f"{seed}/{row['path']}".encode()).hexdigest())
            words_used.add(row["transcription"].lower())
            cases.append(Case("timers", row["path"], speaker, row["formatted_transcription"].lower(), anchor,
                              first + len(cases)))
    return cases


def prepare_timers(metadata, directory, seed, first):
    audio_root = directory / "timers"
    audio_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(RangeZip(metadata)) as archive:
        tables = {}
        for name, expected in metadata["tables"].items():
            payload = archive.read(name)
            if hashlib.sha256(payload).hexdigest() != expected:
                raise ValueError(f"Official metadata digest differs: {name}")
            tables[name] = list(csv.DictReader(io.StringIO(payload.decode("utf-8-sig"))))
        cases = select_timers(tables["test-real.csv"], tables["train-real.csv"] + tables["dev-real.csv"], seed, first)
        for case in cases:
            member = Path(case.member)
            if len(member.parts) != 2 or member.parts[0] != "test-real" or member.suffix != ".wav":
                raise ValueError(f"Unexpected audio path: {member}")
            path = audio_root / member.name
            data = archive.read(case.member)
            if path.exists() and path.read_bytes() != data:
                raise ValueError(f"Cached clip differs: {path}")
            path.write_bytes(data)
    return cases, audio_root


def load_cases(config, directory, *, smoke=False):
    if smoke:
        probes = (
            ("gsc", "move the left one", "left"),
            ("gsc", "move the right one", "right"),
            ("timers", "Please choose timer mode", "red"),
            ("timers", "Please select alarm mode", "green"),
        )
        return [Case(source, None, None, reference, anchor, config["scene_starts"]["smoke"] + i)
                for i, (source, reference, anchor) in enumerate(probes)], {}

    metadata = config["archives"]
    google_path = download_asset(metadata["gsc"], directory)
    with tarfile.open(google_path, "r:gz") as archive:
        cases = select_gsc((info.name for info in archive if info.isfile()),
                           config["gsc_per_side"], config["selection_seed"], config["scene_starts"]["gsc"])
    timers, audio_root = prepare_timers(metadata["timers"], directory, config["selection_seed"], config["scene_starts"]["timers"])
    cases.extend(timers)
    if len(cases) != config["expected_test_clips"]:
        raise ValueError("Unexpected number of frozen human clips")
    return cases, {"gsc": google_path, "timers": audio_root}


def load_human_audio(cases, archives):
    waveforms = {}
    if not archives:
        return waveforms
    names = {case.member for case in cases if case.source == "gsc"}
    with tarfile.open(archives["gsc"], "r|gz") as archive:
        for entry in archive:
            if entry.name in names:
                waveforms[entry.name] = archive.extractfile(entry).read()
    for case in cases:
        if case.source == "timers":
            waveforms[case.member] = (archives["timers"] / Path(case.member).name).read_bytes()
    if set(waveforms) != {case.member for case in cases}:
        raise ValueError("Could not read all frozen human clips")
    return waveforms


def compare(rows):
    results = {}
    groups = sorted({(row["source"], row["origin"]) for row in rows})
    for source, origin in groups:
        matching = [row for row in rows if (row["source"], row["origin"]) == (source, origin)]
        rank_hits = {str(k): sum(row["relevant_rank"] is not None and row["relevant_rank"] <= k
                                 for row in matching) for k in (1, 3, 5)}
        edits = sum(row["word_errors"] or 0 for row in matching)
        references = sum(row["reference_words"] or 0 for row in matching)
        results.setdefault(source, {})[origin] = {
            "n": len(matching),
            "anchored": sum(row["inferred_anchor"] is not None for row in matching),
            "correct_anchor": sum(row["inferred_anchor"] == row["anchor"] for row in matching),
            "placement_successes": sum(row["outcome"]["physical_success"] for row in matching),
            "recall_hits": rank_hits,
            "word_errors": edits if references else None,
            "reference_words": references if references else None,
            "word_edit_rate": edits / references if references else None,
        }
    return results


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def run(args):
    from geopolicy_v5.multimodal import Physics, action_record
    from geopolicy_v5.task import Task, scene

    config_bytes = args.config.read_bytes()
    config = json.loads(config_bytes)
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise FileExistsError(f"Use an empty output directory: {args.output}")
    cases, files = load_cases(config, args.assets, smoke=args.profile == "smoke")

    synthesizer = (["wsl", "-e", "bash", "scripts/v5/espeak_wsl.sh"] if args.espeak_wsl
                   else ["espeak-ng"])
    espeak_version = subprocess.check_output([*synthesizer, "--version"], text=True).split("  Data at:")[0].strip()
    if "1.51" not in espeak_version:
        raise ValueError(f"Expected eSpeak NG 1.51, got {espeak_version}")
    model_zip = args.assets / f"{MODEL_NAME}.zip"
    previous_model_zip = ROOT / "artifacts/v5/speech" / model_zip.name
    args.assets.mkdir(parents=True, exist_ok=True)
    if not model_zip.exists() and previous_model_zip.is_file():
        shutil.copyfile(previous_model_zip, model_zip)
    gallery_path = ROOT / "results/v5/multimodal/final/gallery.json"
    gallery = [Demonstration(**record) for record in json.loads(gallery_path.read_text(encoding="utf-8"))]
    index = DemoIndex(gallery)
    gallery_manifest = hashlib.sha256(gallery_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    frozen = {
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "profile": args.profile,
        "config_sha256_lf": hashlib.sha256(config_bytes.replace(b"\r\n", b"\n")).hexdigest(),
        "source_sha256_lf": hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "vosk_archive_sha256": MODEL_SHA256,
        "espeak_version": espeak_version,
        "gallery_sha256_lf": gallery_manifest,
        "gallery_size": len(gallery),
        "archives": {key: config["archives"][key] for key in files},
        "cases": [asdict(case) for case in cases],
    }
    write_json(args.output / "frozen.json", frozen)
    clips = load_human_audio(cases, files)
    transcriber = Transcriber(prepare_vosk(args.assets))
    rows, synth_cache = [], {}
    started = perf_counter()
    with Task() as task, (args.output / "rows.jsonl").open("w", encoding="utf-8", newline="\n") as log:
        physics = Physics(task)
        for i, case in enumerate(cases):
            spec = scene(case.scene_id)
            anchor = case.anchor
            if anchor in SIDES:
                target = next(j for j, pose in enumerate(spec.positions) if side_of(pose) == SIDES.index(anchor))
            else:
                target = COLORS.index(anchor)
            spec = replace(spec, target=target)
            observations = task.observe(spec, "wrist")

            voice, speed = V5_VOICES[i % 2], V5_SPEEDS[(i // 2) % 2]
            key = (case.reference, voice, speed)
            if key not in synth_cache:
                synthetic = noisy_pcm(synthesize(synthesizer, *key), None, 0)
                synth_cache[key] = (transcriber(synthetic), hashlib.sha256(synthetic.tobytes()).hexdigest())
            synth_hyp, synth_hash = synth_cache[key]
            arms = [
                ("tts_v5_recipe", synth_hyp, synth_hash),
                ("reference_text", case.reference, None),
            ]
            if case.member:
                human = clips[case.member]
                arms.append(("human", transcriber(to_pcm(human)), hashlib.sha256(human).hexdigest()))
            for origin, hypothesis, payload_hash in arms:
                inferred = translate_transcript(case.source, hypothesis)
                phrase = "" if inferred is None else f"move the {inferred} cube into the tray"
                edits, ref_len = (None, None) if origin == "reference_text" else word_errors(case.reference, hypothesis)
                decision = action_record(spec, observations, physics, index, phrase, "scene")
                row = {
                    **asdict(case), "target_color": target, "occlusion": spec.condition,
                    "origin": origin, "hypothesis": hypothesis, "inferred_anchor": inferred,
                    "word_errors": edits, "reference_words": ref_len,
                    "reference_kind": "official_word_label" if case.source == "gsc" else "official_formatted_transcription",
                    "sha256_audio": payload_hash,
                    "tts_voice": voice if origin == "tts_v5_recipe" else None,
                    "tts_wpm": speed if origin == "tts_v5_recipe" else None,
                    **decision,
                }
                rows.append(row)
                log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            if (i + 1) % 8 == 0:
                print(f"Speech cases {i + 1}/{len(cases)}", flush=True)
        physics_count = len(physics.cache)

    summary = {
        "profile": args.profile,
        "clips": len(cases),
        "observed_test_speakers": {
            source: len({case.speaker for case in cases if case.source == source and case.speaker is not None})
            for source in ("gsc", "timers")
        },
        "unique_synthetic_waveforms": len(synth_cache),
        "unique_physics_rollouts": physics_count,
        "runtime": {"python": platform.python_version(), "wall_s": perf_counter() - started},
        "metrics": compare(rows),
    }
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "final"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/v51/speech_protocol.json")
    parser.add_argument("--assets", type=Path, default=ROOT / "artifacts/v51/speech/data")
    parser.add_argument("--espeak-wsl", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
