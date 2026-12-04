"""Text statistics and calibrated scene features for a train-only demo index."""

from collections import Counter
from dataclasses import dataclass
import re

import numpy as np


COLORS = ("red", "green")
SIDES = ("right", "left")  # negative and positive world y, respectively
ALIASES = {
    "block": "cube", "brick": "cube", "piece": "cube",
    "scarlet": "red", "crimson": "red", "ruby": "red",
    "emerald": "green", "jade": "green",
    "bin": "tray", "container": "tray", "basket": "tray",
    "transfer": "move", "put": "move", "place": "move",
    "deposit": "move", "drop": "move", "relocate": "move",
}
STOP_WORDS = set("a the an to in into with please can you would could i'd like on over it and of".split())
GALLERY_CAPTIONS = (
    "Move the {color} cube on the {side} into the tray.",
    "Place the {side} {color} block inside the tray.",
    "Pick the {color} piece from the {side} and put it in the tray.",
)
COLOR_QUERIES = (
    "Could you drop the {alias} piece inside the basket?",
    "Transfer the {alias} brick to the container.",
    "In the tray, I'd like the {alias} cube.",
    "Please relocate the {alias} block over to the bin.",
)
SIDE_QUERIES = (
    "From the {side}, bring that cube over to the bin.",
    "The piece on your {side} should end up in the basket.",
    "Could you deposit the block from the {side} lane into the tray?",
    "Relocate whichever brick is on the {side} into the container.",
)


def words(phrase):
    return re.findall(r"[a-z]+(?:'[a-z]+)?", phrase.lower())


def tokens(phrase):
    return [ALIASES.get(word, word) for word in words(phrase) if word not in STOP_WORDS]


def requested_anchor(phrase):
    terms = set(tokens(phrase))
    colors = [index for index, name in enumerate(COLORS) if name in terms]
    sides = [index for index, name in enumerate(SIDES) if name in terms]
    return (colors[0] if len(colors) == 1 else None, sides[0] if len(sides) == 1 else None)


def side_of(xyz):
    return int(xyz[1] > 0)


def family(pick_xyz, goal):
    return "same_side" if side_of(pick_xyz) == side_of(goal) else "across"


def test_phrase(index, spec):
    variant = index // 2 % len(COLOR_QUERIES)
    if index % 2:
        return SIDE_QUERIES[variant].format(side=SIDES[side_of(spec.positions[spec.target])]), "side"
    color_aliases = (("scarlet", "crimson", "ruby", "red"), ("emerald", "jade", "green", "green"))
    return COLOR_QUERIES[variant].format(alias=color_aliases[spec.target][variant]), "color"


@dataclass(frozen=True)
class Demonstration:
    scene_id: int
    color: int
    caption: str
    pick_xyz: list
    goal: list
    offsets: list

    @property
    def family(self):
        return family(self.pick_xyz, self.goal)


class DemoIndex:
    def __init__(self, examples):
        self.examples = sorted(examples, key=lambda example: example.scene_id)
        if not self.examples:
            raise ValueError("A demo index requires at least one successful demonstration")
        counts = Counter()
        for example in self.examples:
            counts.update(set(tokens(example.caption)))
        self.idf = {
            term: np.log((1 + len(self.examples)) / (1 + frequency)) + 1
            for term, frequency in sorted(counts.items())
        }
        self.vocabulary = list(self.idf)
        self.matrix = np.stack([self.vector(example.caption) for example in self.examples])

    def vector(self, phrase):
        counts = Counter(tokens(phrase))
        weights = np.array([counts[term] * self.idf[term] for term in self.vocabulary])
        magnitude = np.linalg.norm(weights)
        return weights / magnitude if magnitude else weights

    def rank(self, phrase, observations=None, goal=None, exclude=None):
        desired_color, desired_side = requested_anchor(phrase)
        if desired_color is None and desired_side is None:
            return []
        scores = self.matrix @ self.vector(phrase)
        candidates = []
        for example, text_score in zip(self.examples, scores):
            if example.scene_id == exclude or (desired_color is not None and example.color != desired_color):
                continue
            score = float(text_score)
            if observations is not None:
                pick = observations[example.color]["xyz"]
                if pick is None or (desired_side is not None and side_of(pick) != desired_side):
                    continue
                side_similarity = float(family(pick, goal) == example.family)
                # Compare the transport displacement across scenes in world XY.
                delta = (np.asarray(goal) - pick)[:2]
                demo_delta = (np.asarray(example.goal) - example.pick_xyz)[:2]
                displacement_similarity = np.exp(-np.linalg.norm(delta - demo_delta) / 0.06)
                score += 1.0 * side_similarity + 0.5 * float(displacement_similarity)
            candidates.append((-score, example.scene_id, example))
        return [entry[2] for entry in sorted(candidates)]


def direct_color(phrase, observations):
    color, side = requested_anchor(phrase)
    if color is not None:
        return color
    if side is not None:
        matches = [
            index for index, detection in enumerate(observations)
            if detection["xyz"] is not None and side_of(detection["xyz"]) == side
        ]
        if len(matches) == 1:
            return matches[0]
    return None


def relevant_rank(examples, target_color, target_family):
    return next(
        (rank for rank, example in enumerate(examples, start=1)
         if example.color == target_color and example.family == target_family),
        None,
    )


def word_errors(reference, hypothesis):
    """Levenshtein edits over normalized orthographic words."""
    reference, hypothesis = words(reference), words(hypothesis)
    previous = list(range(len(hypothesis) + 1))
    for index, original in enumerate(reference, start=1):
        row = [index]
        for position, observed in enumerate(hypothesis, start=1):
            row.append(min(row[-1] + 1, previous[position] + 1,
                           previous[position - 1] + (original != observed)))
        previous = row
    return previous[-1], len(reference)
