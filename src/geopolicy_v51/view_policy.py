"""Pre-acquisition policies for the V5.1 optional-observation study."""

from dataclasses import dataclass

import numpy as np

from geopolicy_v5.selector import features


@dataclass(frozen=True, slots=True)
class Observation:
    """Information available before buying the optional camera packet."""

    target: int
    pixel_support: tuple[int, int]
    wrist_probe: int
    price: float

    @property
    def target_pixels(self):
        return self.pixel_support[self.target]

    @property
    def distractor_pixels(self):
        return self.pixel_support[1 - self.target]


def frozen_rule(observation):
    """The contextual hand rule carried over from V5."""

    return observation.target_pixels == 0 and observation.distractor_pixels > 0


def legacy_score(observation, checkpoint):
    supports = [{"pixels": pixels} for pixels in observation.pixel_support]
    target_bin, distractor_bin = features(supports, observation.target)
    act, ask = checkpoint["q"][target_bin][distractor_bin]
    return ask - act


def health_rule(observation):
    """A fixed priority that uses the same diagnostic cue as the learners."""

    rescue_priority = 0.75 if observation.wrist_probe else 0.25
    return (rescue_priority if not observation.target_pixels else 0.0) - observation.price


def design(observation):
    missing = float(not observation.target_pixels)
    other_visible = float(bool(observation.distractor_pixels))
    probe = float(observation.wrist_probe)
    return np.array(
        [1.0, missing, other_visible, probe, missing * probe,
         missing * other_visible, probe * other_visible,
         min(observation.target_pixels / 200, 1.0),
         min(observation.distractor_pixels / 200, 1.0)],
        dtype=np.float64,
    )


def fit_value(observations, outcomes, sample, ridge):
    """Fit the paired success uplift and subtract the known fee at decision time."""

    x = np.stack([design(observations[i]) for i in sample])
    delta = outcomes[sample, 1] - outcomes[sample, 0]
    return np.linalg.solve(x.T @ x + ridge * np.eye(x.shape[1]), x.T @ delta)


def value_score(observation, weights):
    return float(np.clip(design(observation) @ weights, -1.0, 1.0) - observation.price)


def fit_linucb(observations, outcomes, sample, alpha, rng):
    """Disjoint LinUCB with two passes and a known fee on the acquisition arm."""

    dimension = len(design(observations[0]))
    covariance = np.stack([np.eye(dimension), np.eye(dimension)])
    returns = np.zeros((2, dimension))
    actions = []
    for _ in range(2):
        for index in rng.permutation(sample):
            observation = observations[index]
            x = design(observation)
            inverse_x = np.linalg.solve(covariance, np.stack([x, x])[:, :, None]).squeeze(-1)
            mean = np.einsum("ij,ij->i", returns, inverse_x)
            bonus = alpha * np.sqrt(inverse_x @ x)
            arm = int(np.argmax(mean + bonus - [0.0, observation.price]))
            covariance[arm] += np.outer(x, x)
            returns[arm] += outcomes[index, arm] * x
            actions.append(arm)
    coefficients = np.linalg.solve(covariance, returns[:, :, None]).squeeze(-1)
    return coefficients, actions


def linucb_score(observation, weights):
    act, ask = np.clip(weights @ design(observation), 0.0, 1.0)
    return float(ask - act - observation.price)


def price_matched(observations, scores, tie_order):
    """Spend the frozen rule's exact acquisition budget at each posted price."""

    quotas = {
        price: sum(frozen_rule(obs) for obs in observations if obs.price == price)
        for price in {obs.price for obs in observations}
    }
    selected = set()
    for price, quota in quotas.items():
        eligible = [i for i, obs in enumerate(observations) if obs.price == price]
        ranked = sorted(eligible, key=lambda i: (-scores[i], tie_order[i]))
        selected.update(ranked[:quota])
    return [i in selected for i in range(len(observations))]
