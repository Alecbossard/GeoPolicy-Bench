"""Inference contract for the tabular optional-observation selector."""

from bisect import bisect_right


SUPPORT_THRESHOLDS = (1, 70, 130)


def features(fixed, target):
    """Only two observable image supports enter the decision table."""
    return tuple(
        bisect_right(SUPPORT_THRESHOLDS, fixed[index]["pixels"])
        for index in (target, 1 - target)
    )


def action(checkpoint, fixed, target):
    """True requests wrist RGB-D. Ties use the lower-cost ACT action."""
    own, other = features(fixed, target)
    act, ask = checkpoint["q"][own][other]
    return ask > act


def fuse(fixed, wrist, target):
    """Support-weighted centroids within a color class; missing views add no evidence."""
    observations = [fixed[target]] if wrist is None else [fixed[target], wrist[target]]
    available = [item for item in observations if item["xyz"] is not None and item["pixels"] > 0]
    if not available:
        return None
    total = sum(item["pixels"] for item in available)
    return [
        float(sum(item["xyz"][axis] * item["pixels"] for item in available) / total)
        for axis in range(3)
    ]
