"""Experimental suppression for isolated, nested person boxes. Never edit detector output."""

from collections import Counter

from safetyvision.association import coverage


def upper_body(inner, outer):
    x, y, r, b = inner
    left, top, right, bottom = outer
    w, h = right - left, bottom - top
    return (
        0.55 * w <= r - x <= 1.1 * w
        and 0.20 * h <= b - y <= 0.60 * h
        and abs(y - top) <= 0.08 * h
        and abs((x + r) - (left + right)) <= 0.40 * w
        and coverage(inner, outer) >= 0.90
    )


def nested_people(boxes):
    """Map smaller to larger frame-local IDs. Preserve ambiguous groups unchanged."""
    candidates = [
        (i, j) for i, a in boxes.items() for j, b in boxes.items() if i != j and upper_body(a, b)
    ]
    degree = Counter(k for pair in candidates for k in pair)
    return {i: j for i, j in candidates if degree[i] == degree[j] == 1}
