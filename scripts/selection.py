"""Filter original-pixel boxes before supplementing full predictions."""

from scripts.prepare_ppe import NAMES

SMALL_SHA = "a603ef53c398f669059caaee87c6bc902fc09e2252477de5837e139baeb4311c"
GRID = tuple(i / 100 for i in range(5, 95, 5))


def conflict(a, b):
    """Do two predictions describe the same person, head or torso region?"""
    if (0, 1, 2, 1, 2)[a[0]] != (0, 1, 2, 1, 2)[b[0]]:
        return False
    _, _, x1, y1, x2, y2 = a
    _, _, u1, v1, u2, v2 = b
    intersection = max(0, min(x2, u2) - max(x1, u1)) * max(0, min(y2, v2) - max(y1, v1))
    return intersection >= 0.5 * min((x2 - x1) * (y2 - y1), (u2 - u1) * (v2 - v1))


def supplement(whole, sliced, long_side):
    result = list(whole)
    for box in sorted(sliced, key=lambda b: -b[1]):
        _, _, x1, y1, x2, y2 = box
        if min(x2 - x1, y2 - y1) * 640 / long_side < 8 and not any(
            conflict(box, other) for other in result
        ):
            result.append(box)
    return result


def select(whole, limits, sliced=None, long_side=None):
    if len(limits) != len(NAMES) or any(value not in GRID for value in limits):
        raise ValueError("Unexpected per-class confidence limits")

    def accepted(boxes):
        return [box for box in boxes if box[1] >= limits[box[0]]]

    base = accepted(whole)
    if sliced is None:
        return base
    return supplement(base, accepted(sliced), long_side)
