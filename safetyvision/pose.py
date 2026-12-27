"""Match COCO poses to existing detections and estimate independent anatomical regions."""

from collections import defaultdict
from math import isfinite

POLICY = {
    "version": "pose-regions-v1",
    "min_pose_score": 0.25,
    "person_iou": 0.50,
    "match_margin": 0.10,
    "min_keypoint": 0.50,
    "head_padding": (0.14, 0.16, 0.11),
    "torso_padding": (0.15, 0.08, 0.08),
}


def overlap(a, b):
    x, y, r, bottom = a
    u, v, s, t = b
    area = max(0, min(r, s) - max(x, u)) * max(0, min(bottom, t) - max(y, v))
    return area / ((r - x) * (bottom - y) + (s - u) * (t - v) - area)


def unique_best(scores):
    ranked = sorted(scores, reverse=True)
    best, index = ranked[0]
    if best < POLICY["person_iou"] or (
        len(ranked) > 1 and best - ranked[1][0] <= POLICY["match_margin"]
    ):
        return None
    return index


def match_boxes(people, boxes):
    """Accept only distinct mutual best matches between two sets of person boxes."""
    by_person = defaultdict(list)
    reverse = {}
    for j, target in boxes.items():
        scores = []
        for i, box in people.items():
            value = overlap(box, target)
            by_person[i].append((value, j))
            scores.append((value, i))
        if scores:
            reverse[j] = unique_best(scores)
    return {
        i: j
        for i, values in by_person.items()
        if (j := unique_best(values)) is not None and reverse[j] == i
    }


def match_poses(people, poses, size):
    """No pose creates a person."""
    w, h = size
    boxes = {}
    for j, pose in enumerate(poses):
        x, y, r, b = pose["box"]
        points = pose["points"]
        if not (
            0 <= x < r <= w
            and 0 <= y < b <= h
            and 0 <= pose["score"] <= 1
            and len(points) == 17
            and all(isfinite(u) and isfinite(v) and 0 <= s <= 1 for u, v, s in points)
        ):
            raise ValueError("Invalid COCO pose")
        if pose["score"] < POLICY["min_pose_score"]:
            continue
        boxes[j] = pose["box"]
    return match_boxes(people, boxes)


def pose_region(person, item, points):
    """Use two facial landmarks or both shoulders and hips, otherwise fall back."""
    x, y, r, b = person
    h = b - y
    head = item == "helmet"
    indices = range(5) if head else (5, 6, 11, 12)
    visible = [
        (u, v)
        for i in indices
        for u, v, s in [points[i]]
        if s >= POLICY["min_keypoint"] and x <= u < r and y <= v < b
    ]
    if len(visible) < (2 if head else 4):
        return None
    xs, ys = zip(*visible, strict=True)
    dx, above, below = POLICY["head_padding" if head else "torso_padding"]
    return (
        max(x, min(xs) - dx * h),
        max(y, min(ys) - above * h),
        min(r, max(xs) + dx * h),
        min(b, max(ys) + below * h),
    )
