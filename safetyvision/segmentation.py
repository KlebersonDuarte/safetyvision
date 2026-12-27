"""Screen accepted cue links against native-resolution person masks."""

from math import ceil, floor, isfinite

import numpy as np

from safetyvision import pose

POLICY = dict(
    version="mask-support-v1",
    min_support=0.50,
    margin=0.15,
    person_iou=pose.POLICY["person_iou"],
    match_margin=pose.POLICY["match_margin"],
)


def project(size, people, evidence, instances):
    """Measure each cue box against all silhouettes, including unmatched competitors."""
    width, height = size
    boxes = {}
    support = {}
    for i, (box, mask) in enumerate(instances):
        x, y, r, b = box
        if not (
            0 <= x < r <= width
            and 0 <= y < b <= height
            and mask.shape == (height, width)
            and mask.dtype == np.bool_
            and mask.any()
        ):
            raise ValueError("Invalid person mask or coordinates")
        boxes[i] = box
    for eid, det in evidence.items():
        x, y, r, b = det.box
        patch = np.s_[floor(y) : ceil(b), floor(x) : ceil(r)]
        support[eid] = [float(mask[patch].mean()) for _, mask in instances]
    return dict(
        matches=pose.match_boxes(people, boxes), boxes=list(boxes.values()), support=support
    )


def screen(match, values):
    if not all(isfinite(v) and 0 <= v <= 1 for v in values):
        raise ValueError("Invalid mask support")
    own = values[match]
    rival = max((v for i, v in enumerate(values) if i != match), default=0)
    if own < POLICY["min_support"]:
        return "weak_mask_support"
    if own - rival <= POLICY["margin"]:
        return "competing_mask"
    return None
