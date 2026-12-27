"""Frame-local, experimental PPE assignment in original image coordinates."""

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite

import numpy as np
from PIL import Image

from safetyvision import pose

ITEMS = {
    "helmet": ("helmet", "no_helmet"),
    "high_visibility_clothing": ("vest", "no_vest"),
}
STATES = ("detected", "potentially_missing", "not_detected", "inconclusive")
LABELS = {"person", *[label for pair in ITEMS.values() for label in pair]}
POLICY = {
    "version": "body-regions-v1",
    "helmet": (0.0, 0.32),
    "high_visibility_clothing": (0.10, 0.74),
    "coverage": 0.60,
    "ambiguity_margin": 0.15,
    "min_side_px": 16,
    "edge_px": 1,
    "crowding": 0.50,
    "min_contrast": 20,
    "min_gradient": 3,
}


@dataclass(frozen=True)
class Detection:
    label: str
    score: float
    box: tuple[float, float, float, float]


def assess(
    visibility,
    cues,
    *,
    item="high_visibility_clothing",
    cropped=False,
    disputed=False,
    uncertain_position=False,
):
    """Resolve one assessment. A score must never decide a class conflict."""
    if item not in ITEMS or not cues <= set(ITEMS[item]):
        raise ValueError("Unexpected equipment or evidence")
    if visibility not in {"sufficient", "insufficient", "unknown"}:
        raise ValueError("Invalid visibility")
    if disputed:
        return "inconclusive", "ambiguous_owner"
    if len(cues) > 1:
        return "inconclusive", "conflicting_evidence"
    if cropped:
        return "inconclusive", "region_cropped"
    if uncertain_position:
        return "inconclusive", "uncertain_position"
    if visibility == "insufficient" or (visibility == "unknown" and cues):
        return "inconclusive", "low_visibility"
    if not cues:
        return "not_detected", "no_qualifying_evidence"
    if ITEMS[item][0] in cues:
        return "detected", "worn_in_region"
    region = "head" if item == "helmet" else "torso"
    return "potentially_missing", f"visible_uncovered_{region}"


def coverage(box, region):
    x, y, r, b = box
    left, top, right, bottom = region
    return (
        max(0, min(r, right) - max(x, left))
        * max(0, min(b, bottom) - max(y, top))
        / ((r - x) * (b - y))
    )


def body_region(person, item):
    left, top, right, bottom = person
    start, end = POLICY[item]
    return left, top + start * (bottom - top), right, top + end * (bottom - top)


def eligible(box, region):
    x, y, r, b = box
    left, top, right, bottom = region
    return left <= (x + r) / 2 < right and top <= (y + b) / 2 < bottom


def assign(regions, evidence):
    """Withhold near ties and keep weakly supported positions separate."""
    owned, disputed, weak = defaultdict(list), defaultdict(list), defaultdict(list)
    for eid, cue in evidence.items():
        candidates = sorted(
            (
                (coverage(cue.box, region), pid)
                for pid, region in regions.items()
                if eligible(cue.box, region)
            ),
            reverse=True,
        )
        if not candidates:
            continue
        score, owner = candidates[0]
        if score < POLICY["coverage"]:
            for _, pid in candidates:
                weak[pid].append(eid)
            continue
        close = [pid for value, pid in candidates if score - value <= POLICY["ambiguity_margin"]]
        if len(close) > 1:
            for pid in close:
                disputed[pid].append(eid)
        else:
            owned[owner].append(eid)
    return owned, disputed, weak


def visibility(image, region, boxes, others):
    """Conservative image-quality screens. Crowding is only a proxy for occlusion."""
    w, h = image.size
    edge = POLICY["edge_px"]
    if any(min(x, y, w - r, h - b) <= edge for x, y, r, b in [region, *boxes]):
        return "insufficient", "crop"
    if any(min(r - x, b - y) < POLICY["min_side_px"] for x, y, r, b in [region, *boxes]):
        return "insufficient", "scale"
    if any(coverage(region, other) >= POLICY["crowding"] for other in others):
        return "unknown", "crowding"
    if not boxes:
        return "unknown", "no_cue"
    for box in boxes:
        patch = image.crop(box).convert("L")
        patch.thumbnail((64, 64), Image.Resampling.BILINEAR)
        if min(patch.size) < 2:
            return "insufficient", "low_detail"
        pixels = np.asarray(patch, dtype=np.float32)
        lo, hi = np.percentile(pixels, [5, 95])
        if hi - lo < POLICY["min_contrast"]:
            return "insufficient", "low_contrast"
        gradient = max(np.abs(np.diff(pixels, axis=k)).mean() for k in (0, 1))
        if gradient < POLICY["min_gradient"]:
            return "insufficient", "low_detail"
    return "sufficient", "screen_passed"


def retain(size, detections, cutoff):
    w, h = size
    if not 0 <= cutoff <= 1:
        raise ValueError("Invalid confidence cutoff")
    result = {}
    for idx, detection in enumerate(detections):
        x, y, r, b = detection.box
        if not (
            detection.label in LABELS
            and 0 <= detection.score <= 1
            and all(isfinite(v) for v in detection.box)
            and 0 <= x < r <= w
            and 0 <= y < b <= h
        ):
            raise ValueError("Invalid detection")
        if detection.score >= cutoff:
            result[idx] = detection
    return result


def review_frame(image, detections, *, cutoff=0.25, capability="ppe", poses=None):
    """Return IDs into the supplied frame's detections, never a persistent identity."""
    if capability not in {"people_only", "ppe"}:
        raise ValueError("Unsupported capability")
    retained = retain(image.size, detections, cutoff)
    people = {i: d.box for i, d in retained.items() if d.label == "person"}
    frame = dict(
        policy_version=POLICY["version"],
        cutoff=cutoff,
        capability=capability,
        people_count=len(people),
        reviews=None,
        counts=None,
    )
    if capability == "people_only":
        return frame
    matches = {}
    if poses is not None:
        matches = pose.match_poses(people, poses, image.size)
        frame.update(policy_version=pose.POLICY["version"], pose_matches=matches)
    reviews = {i: dict(person_detection_id=i) for i in people}
    counts = {item: dict.fromkeys(STATES, 0) for item in ITEMS}
    flagged = set()
    unassigned = set(retained) - set(people)
    for item, labels in ITEMS.items():
        regions = {i: body_region(box, item) for i, box in people.items()}
        refined = set()
        for i, j in matches.items():
            region = pose.pose_region(people[i], item, poses[j]["points"])
            if region is not None:
                regions[i] = region
                refined.add(i)
        evidence = {i: d for i, d in retained.items() if d.label in labels}
        owned, disputed, weak = assign(regions, evidence)
        for pid, region in regions.items():
            ids = owned[pid]
            cues = {evidence[i].label for i in ids}
            condition, signal = visibility(
                image,
                region,
                [evidence[i].box for i in ids],
                (box for i, box in people.items() if i != pid),
            )
            if pid in refined:
                # A shifted region cannot restore a truncated or undersized source.
                left, top, right, bottom = body_region(people[pid], item)
                if min(left, top, image.width - right, image.height - bottom) <= POLICY["edge_px"]:
                    condition, signal = "insufficient", "crop"
                elif min(right - left, bottom - top) < POLICY["min_side_px"]:
                    condition, signal = "insufficient", "scale"
            state, reason = assess(
                condition,
                cues,
                item=item,
                cropped=signal == "crop",
                disputed=bool(disputed[pid]),
                uncertain_position=bool(weak[pid]),
            )
            decisive = state in ("detected", "potentially_missing")
            if decisive:
                unassigned.difference_update(ids)
            reviews[pid][item] = dict(
                state=state,
                reason_code=reason,
                region=region,
                visibility=condition,
                signal=signal,
                evidence_ids=ids if decisive else [],
                withheld_ids=[] if decisive else sorted(ids + disputed[pid] + weak[pid]),
            )
            if poses is not None:
                reviews[pid][item]["region_source"] = "pose" if pid in refined else "geometry"
            counts[item][state] += 1
            if state == "potentially_missing":
                flagged.add(pid)
    frame.update(
        reviews=list(reviews.values()),
        unassigned_ids=sorted(unassigned),
        counts=dict(
            flagged_people=len(flagged),
            by_equipment=counts,
            possible_missing_items=sum(c["potentially_missing"] for c in counts.values()),
        ),
    )
    return frame
