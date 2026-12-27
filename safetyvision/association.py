"""Frame-local, experimental PPE assignment in original image coordinates."""

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite

import numpy as np
from PIL import Image

from safetyvision import pose, segmentation

ITEMS = {
    "helmet": ("helmet", "no_helmet"),
    "high_visibility_clothing": ("vest", "no_vest"),
}
STATES = ("detected", "potentially_missing", "not_detected", "inconclusive")
LABELS = {"person", *[label for pair in ITEMS.values() for label in pair]}
GUARDED_VERSION = "ownership-v2"
DUPLICATE_IOU = 0.50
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


def assign(regions, evidence, *, guarded=False):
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
        close = [
            pid
            for value, pid in candidates
            if score - value <= POLICY["ambiguity_margin"]
            or (guarded and value >= POLICY["coverage"])
        ]
        if len(close) > 1:
            for pid in close:
                disputed[pid].append(eid)
        else:
            owned[owner].append(eid)
    return owned, disputed, weak


def reconcile(fixed, refined):
    """Only a unique owner shared by both region models can keep a cue."""
    owned, disputed, weak = defaultdict(list), defaultdict(list), defaultdict(list)
    votes = defaultdict(list)
    for accepted, contested, uncertain in (fixed, refined):
        for source, kind in ((accepted, "owned"), (contested, "disputed"), (uncertain, "weak")):
            for pid, ids in source.items():
                for eid in ids:
                    votes[eid].append((pid, kind))
    for eid, choices in votes.items():
        people = {pid for pid, _ in choices}
        if len(people) > 1:
            for pid in people:
                disputed[pid].append(eid)
        else:
            pid = people.pop()
            target = owned if choices == [(pid, "owned")] * 2 else weak
            target[pid].append(eid)
    return owned, disputed, weak


def combined_coverage(region, others):
    """Sweep clipped rectangles in x and merge y intervals to avoid counting pixels twice."""
    left, top, right, bottom = region
    clips = [
        (max(x, left), max(y, top), min(r, right), min(b, bottom))
        for x, y, r, b in others
        if x < right and r > left and y < bottom and b > top
    ]
    edges = sorted({edge for x, _, r, _ in clips for edge in (x, r)})
    area = 0.0
    for start, end in zip(edges, edges[1:], strict=False):
        cursor = top
        for y, b in sorted((y, b) for x, y, r, b in clips if x <= start < r):
            area += (end - start) * max(0, b - max(cursor, y))
            cursor = max(cursor, b)
    return area / ((right - left) * (bottom - top))


def visibility(image, region, boxes, others, *, guarded=False):
    """Conservative image-quality screens. Crowding is only a proxy for occlusion."""
    w, h = image.size
    edge = POLICY["edge_px"]
    if any(min(x, y, w - r, h - b) <= edge for x, y, r, b in [region, *boxes]):
        return "insufficient", "crop"
    if any(min(r - x, b - y) < POLICY["min_side_px"] for x, y, r, b in [region, *boxes]):
        return "insufficient", "scale"
    if guarded:
        if combined_coverage(region, others) >= POLICY["crowding"]:
            return "unknown", "crowding"
    elif any(coverage(region, other) >= POLICY["crowding"] for other in others):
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


def review_frame(
    image,
    detections,
    *,
    cutoff=0.25,
    capability="ppe",
    poses=None,
    guarded=False,
    instances=None,
    obstructions=None,
):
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
    if guarded:
        frame["policy_version"] = GUARDED_VERSION + ("+pose" if poses is not None else "")
    if instances is not None:
        if guarded or poses is not None:
            raise ValueError("Mask screening requires the fixed geometry control")
        cues = {i: d for i, d in retained.items() if i not in people}
        masks = segmentation.project(image.size, people, cues, instances)
        frame.update(policy_version=segmentation.POLICY["version"], masks=masks)
    reviews = {i: dict(person_detection_id=i) for i in people}
    counts = {item: dict.fromkeys(STATES, 0) for item in ITEMS}
    flagged = set()
    unassigned = set(retained) - set(people)
    for item, labels in ITEMS.items():
        fixed = {i: body_region(box, item) for i, box in people.items()}
        regions = fixed.copy()
        refined = set()
        for i, j in matches.items():
            region = pose.pose_region(people[i], item, poses[j]["points"])
            if region is not None:
                regions[i] = region
                refined.add(i)
        evidence = {i: d for i, d in retained.items() if d.label in labels}
        assignment = assign(regions, evidence, guarded=guarded)
        if guarded and refined:
            assignment = reconcile(assign(fixed, evidence, guarded=True), assignment)
        owned, disputed, weak = assignment
        for pid, region in regions.items():
            ids = owned[pid]
            cues = {evidence[i].label for i in ids}
            boxes = [evidence[i].box for i in ids]
            separate = (
                guarded
                and len(cues) == 1
                and any(
                    pose.overlap(a, b) < DUPLICATE_IOU
                    for j, a in enumerate(boxes)
                    for b in boxes[j + 1 :]
                )
            )
            others = [box for i, box in people.items() if i != pid]
            condition, signal = visibility(
                image,
                region,
                boxes,
                others,
                guarded=guarded,
            )
            if pid in refined:
                # A shifted region cannot restore a truncated or undersized source.
                left, top, right, bottom = fixed[pid]
                if min(left, top, image.width - right, image.height - bottom) <= POLICY["edge_px"]:
                    condition, signal = "insufficient", "crop"
                elif min(right - left, bottom - top) < POLICY["min_side_px"]:
                    condition, signal = "insufficient", "scale"
                elif (
                    guarded
                    and condition == "sufficient"
                    and combined_coverage(fixed[pid], others) >= POLICY["crowding"]
                ):
                    condition, signal = "unknown", "crowding"
            state, reason = assess(
                condition,
                cues,
                item=item,
                cropped=signal == "crop",
                disputed=bool(disputed[pid]) or separate,
                uncertain_position=bool(weak[pid]),
            )
            decisive = state in ("detected", "potentially_missing")
            rejected = {}
            if instances is not None and decisive and pid in masks["matches"]:
                match = masks["matches"][pid]
                for eid in ids:
                    issue = segmentation.screen(match, masks["support"][eid])
                    if issue:
                        rejected[eid] = issue
                if len(rejected) == len(ids):
                    state, reason = "inconclusive", "ambiguous_owner"
                    decisive = False
                else:
                    ids = [eid for eid in ids if eid not in rejected]
            if (
                state == "potentially_missing"
                and obstructions
                and any(i in obstructions for i in ids)
            ):
                state, reason = "inconclusive", "possible_obstruction"
                condition, signal = "unknown", "linear_edge"
                decisive = False
                ids = owned[pid]
            if decisive:
                unassigned.difference_update(ids)
            reviews[pid][item] = dict(
                state=state,
                reason_code=reason,
                region=region,
                visibility=condition,
                signal=signal,
                evidence_ids=ids if decisive else [],
                withheld_ids=sorted(rejected)
                if decisive
                else sorted(ids + disputed[pid] + weak[pid]),
            )
            if instances is not None:
                reviews[pid][item]["mask_rejections"] = rejected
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
