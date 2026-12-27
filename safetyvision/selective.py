"""Decide when to request silhouettes from detector boxes and local edge evidence."""

from itertools import combinations

import numpy as np
from PIL import Image

from safetyvision.association import ITEMS, body_region, coverage, eligible, retain

POLICY = dict(
    version="selective-v1",
    overlap=0.15,
    contrast=32,
    continuity=0.70,
    extension=0.50,
    interior=0.20,
    shared_span=0.40,
)


def crossing(image, box):
    """Find a persistent, nearly vertical or horizontal edge through an absence cue."""
    x, y, r, b = box
    w, h = r - x, b - y
    if min(w, h) < 16:
        return None
    # The central 48 pixels span the cue. The remaining 12 on each side test continuation.
    extent = (x - w / 4, y - h / 4, r + w / 4, b + h / 4)
    if extent[0] < 0 or extent[1] < 0 or extent[2] > image.width or extent[3] > image.height:
        return None
    patch = image.resize((72, 72), Image.Resampling.BILINEAR, box=extent).convert("L")
    pixels = np.asarray(patch, dtype=np.int16)
    rows = np.arange(72)[:, None, None]
    drift = np.arange(-8, 9, 2)[None, :, None]
    centers = np.arange(12, 60)[None, None, :]
    columns = centers + np.rint(drift * (rows - 35.5) / 71).astype(int)
    best = None
    for horizontal, scan in enumerate((pixels, pixels.T)):
        gradient = scan[rows, columns + 2] - scan[rows, columns - 2]
        for sign in (-1, 1):
            hits = gradient * sign >= POLICY["contrast"]
            middle = hits[12:60].mean(axis=0)
            extension = np.minimum(hits[:12].mean(axis=0), hits[60:].mean(axis=0))
            scores = np.where(
                (middle >= POLICY["continuity"]) & (extension >= POLICY["extension"]),
                middle + extension,
                0,
            )
            i, j = np.unravel_index(scores.argmax(), scores.shape)
            if scores[i, j] and (best is None or scores[i, j] > best[0]):
                ends = []
                for k in (0, 71):
                    u, v = (columns[k, i, j] + 0.5) / 72, (k + 0.5) / 72
                    if horizontal:
                        u, v = v, u
                    ends.extend([float(extent[0] + 1.5 * w * u), float(extent[1] + 1.5 * h * v)])
                best = scores[i, j], ends
    return best[1] if best else None


def intersection(line, box):
    """Return the transverse position if the edge spans enough of the cue."""
    a, b, c, d = line
    x, y, r, t = box
    if abs(c - a) > abs(d - b):
        a, b, c, d = b, a, d, c
        x, y, r, t = y, x, t, r
    lo, hi = max(b, y), min(d, t)
    if hi <= lo:
        return None
    pos = (a + (c - a) * ((lo + hi) / 2 - b) / (d - b) - x) / (r - x)
    if 0 <= pos <= 1 and (hi - lo) / (t - y) >= POLICY["shared_span"]:
        return pos
    return None


def obstructions(image, accepted, people):
    """Ignore peripheral edges unless they also cross another region of the same person."""
    targets = {}
    for eid, det in accepted.items():
        if not det.label.startswith("no_"):
            continue
        item = next(name for name, labels in ITEMS.items() if det.label in labels)
        owners = {i for i, p in enumerate(people) if eligible(det.box, body_region(p, item))}
        if owners:
            targets[eid] = owners
    lines = {}
    for eid, owners in targets.items():
        line = crossing(image, accepted[eid].box)
        if line is None:
            continue
        position = intersection(line, accepted[eid].box)
        if position is None:
            continue
        if POLICY["interior"] <= position <= 1 - POLICY["interior"]:
            lines[eid] = line
        for other, neighbors in targets.items():
            if (
                owners & neighbors
                and accepted[eid].label != accepted[other].label
                and intersection(line, accepted[other].box) is not None
            ):
                lines[eid] = lines[other] = line
    return lines


def plan(image, detections, cutoff=0.25):
    """Only detector outputs and the source image are available at routing time."""
    accepted = retain(image.size, detections, cutoff)
    people = [d.box for d in accepted.values() if d.label == "person"]
    reasons = []
    if any(
        max(coverage(a, b), coverage(b, a)) >= POLICY["overlap"] for a, b in combinations(people, 2)
    ):
        reasons.append("overlap")
    if any(
        sum(
            d.label in labels and eligible(d.box, body_region(person, item))
            for d in accepted.values()
        )
        > 1
        for person in people
        for item, labels in ITEMS.items()
    ):
        reasons.append("multiple_cues")
    lines = obstructions(image, accepted, people)
    if lines:
        reasons.append("possible_obstruction")
    return dict(reasons=reasons, lines=lines)
