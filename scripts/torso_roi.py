"""Try bounded person-guided crops without consulting labels or replacing detections."""

from scripts.selection import conflict

POLICY = dict(max_crops=4, max_height_960=200, min_height=24, padding_factor=1.5, min_side=160)


def contains(person, box):
    _, _, left, top, right, bottom = person
    _, _, x1, y1, x2, y2 = box
    relative_y = ((y1 + y2) / 2 - top) / (bottom - top)
    return left <= (x1 + x2) / 2 <= right and 0.1 <= relative_y <= 0.72


def targets(whole, width, height):
    """Prioritize confident small people without a torso cue in the full pass."""
    regions = []
    people = sorted((b for b in whole if b[0] == 0), key=lambda b: -b[1])
    for person in people:
        _, _, x1, y1, x2, y2 = person
        h = y2 - y1
        if h < POLICY["min_height"] or h * 960 / max(width, height) > POLICY["max_height_960"]:
            continue
        if any(b[0] in (2, 4) and contains(person, b) for b in whole):
            continue
        side = min(
            width,
            height,
            max(POLICY["min_side"], round(max(h, x2 - x1) * POLICY["padding_factor"])),
        )
        x = min(max(0, round((x1 + x2 - side) / 2)), width - side)
        y = min(max(0, round((y1 + y2 - side) / 2)), height - side)
        regions.append((person, x, y, side))
        if len(regions) == POLICY["max_crops"]:
            break
    return regions


def merge(whole, regions, outputs, limits):
    """Reject disputed ownership, contradictory crops and overlaps with existing cues."""
    people = [b for b in whole if b[0] == 0]
    result = list(whole)
    for (person, x, y, side), boxes in zip(regions, outputs, strict=True):
        candidates = []
        for left, top, right, bottom, score, category in boxes:
            if category not in (2, 4) or score < limits[int(category)]:
                continue
            if not (0 <= left < right <= side and 0 <= top < bottom <= side and score <= 1):
                raise ValueError("Invalid crop prediction")
            mapped = [int(category), score, x + left, y + top, x + right, y + bottom]
            if [p for p in people if contains(p, mapped)] == [person]:
                candidates.append(mapped)
        if len({b[0] for b in candidates}) == 1:
            best = max(candidates, key=lambda b: b[1])
            if not any(conflict(best, b) for b in result):
                result.append(best)
    return result


def refine(model, rgb, whole, limits):
    regions = targets(whole, rgb.shape[1], rgb.shape[0])
    if not regions:
        return whole
    crops = [rgb[y : y + side, x : x + side, ::-1].copy() for _, x, y, side in regions]
    results = model.predict(crops, imgsz=640, conf=0.05, device="cuda:0", verbose=False)
    return merge(whole, regions, [r.boxes.data.cpu().tolist() for r in results], limits)
