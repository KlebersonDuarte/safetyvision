"""Compare clothing states on identical person matches, with private references."""

import argparse
import json
from collections import Counter
from pathlib import Path

from safetyvision.association import POLICY, body_region, coverage, eligible, visibility
from safetyvision.images import decode
from scripts.association_report import align
from scripts.error_review import detection
from scripts.external_review import references
from scripts.holdout_report import ratio
from scripts.people_benchmark import datasets, pixels
from scripts.people_report import CLOTHING, reference_data, timing
from scripts.people_sample import REVIEW_COUNT
from scripts.pilot import checked
from scripts.torso_crops import ABSENT, ARMS, CONFIG, EXTRA_SHA, SOURCE, original, targets

CROP_SHA = "8ead1f659f468d99bb0fd1e709f40d7c3574ddb4e55560f5917bbd471275067b"
POLICIES = ("baseline", "recover", "confirm", "advisory")


def project(crop):
    x, y, right, bottom = crop["rect"]
    for left, top, r, b, score, k in crop["boxes"]:
        if not (
            k in (2, 4)
            and CONFIG["cutoff"] <= score <= 1
            and 0 <= left < r <= right - x
            and 0 <= top < b <= bottom - y
        ):
            raise ValueError("Invalid crop detection")
        yield int(k), (x + left, y + top, x + r, y + b)


def inspect_crop(image, frame, pid, crop):
    regions = {p["person_detection_id"]: p[CLOTHING]["region"] for p in frame["reviews"]}
    others = [frame["boxes"][i][2:] for i in regions if i != pid]
    evidence = set()
    for k, box in project(crop):
        candidates = [i for i, region in regions.items() if eligible(box, region)]
        if pid not in candidates:
            continue
        if len(candidates) > 1 or coverage(box, regions[pid]) < POLICY["coverage"]:
            evidence.add("uncertain")
            continue
        quality, _ = visibility(image, regions[pid], [box], others, guarded=True)
        if quality != "sufficient":
            evidence.add("uncertain")
        else:
            evidence.add("vest" if k == 2 else "no_vest")
    return evidence


def head_risk(person, crop):
    """Post-hoc screen for a vest cut by the crop top or centered on the head."""
    head = body_region(person, "helmet")
    return any(
        k == 2 and (box[1] <= crop["rect"][1] + POLICY["edge_px"] or eligible(box, head))
        for k, box in project(crop)
    )


def decide(state, cues, policy, *, risk=False):
    """Never generate a new absence. A contradictory view can only defer a flag."""
    if policy not in POLICIES:
        raise ValueError("Invalid policy")
    if policy == "baseline" or cues is None:
        return state
    if policy == "advisory" and (risk or state != "not_detected"):
        return state
    if state == "not_detected" and cues == {"vest"}:
        return "detected"
    if state == ABSENT:
        if "vest" in cues or (policy == "confirm" and cues != {"no_vest"}):
            return "inconclusive"
    return state


def review(image, frame, crops):
    regions = targets(frame, *image.size)
    if regions != {pid: crop["rect"] for pid, crop in crops.items()}:
        raise ValueError("Different crop selection")
    decisions = {}
    for p in frame["reviews"]:
        pid = p["person_detection_id"]
        state = p[CLOTHING]["state"]
        crop = crops.get(str(pid))
        cues = inspect_crop(image, frame, pid, crop) if crop else None
        risk = bool(crop and head_risk(frame["boxes"][pid][2:], crop))
        decisions[pid] = dict(
            head_risk=risk,
            cues=sorted(cues) if cues is not None else None,
            **{policy: decide(state, cues, policy, risk=risk) for policy in POLICIES},
        )
    return decisions


def score(entries, policy, unmatched):
    matrix = Counter((d["expected"], d[policy]) for d in entries)
    counts = Counter(d["expected"] for d in entries)
    tp = matrix[ABSENT, ABSENT]
    fp = matrix["detected", ABSENT]
    return dict(
        people=len(entries),
        equipped=counts["detected"],
        recognized=matrix["detected", "detected"],
        false_presence=matrix[ABSENT, "detected"],
        absences=counts[ABSENT],
        flags=tp,
        false_flags=fp,
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, counts[ABSENT]),
        unclear=counts["inconclusive"],
        flagged_unclear=matrix["inconclusive", ABSENT],
        flagged_unmatched=unmatched,
        deferred=sum(d[policy] == "inconclusive" for d in entries),
        missed_people=sum(d[policy] == "missed_person" for d in entries),
    )


def reference_sets(key, rows, extra):
    refs, entries = reference_data(SOURCE, key, rows)
    entries = [e for e in entries if e["item"] == CLOTHING]
    if key == "chvg":
        for row, states in zip(rows[REVIEW_COUNT:], extra, strict=True):
            for e in references(row, states, [None] * len(states)):
                entries.append(dict(row=row["row_id"], **e))
    grouped = {}
    for e in entries:
        grouped.setdefault(e["row"], {})[e["person"]] = e["expected"]
    return refs, grouped


def compare(rows, refs, grouped, frames, measured):
    ids = {str(row["row_id"]) for row in rows}
    if ids != set(frames) or ids != set(measured):
        raise ValueError("Missing or extra frames")
    entries = []
    unmatched = Counter()
    times = []
    changes = []
    for row in rows:
        idx = row["row_id"]
        frame, sample = frames[str(idx)], measured[str(idx)]
        image = decode(pixels(SOURCE, row), "image/jpeg")[0]
        decisions = review(image, frame, sample["crops"])
        if sample["crops"]:
            times.append(sample["ms"])
        for pid, decision in decisions.items():
            if any(decision[p] != decision["baseline"] for p in POLICIES):
                changes.append(dict(row=idx, pid=pid, **decision))
        if idx not in grouped:
            continue
        boxes = [detection(v, *image.size) for v in frame["boxes"]]
        mapping = align(refs[idx], boxes)
        for pid in decisions.keys() - set(mapping.values()):
            unmatched.update(p for p in POLICIES if decisions[pid][p] == ABSENT)
        for j, expected in grouped[idx].items():
            pid = mapping.get(j)
            state = decisions[pid] if pid is not None else dict.fromkeys(POLICIES, "missed_person")
            entries.append(dict(row=idx, person=j, pid=pid, expected=expected, **state))
    summary = dict(
        policies={p: score(entries, p, unmatched[p]) for p in POLICIES},
        active=len(times),
        crops=sum(len(frame["crops"]) for frame in measured.values()),
        active_ms=timing(times) if times else None,
    )
    return summary, dict(entries=entries, changes=changes)


def run(folder):
    capture = json.loads(checked(folder / "crops.json", CROP_SHA))
    if capture["config"] != CONFIG:
        raise ValueError("Unexpected configuration")
    extra = json.loads(checked(folder / "more.json", EXTRA_SHA))
    summary, details = {}, {}
    for key, rows in datasets(SOURCE).items():
        refs, grouped = reference_sets(key, rows, extra)
        group = capture["groups"][key]
        summary[key] = dict(peak_mib=group["peak_mib"])
        details[key] = {}
        for arm in ARMS:
            result, records = compare(
                rows, refs, grouped, original(arm)[key]["records"], group["records"][arm]
            )
            summary[key][arm], details[key][arm] = result, records
            print(key, arm, result["active"], result["crops"])
    for name, data in (("summary", summary), ("details", details)):
        (folder / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
