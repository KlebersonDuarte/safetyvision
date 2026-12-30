"""Score the locked CHVG suffix without rerunning either detector."""

import argparse
import json
from collections import Counter
from pathlib import Path

from safetyvision.association import Detection
from safetyvision.images import decode
from safetyvision.inference import LABELS
from scripts.clothing_capture import PROFILE, READINGS, REFERENCE, frames
from scripts.external_review import STATES, assess, links
from scripts.holdout_report import ratio
from scripts.pilot import checked
from scripts.torso_crops import ABSENT, CLOTHING
from scripts.torso_decisions import review

GPU_SHA = "0e8e3c45c1cdaf0a9834285dd65c5a45554398f612c61ead65cb1e5ed16ff120"
ARMS = ("control", "split", "candidate")


def references(folder):
    rows = json.loads(checked(folder / "reference.json", REFERENCE))
    readings = json.loads(checked(folder / "readings.json", READINGS))
    for row, states, frame in zip(rows, readings, frames(folder), strict=True):
        if any(row[key] != value for key, value in frame.items()):
            raise ValueError("Incorrect reference order")
        if len(row["person"]) != len(states) or not set(states) <= STATES.keys():
            raise ValueError("Incomplete readings")
    return rows, readings


def measure(row, states, frame, suggestions=None):
    predictions = [Detection(LABELS[k], s, tuple(box)) for k, s, *box in frame["boxes"]]
    mapping = links(row, predictions)
    by_id = {p["person_detection_id"]: p[CLOTHING] for p in frame["reviews"]}
    if suggestions is not None and by_id.keys() != suggestions.keys():
        raise ValueError("Different people after crop review")
    expected = {mapping[i]: STATES[s] for i, s in enumerate(states) if i in mapping}
    changes = []
    for pid, item in by_id.items():
        if suggestions is None or suggestions[pid]["advisory"] == item["state"]:
            continue
        if item["state"] != "not_detected" or suggestions[pid]["advisory"] != "detected":
            raise ValueError("Forbidden change to the baseline")
        changes.append(dict(row=row["row_id"], pid=pid, expected=expected.get(pid, "unmatched")))
        by_id[pid] = dict(item, state="detected", reason_code="advisory")
    decisions = []
    for j, code in enumerate(states):
        pid = mapping.get(j)
        item = by_id.get(pid, {})
        decisions.append(
            dict(
                row=row["row_id"],
                person=j,
                pid=pid,
                expected=STATES[code],
                actual=item.get("state", "missed_person"),
                reason=item.get("reason_code", "missed_person"),
                ownership="no_reference",
            )
        )
    extras = [v["state"] for pid, v in by_id.items() if pid not in expected]
    return decisions, extras, changes


def summarize(decisions, extras):
    result = assess(decisions, extras.count(ABSENT))
    found = len(decisions) - result["missed_people"]
    result.update(
        person_tp=found,
        person_fp=len(extras),
        person_precision=ratio(found, found + len(extras)),
        person_recall=ratio(found, len(decisions)),
        recognized=sum(d["actual"] == d["expected"] == "detected" for d in decisions),
        false_presence=sum(
            d["actual"] == "detected" and d["expected"] == ABSENT for d in decisions
        ),
    )
    return result


def promising(changes):
    return bool(changes) and all(d["expected"] == "detected" for d in changes)


def run(folder):
    rows, states = references(folder)
    record = json.loads(checked(folder / "output/gpu.json", GPU_SHA))
    frames_by_id = record["records"]
    if record["profile"] != PROFILE or set(frames_by_id) != {str(r["row_id"]) for r in rows}:
        raise ValueError("Unexpected GPU capture")
    decisions = {arm: [] for arm in ARMS}
    extras = {arm: [] for arm in ARMS}
    changes = []
    counts = Counter()
    for row, codes in zip(rows, states, strict=True):
        idx = row["row_id"]
        frame = frames_by_id[str(idx)]
        raw = checked(folder / "images" / f"{idx}.jpg", row["sha"])
        image = decode(raw, "image/jpeg")[0]
        suggestions = review(image, frame["split"], frame["crops"])
        counts["crops"] += len(frame["crops"])
        counts["active"] += bool(frame["crops"])
        for arm in ARMS:
            data = frame["control" if arm == "control" else "split"]
            entries, extra, new = measure(
                row, codes, data, suggestions if arm == "candidate" else None
            )
            decisions[arm].extend(entries)
            extras[arm].extend(extra)
            changes.extend(new)
    summary = dict(
        arms={arm: summarize(decisions[arm], extras[arm]) for arm in ARMS},
        counts=counts,
        suggestions=Counter(d["expected"] for d in changes),
        promising=promising(changes),
    )
    for name, data in (
        ("summary", summary),
        ("details", dict(decisions=decisions, changes=changes)),
    ):
        (folder / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(summary["arms"]["candidate"]["gates"], summary["suggestions"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
