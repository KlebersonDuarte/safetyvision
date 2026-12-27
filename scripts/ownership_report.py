"""Replay ownership rules on a preselected challenge without running either network."""

import argparse
import csv
import json
import random
from collections import Counter
from hashlib import sha256
from pathlib import Path

from safetyvision import pose
from safetyvision.association import DUPLICATE_IOU, GUARDED_VERSION, ITEMS, coverage
from scripts.association_report import CAPTURE_SHA, ledger, score
from scripts.calibration import dataset, load, predictions
from scripts.pilot import checked
from scripts.pilot_charts import BLUE, TEAL, canvas, text
from scripts.pose_report import MODES, check_capture, replay, write_viewer
from scripts.selection import SMALL_SHA
from scripts.sliced_report import timings

DECISIVE = {"detected", "potentially_missing"}


def coords(b):
    return b.x - b.w / 2, b.y - b.h / 2, b.x + b.w / 2, b.y + b.h / 2


def difficulty(row, person, others):
    box = coords(person)
    if any(max(coverage(box, other), coverage(other, box)) >= 0.15 for other in others):
        return "overlap"
    if min(*box[:2], 1 - box[2], 1 - box[3]) <= 0.002:
        return "border"
    height = person.h * row["height"]
    if height < 100:
        return "small"
    if len(others) >= 3:
        return "crowded"
    if person.w * row["width"] >= 0.5 * height:
        return "wide"
    return None


def select(frames, previous):
    """Use validation annotations alone. Never sample on model output."""
    familiar = {r["group"] for r, *_ in frames if r["row_id"] in previous}
    new, overlap, small = [], [], []
    for row, refs, *_ in frames:
        if row["row_id"] in previous:
            continue
        people = {i: coords(b) for i, b in enumerate(refs) if b.category == 0}
        for i in people:
            tag = difficulty(row, refs[i], [b for j, b in people.items() if j != i])
            entry = (row["row_id"], i, tag)
            if row["group"] not in familiar:
                if tag:
                    new.append(entry)
            elif tag == "overlap":
                overlap.append(entry)
            elif tag == "small":
                small.append(entry)
    return {"new": new, "familiar": overlap + random.Random(42).sample(small, 14)}


def split(entries, samples):
    expected = {
        (idx, person, item)
        for group in samples.values()
        for idx, person, _ in group
        for item in ITEMS
    }
    if (
        len(entries) != len(expected)
        or {(e["row"], e["person"], e["item"]) for e in entries} != expected
    ):
        raise ValueError("Review must cover exactly the selected people and both items")
    tags = {(idx, pid): (name, tag) for name, group in samples.items() for idx, pid, tag in group}
    cohorts = {name: [] for name in samples}
    for e in entries:
        name, e["difficulty"] = tags[e["row"], e["person"]]
        cohorts[name].append(e)
    return cohorts


def measure(entries, output, mode):
    stats = score(entries, {idx: f[mode] for idx, f in output.items()})
    stats.update(other_person=0, unmatched_box=0)
    for entry in entries:
        result = entry["results"][mode]
        actual = result["actual"]
        stats["useful"] += int(actual in DECISIVE and actual == entry["expected"])
        stats["not_detected"] += int(actual == "not_detected")
        stats["matched_cues"] += int(result["ownership"] in {"wrong_owner", "aligned", "withheld"})
        entry["detection"] = result["predicted_person"]
        if result["ownership"] == "wrong_owner":
            frame = output[entry["row"]][mode]
            cue = frame["links"][entry["cue"]]
            owner = next(
                r["person_detection_id"]
                for r in frame["reviews"]
                if cue in r[entry["item"]]["evidence_ids"]
            )
            result["assigned_to"] = owner
            stats["other_person" if owner in frame["links"].values() else "unmatched_box"] += 1
    return stats


def differences(output, mode):
    changes = []
    for idx, frame in output.items():
        old, new = frame[mode], frame["guarded_" + mode]
        for a, b in zip(old["reviews"], new["reviews"], strict=True):
            pid = a["person_detection_id"]
            if pid != b["person_detection_id"]:
                raise ValueError("Person ordering changed")
            for item in ITEMS:
                if a[item]["state"] != b[item]["state"]:
                    changes.append(dict(row=idx, detection=pid, item=item, expected=None))
    return changes


def chart(folder, summary):
    a, b = (summary[k]["all"] for k in ("geometry", "guarded_geometry"))
    page, draw = canvas(
        545,
        "Ownership checks   /   What did we give up?",
        f"{a['assessments']} provisional assessments   |   "
        f"{a['matched_cues']} matched cues   |   Fixed geometry",
    )
    rows = [
        ("Cue linked to another person", "other_person", a["matched_cues"]),
        ("Cue on an unmatched box", "unmatched_box", a["matched_cues"]),
        ("Aligned cue links", "aligned", a["matched_cues"]),
        ("Correct decisive states", "useful", a["assessments"]),
        ("Inconclusive outputs", "abstentions", a["assessments"]),
    ]
    for x, label, color in [(426, "Original", BLUE), (794, "Guarded", TEAL)]:
        text(draw, x, 145, label, 22, color, True)
    for i, (label, key, total) in enumerate(rows):
        y = 193 + i * 64
        text(draw, 30, y, label, 22, bold=True)
        for x, count, color in [(426, a[key], BLUE), (794, b[key], TEAL)]:
            width = 191 * count / max(1, a[key], b[key])
            draw.rectangle((x, y - 12, x + 191, y + 12), fill="#dee9ee")
            if width:
                draw.rectangle((x, y - 12, x + width, y + 12), fill=color)
            text(draw, x + 207, y, f"{count} / {total}", 21, color, True)
    text(
        draw,
        30,
        514,
        "Compare bars within each row. An unmatched person box makes ownership uncertain.",
        19,
    )
    page.save(folder / "ownership.png")


def build(root, prior, review, captures, folder):
    checked(prior / "quality.json", CAPTURE_SHA)
    quality, original = load(root, prior)
    previous = {527}
    for path in (
        review / "focus.csv",
        review / "controls.csv",
        captures / "changes.csv",
        captures / "challenge.csv",
    ):
        with path.open(encoding="utf-8-sig", newline="") as f:
            previous.update(int(e["row"]) for e in csv.DictReader(f))
    samples = select(original, previous)
    refs = {r["row_id"]: labels for r, labels, *_ in original}
    path = folder / "ledger.csv"
    entries = ledger(path, refs, allow_unlinked=True)
    cohorts = split(entries, samples)
    base = predictions(quality, original, None, mode="fixed")
    records = {}
    for mode in MODES:
        timings(captures, mode, quality, expected_sha=SMALL_SHA, floor=0.05)
        records[mode] = json.loads((captures / f"{mode}.json").read_bytes())
        check_capture(records[mode], mode, base)
    output = replay(root, folder, dataset(root, quality, base), base, records, guarded=True)
    summary = dict(
        policy=pose.POLICY,
        version=GUARDED_VERSION,
        duplicate_iou=DUPLICATE_IOU,
        ledger_sha256=sha256(path.read_bytes()).hexdigest(),
        difficulty=Counter(t for group in samples.values() for _, _, t in group),
        people=sum(f["geometry"]["people_count"] for f in output.values()),
        images=len(output),
    )
    for mode in ("geometry", "guarded_geometry", "pose", "guarded_pose"):
        summary[mode] = {
            k: measure(group, output, mode) for k, group in {**cohorts, "all": entries}.items()
        }
        summary[mode]["states"] = Counter(
            r[item]["state"] for f in output.values() for r in f[mode]["reviews"] for item in ITEMS
        )
    for mode in MODES:
        cohorts["changes_" + mode] = differences(output, mode)
    cohorts["disputes"] = [
        dict(e, detection=e["results"]["geometry"]["assigned_to"], reference=e["person"])
        for e in entries
        if e["results"]["geometry"]["ownership"] == "wrong_owner"
    ]
    cohorts["uncertain"] = [
        e
        for e in entries
        if e["expected"] == "inconclusive" and e["results"]["geometry"]["actual"] in DECISIVE
    ]
    chart(folder, summary)
    (folder / "results.json").write_text(
        json.dumps(dict(summary=summary, cohorts=cohorts, frames=output), allow_nan=False)
    )
    write_viewer(Path(__file__), folder, summary, cohorts, output)
    for mode in MODES:
        print(mode, len(cohorts["changes_" + mode]), "changed states")
    print(summary["difficulty"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "review", "captures", "folder"):
        parser.add_argument(name, type=Path)
    build(**vars(parser.parse_args()))
