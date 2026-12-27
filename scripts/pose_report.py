"""Check paired predictions, score private ledgers and visualize landmark coverage."""

import argparse
import csv
import io
import json
import os
from collections import Counter
from pathlib import Path
from urllib.parse import quote

from PIL import Image

from safetyvision import association, pose
from scripts.association_report import CAPTURE_SHA, align, ledger, score
from scripts.calibration import dataset, load, predictions
from scripts.error_review import CUTOFF
from scripts.pilot import checked
from scripts.pilot_charts import BLUE, TEAL, canvas, text
from scripts.pose_benchmark import POSE_SHA
from scripts.prepare_ppe import NAMES
from scripts.selection import SMALL_SHA
from scripts.sliced_report import runtime_chart, timings

MODES = ("geometry", "pose")


def check_capture(record, mode, base):
    guided = mode == "pose"
    policies = json.loads(json.dumps([association.POLICY, pose.POLICY if guided else None]))
    if (
        record["limits"] != [CUTOFF] * len(NAMES)
        or record["pose_weights"] != (POSE_SHA if guided else None)
        or [record["association"], record["pose_policy"]] != policies
        or record["replay"].keys() != base.keys()
    ):
        raise ValueError("Mismatched association configuration")
    for key, entry in record["replay"].items():
        if entry["boxes"] != base[key] or (entry["poses"] is not None) != guided:
            raise ValueError("Different detections or missing pose capture")


def validate_cohorts(cohorts, groups):
    rows = {k: {e["row"] for e in v} for k, v in cohorts.items()}
    if rows["controls"] & rows["focus"]:
        raise ValueError("Repeated reference images")
    # The two historical ledgers share scenes. Only the new cohort is group-disjoint.
    previous = {groups[i] for i in rows["controls"] | rows["focus"]}
    new = [groups[i] for i in rows["challenge"]]
    if previous.intersection(new) or len(set(new)) != len(new):
        raise ValueError("Overlapping challenge scenes")


def changed_cases(frames, path):
    """Keep post-hoc inspection separate from preselected assessments."""
    changes = {}
    for idx, frame in frames.items():
        left, right = [frame[m]["reviews"] for m in MODES]
        for a, b in zip(left, right, strict=True):
            pid = a["person_detection_id"]
            if pid != b["person_detection_id"]:
                raise ValueError("Detector IDs changed")
            for item in association.ITEMS:
                if a[item]["state"] != b[item]["state"]:
                    changes[idx, pid, item] = dict(row=idx, detection=pid, item=item, expected=None)
    if path.exists():
        seen = set()
        with path.open(encoding="utf-8-sig", newline="") as file:
            for e in csv.DictReader(file):
                key = int(e["row"]), int(e["detection"]), e["item"]
                if key not in changes or key in seen or e["expected"] not in association.STATES:
                    raise ValueError("Invalid change review")
                changes[key]["expected"] = e["expected"]
                seen.add(key)
        if seen != changes.keys():
            raise ValueError("Incomplete change review")
    return list(changes.values())


def chart(folder, coverage, total):
    page, draw = canvas(
        452,
        "Pose coverage   /   Which regions used landmarks?",
        "YOLO26s-Pose   |   Cyan = pose   |   Blue = fixed geometry   |   204 validation images",
    )
    for i, (name, key) in enumerate(
        [("Person paired", "matched"), ("Head", "helmet"), ("Torso", "high_visibility_clothing")]
    ):
        n = coverage[key]
        y = 167 + 96 * i
        text(draw, 28, y, name, 23, bold=True)
        edge = 240 + 880 * n / total
        draw.rectangle((240, y - 24, 1120, y + 24), fill=BLUE)
        draw.rectangle((240, y - 24, edge, y + 24), fill=TEAL)
        text(draw, 260, y, f"{n}   ({n / total:.1%})", 21, "white", True)
        text(draw, 1100, y, str(total - n), 21, "white", True, "rm")
    text(draw, 28, 423, "A paired person may lack usable landmarks for one or both items.", 19)
    page.save(folder / "coverage.png")


def replay(root, folder, frames, base, records, *, guarded=False):
    output = {}
    for row, labels, preds, _ in frames:
        idx = row["row_id"]
        path = root / "images/val" / row["file"]
        boxes = base[str(idx)]
        detections = [association.Detection(NAMES[c], s, tuple(box)) for c, s, *box in boxes]
        links = align(labels, preds)
        frame = dict(
            image=quote(Path(os.path.relpath(path, folder)).as_posix()),
            width=row["width"],
            height=row["height"],
            boxes=boxes,
            refs=[[b.x, b.y, b.w, b.h] for b in labels],
        )
        with Image.open(io.BytesIO(checked(path, row["image_sha256"]))) as image:
            for mode in MODES:
                saved = records[mode]["replay"][str(idx)]
                result = association.review_frame(image, detections, poses=saved["poses"])
                if json.loads(json.dumps(result)) != saved["frame"]:
                    raise ValueError(f"Review replay failed for {idx}")
                frame[mode] = dict(**result, links=links, mode=mode)
                if guarded:
                    key = "guarded_" + mode
                    candidate = association.review_frame(
                        image, detections, poses=saved["poses"], guarded=True
                    )
                    frame[key] = dict(**candidate, links=links, mode=key)
        frame["poses"] = records["pose"]["replay"][str(idx)]["poses"]
        output[idx] = frame
    return output


def build(root, prior, review, folder):
    checked(prior / "quality.json", CAPTURE_SHA)
    quality, original = load(root, prior)
    base = predictions(quality, original, None, mode="fixed")
    frames = dataset(root, quality, base)
    refs = {row["row_id"]: labels for row, labels, *_ in frames}
    cohorts = {
        k: ledger((folder if k == "challenge" else review) / f"{k}.csv", refs)
        for k in ("controls", "focus", "challenge")
    }
    validate_cohorts(cohorts, {r["row_id"]: r["group"] for r, *_ in frames})
    records = {}
    times = {}
    for mode in MODES:
        times[mode] = timings(folder, mode, quality, expected_sha=SMALL_SHA, floor=0.05)
        records[mode] = json.loads((folder / f"{mode}.json").read_bytes())
        check_capture(records[mode], mode, base)
    coverage = Counter()
    output = replay(root, folder, frames, base, records)
    for frame in output.values():
        guided = frame["pose"]
        coverage.update(
            matched=len(guided["pose_matches"]),
            people=guided["people_count"],
            poses=len(frame["poses"]),
        )
        for person in guided["reviews"]:
            for item in association.ITEMS:
                coverage[item] += int(person[item]["region_source"] == "pose")
    changes = changed_cases(output, folder / "changes.csv")
    summary = dict(
        runtime=times,
        coverage=coverage,
        changes=len(changes),
        pose_weights=POSE_SHA,
        detector=SMALL_SHA,
        policy=pose.POLICY,
        association=association.POLICY,
    )
    for mode in MODES:
        by_row = {idx: f[mode] for idx, f in output.items()}
        summary[mode] = {k: score(entries, by_row) for k, entries in cohorts.items()}
        summary[mode]["states"] = {
            item: Counter(r[item]["state"] for f in by_row.values() for r in f["reviews"])
            for item in association.ITEMS
        }
    for group in cohorts.values():
        for entry in group:
            entry["detection"] = entry["results"]["geometry"]["predicted_person"]
    cohorts["changes"] = changes
    chart(folder, coverage, coverage["people"])
    runtime_chart(
        folder,
        quality["gpu"],
        "PPE + association",
        [("Geometry", times["geometry"], BLUE), ("Pose", times["pose"], TEAL)],
    )
    write_viewer(Path(__file__), folder, summary, cohorts, output)
    print(coverage, len(changes), times)


def write_viewer(source, folder, summary, cohorts, output):
    template = source.with_suffix(".html").read_text(encoding="utf-8-sig")
    for token, filename in (("__VIEWER__", "region_viewer.js"), ("__STYLE__", "region_viewer.css")):
        template = template.replace(
            token, source.with_name(filename).read_text(encoding="utf-8-sig")
        )
    (folder / "summary.json").write_text(json.dumps(summary, allow_nan=False))
    data = json.dumps(dict(summary=summary, cohorts=cohorts, frames=output), allow_nan=False)
    (folder / "index.html").write_text(
        template.replace("__DATA__", data.replace("<", "\\u003c")), encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "capture", "review", "folder"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    build(args.root.resolve(), args.capture.resolve(), args.review.resolve(), args.folder.resolve())
