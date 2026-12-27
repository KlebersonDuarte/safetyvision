"""Join a local no_vest review to paired validation predictions and CUDA measurements."""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from scripts.calibration import dataset, load, predictions
from scripts.calibration_report import summarize
from scripts.error_review import CUTOFF, analyze, render
from scripts.pilot_charts import BLUE, TEAL, canvas, text
from scripts.prepare_ppe import NAMES
from scripts.resolution_benchmark import ROUNDS
from scripts.resolution_benchmark import summarize as latency
from scripts.selection import SMALL_SHA
from scripts.sliced_report import runtime_chart, timings
from scripts.torso_audit import read_audit, references, sheets
from scripts.torso_roi import POLICY, contains, targets

GROUPS = {
    "tiny": "Below 8 px",
    "medium": "8 to <16 px",
    "large": "16 px or more",
    "sufficient": "Plausible label",
    "insufficient": "Poor visibility",
    "unknown": "Unresolved cue",
    "none_seen": "No blocking seen",
    "visible": "Some blocking",
    "unclear": "Blocking unclear",
}


def compare_rows(cases, audit, events, whole, regions):
    groups = defaultdict(Counter)
    rows = []
    for row, ref, box in cases:
        idx = row["row_id"]
        key = idx, ref
        w, h = row["width"], row["height"]
        side = min(box.w * w, box.h * h) * 640 / max(w, h)
        size = "tiny" if side < 8 else "medium" if side < 16 else "large"
        point = [4, 1, box.x * w, box.y * h, box.x * w, box.y * h]
        anchored = any(b[0] == 0 and contains(b, point) for b in whole[str(idx)])
        targeted = any(contains(p, point) for p, *_ in regions[idx])
        status = {mode: pairs[key][1] == 4 for mode, pairs in events.items()}
        review = audit[key]
        for group in ["all", size, review["visibility"], review["obstruction"], review["reason"]]:
            groups[group].update(
                total=1,
                **status,
                missed_without_anchor=int(not status["whole"] and not anchored),
                missed_targeted=int(not status["whole"] and targeted),
            )
        rows.append(
            dict(
                **review,
                size=size,
                side=round(side, 2),
                targeted=targeted,
                anchored=anchored,
                matches=status,
                links={m: entries[key][0] for m, entries in events.items()},
            )
        )
    return groups, rows


def chart(folder, groups):
    image, draw = canvas(
        756,
        "Torso review   /   no_vest matches by condition",
        "YOLO26s   |   Confidence >= 25%   |   IoU >= 0.50   |   Repeated reference groups",
    )
    for x, label in [
        (30, "Condition"),
        (305, "Full 960"),
        (590, "Full + ROI"),
        (875, "Selective SAHI"),
    ]:
        text(draw, x, 140, label, 21, bold=True)
    for n, (group, label) in enumerate(GROUPS.items()):
        y = 190 + 56 * n + 28 * (n // 3)
        if n % 3 == 0:
            draw.line((28, y - 27, 1150, y - 27), fill="#c5d4da", width=2)
        text(draw, 30, y, label, 20, bold=True)
        total = groups[group]["total"]
        for j, (mode, color) in enumerate([("whole", BLUE), ("roi", TEAL), ("sahi", "#7250a1")]):
            value = groups[group][mode]
            x = 305 + 285 * j
            draw.rounded_rectangle((x, y - 7, x + 110, y + 7), 5, fill="#dde6ea")
            if value:
                draw.rectangle((x, y - 7, x + 110 * value / total, y + 7), fill=color)
            text(draw, x + 122, y, f"{value}/{total}", 20, color, True)
    text(
        draw,
        30,
        725,
        "Scale uses the shorter side at a 640 px long edge. Blocking includes partial obstruction.",
        18,
    )
    image.save(folder / "audit.png")


def verify_pair(mode, record, base, regions):
    values = record["replay"]
    if record["limits"] != [CUTOFF] * len(NAMES) or values.keys() != base.keys():
        raise ValueError("Unexpected policy or rows")
    if mode == "roi" and record["roi"] != POLICY:
        raise ValueError("ROI policy mismatch")
    windows = {}
    for key, boxes in base.items():
        kept = values[key]
        extras = kept[len(boxes) :]
        budget = len(regions[int(key)]) if mode == "roi" else 0
        if (
            kept[: len(boxes)] != boxes
            or len(extras) > budget
            or any(b[0] not in (2, 4) or b[1] < CUTOFF for b in extras)
        ):
            raise ValueError("Invalid replay against full predictions")
        for p, box in enumerate(extras, len(boxes)):
            owners = [
                (x, y, side)
                for person, x, y, side in regions[int(key)]
                if contains(person, box)
                and x <= box[2] < box[4] <= x + side
                and y <= box[3] < box[5] <= y + side
            ]
            if len(owners) != 1:
                raise ValueError("Missing or ambiguous ROI")
            windows[f"{key}/{p}"] = owners[0]
    return values, windows


def build(root, prior, folder):
    quality, frames = load(root, prior)
    cases = references(frames)
    audit = read_audit(folder / "audit.csv", cases)
    whole = predictions(quality, frames, None, mode="fixed")
    regions = {
        r["row_id"]: targets(whole[str(r["row_id"])], r["width"], r["height"]) for r, *_ in frames
    }
    offsets = {key: len(boxes) for key, boxes in whole.items()}
    reports, events, times, added, errors = {}, {}, {}, [], []
    for mode in ("whole", "roi", "sahi"):
        if mode == "sahi":
            values = predictions(quality, frames, None, mode="fixed", selective=True)
        else:
            times[mode] = timings(folder, mode, quality, expected_sha=SMALL_SHA, floor=0.05)
            record = json.loads((folder / f"{mode}.json").read_bytes())
            values, windows = verify_pair(mode, record, whole, regions)
            if mode == "roi":
                active = [
                    ms
                    for ms, k in zip(record["samples_ms"], list(regions) * ROUNDS, strict=True)
                    if regions[k]
                ]
                if active:
                    times["active"] = latency(active)
        subset = dataset(root, quality, values)
        review = analyze(subset, CUTOFF)
        if mode == "roi":
            review["windows"] = windows
        reports[mode] = summarize(review)
        events[mode] = {
            (k, r): (j, b) for j, (k, r, _, a, b, *_) in enumerate(review["events"]) if a == 4
        }
        review.update(
            setting={"whole": "Full 960", "roi": "Person ROI", "sahi": "Selective SAHI"}[mode]
            + " · 25%",
            offsets=offsets if mode != "whole" else None,
            supplement="person ROI" if mode == "roi" else "selective SAHI",
        )
        dest = folder / mode
        dest.mkdir(exist_ok=True)
        render(root, dest, review, subset)
        if mode == "roi":
            lookup = {row["row_id"]: (row, preds) for row, _, preds, _ in subset}
            for j, (idx, _, p, a, b, score, near) in enumerate(review["events"]):
                if p is None:
                    continue
                new = p >= offsets[str(idx)]
                if b == 4 and a != 4:
                    errors.append((lookup[idx][0], p, lookup[idx][1][p]))
                if new:
                    added.append(
                        dict(
                            row=idx,
                            event=j,
                            category=NAMES[b],
                            hit=a == b,
                            score=values[str(idx)][p][1],
                            iou=score,
                            neighbor=near,
                        )
                    )
    sheets(root, folder, errors, "false-positive")
    groups, rows = compare_rows(cases, audit, events, whole, regions)
    chart(folder, groups)
    runtime_chart(
        folder,
        quality["gpu"],
        "Torso ROI",
        [("Full 960", times["whole"], BLUE), ("Full + ROI", times["roi"], TEAL)],
    )
    result = dict(
        groups=groups,
        reports=reports,
        times=times,
        crops=sum(map(len, regions.values())),
        activated=sum(bool(v) for v in regions.values()),
        rows=rows,
        added=added,
        audit_sha256=sha256((folder / "audit.csv").read_bytes()).hexdigest(),
    )
    data = json.dumps(result, allow_nan=False)
    (folder / "summary.json").write_text(data)
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8-sig")
    (folder / "index.html").write_text(
        template.replace("__SUMMARY__", data.replace("<", "\\u003c")), encoding="utf-8"
    )
    print(groups["all"], times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "prior", "folder"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    build(args.root.resolve(), args.prior.resolve(), args.folder.resolve())
