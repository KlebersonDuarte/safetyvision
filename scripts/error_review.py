"""Match fixed-confidence validation detections and build a local visual review."""

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote

from scripts.annotation_lab import compare, iou
from scripts.pilot import checked
from scripts.pilot_charts import BLUE, NAVY, ORANGE, TEAL, bars, canvas, text
from scripts.prepare_ppe import NAMES, Box, parse_labels
from scripts.validation_predictions import PILOT_SHA
from scripts.verify_ppe import MANIFEST_SHA

BACKGROUND = len(NAMES)
CUTOFF = 0.25


def detection(values, width, height):
    label, conf, left, top, right, bottom = values
    if (
        type(label) is not int
        or label not in range(len(NAMES))
        or not 0.05 <= conf <= 1
        or not 0 <= left < right <= width
        or not 0 <= top < bottom <= height
    ):
        raise ValueError("Invalid validation detection")
    return Box(
        label,
        (left + right) / (2 * width),
        (top + bottom) / (2 * height),
        (right - left) / width,
        (bottom - top) / height,
    )


def match(refs, preds):
    """Match same-class pairs first, then explain remaining class substitutions."""
    aligned = compare(preds, refs)
    events = [(p["reference"], p["manual"], p["iou"]) for p in aligned["pairs"]]
    missing = set(aligned["reference_only"])
    extra = set(aligned["manual_only"])
    candidates = sorted((iou(refs[r], preds[p]), r, p) for r in missing for p in extra)
    for score, r, p in reversed(candidates):
        if score >= 0.5 and r in missing and p in extra:
            events.append((r, p, round(score, 6)))
            missing.remove(r)
            extra.remove(p)
    events.extend((r, None, None) for r in sorted(missing))
    events.extend((None, p, None) for p in sorted(extra))
    return events


def counts(matrix):
    tp = sum(matrix[k][k] for k in range(BACKGROUND))
    predicted = sum(map(sum, matrix)) - sum(row[-1] for row in matrix)
    expected = sum(map(sum, matrix[:-1]))
    return {"tp": tp, "fp": predicted - tp, "fn": expected - tp}


def neighbor(target, candidates):
    """Explain an unmatched box without counting a second match."""
    score, index = max(
        ((iou(target, b), i) for i, b in enumerate(candidates) if b.category == target.category),
        default=(0, None),
    )
    return [index, round(score, 6)] if score > 0 else None


def analyze(frames, cutoff, *, limits=None):
    matrix = [[0] * (BACKGROUND + 1) for _ in range(BACKGROUND + 1)]
    size = defaultdict(Counter)
    family = defaultdict(Counter)
    events = []
    for row, refs, boxes, confidence in frames:
        thresholds = limits[row["row_id"]] if limits is not None else [cutoff] * len(NAMES)
        kept = [i for i, s in enumerate(confidence) if s >= thresholds[boxes[i].category]]
        preds = [boxes[i] for i in kept]
        group = "source" if row["file"].startswith("source-") else "numbered"
        for r, p, score in match(refs, preds):
            a = refs[r].category if r is not None else BACKGROUND
            b = preds[p].category if p is not None else BACKGROUND
            matrix[a][b] += 1
            if r is not None:
                w, h = row["width"], row["height"]
                shorter = 640 * min(refs[r].w * w, refs[r].h * h) / max(w, h)
                bucket = "small" if shorter < 8 else "larger"
                for target, key in [(size, bucket), (family, group)]:
                    target[key]["total"] += 1
                    target[key]["matched"] += int(a == b)
                    target[key][NAMES[a]] += 1
                    target[key][NAMES[a] + "_matched"] += int(a == b)
            near = None
            if r is None:
                near = neighbor(preds[p], refs)
            elif p is None:
                near = neighbor(refs[r], boxes)
            events.append([row["row_id"], r, kept[p] if p is not None else None, a, b, score, near])
    return dict(matrix=matrix, counts=counts(matrix), size=size, family=family, events=events)


def read_frames(root, record, *, expected_sha=PILOT_SHA):
    if record["weights"] != expected_sha or record["manifest"] != MANIFEST_SHA:
        raise ValueError("Mismatched pilot or split")
    frames = []
    entries = record["predictions"]
    for line in checked(root / "manifest.jsonl", MANIFEST_SHA).splitlines():
        row = json.loads(line)
        if row["split"] != "val":
            continue
        filename = Path(row["file"])
        label = checked(root / "labels/val" / filename.with_suffix(".txt"), row["label_sha256"])
        refs, _ = parse_labels(label.decode(), sum(row["counts"].values()))
        values = entries[str(row["row_id"])]
        boxes = [detection(v, row["width"], row["height"]) for v in values]
        frames.append((row, refs, boxes, [v[1] for v in values]))
    if len(entries) != len(frames) or len(frames) != 204:
        raise ValueError("Expected exactly 204 validation rows")
    return frames


def plot_matrix(matrix, path, model="YOLO26n", label="Confidence >= 0.25"):
    image, draw = canvas(
        770,
        f"{model}   /   Validation confusion matrix",
        f"Rows = reference   |   Columns = prediction   |   {label}   |   IoU >= 0.50",
    )
    labels = ["Person", "Helmet", "Vest", "No helmet", "No vest", "Missed"]
    for i, name in enumerate(labels):
        text(draw, 236 + i * 164, 153, name, 20, NAVY, True, "mm")
        text(draw, 18, 219 + i * 80, name if i < 5 else "Extra", 21, NAVY, True)
    for r, row in enumerate(matrix):
        for c, n in enumerate(row):
            x, y = 156 + c * 164, 181 + r * 80
            color = "#edf2f3"
            if n:
                if r == c:
                    color = TEAL
                elif r == BACKGROUND:
                    color = "#aa3b32"
                elif c == BACKGROUND:
                    color = "#995008"
                else:
                    color = "#5946a1"
            draw.rounded_rectangle((x, y, x + 159, y + 75), 8, fill=color)
            value = "-" if r == c == BACKGROUND else str(n)
            text(draw, x + 80, y + 37, value, 26, "white" if n else "#738396", True, "mm")
    for i, (label, color) in enumerate(
        [
            ("Correct", TEAL),
            ("Wrong class", "#5946a1"),
            ("Missed reference", "#995008"),
            ("Extra detection", "#aa3b32"),
        ]
    ):
        x = 25 + i * 288
        draw.rounded_rectangle((x, 692, x + 22, 714), 5, fill=color)
        text(draw, x + 33, 703, label, 20, NAVY, True)
    text(
        draw,
        25,
        744,
        "A wrong class counts as a false positive for the prediction"
        " and a false negative for the reference.",
        18,
    )
    image.save(path)


def coords(box):
    return [box.category, box.x, box.y, box.w, box.h]


def plot_diagnostics(review, folder):
    groups = review["size"]
    series = []
    for key, label, color in [("small", "Below 8 px", ORANGE), ("larger", "8 px or more", TEAL)]:
        group = groups[key]
        recall = [group[name + "_matched"] / group[name] for name in NAMES]
        series.append((label, recall, color))
    bars(
        folder / "size.png",
        "Recall by object size",
        "Shorter side of the reference box at a 640 px long edge   |   Confidence >= 25%",
        NAMES,
        series,
    )
    sweep = review["sweep"]
    labels = [f"Cutoff  {float(t):.0%}" for t in sweep]
    precision = [v["tp"] / (v["tp"] + v["fp"]) for v in sweep.values()]
    recall = [v["tp"] / (v["tp"] + v["fn"]) for v in sweep.values()]
    bars(
        folder / "thresholds.png",
        "Confidence cutoff and detection errors",
        "Pooled across all validation boxes   |   IoU >= 0.50",
        labels,
        [("Precision", precision, BLUE), ("Recall", recall, TEAL)],
    )


def build(root, folder):
    record = json.loads((folder / "predictions.json").read_text())
    if record.get("resolution", 640) != 640 or record.get("contrast", "original") != "original":
        raise ValueError("The original review requires unmodified 640 validation inputs")
    frames = read_frames(root, record)
    review = analyze(frames, CUTOFF)
    review["sweep"] = {str(t): analyze(frames, t)["counts"] for t in (0.1, 0.25, 0.5, 0.75)}
    plot_matrix(review["matrix"], folder / "matrix.png")
    plot_diagnostics(review, folder)
    render(root, folder, review, frames)
    print(review["matrix"], review["sweep"], review["size"], review["family"], sep="\n")


def render(root, folder, review, frames, *, limits=None):
    review["names"] = [*NAMES, "background"]
    review["cutoff"] = CUTOFF
    review["frames"] = {}
    for row, refs, preds, confidence in frames:
        path = root / "images/val" / row["file"]
        checked(path, row["image_sha256"])
        review["frames"][row["row_id"]] = dict(
            image=quote(Path(os.path.relpath(path, folder)).as_posix()),
            width=row["width"],
            height=row["height"],
            refs=[coords(b) for b in refs],
            preds=[[*coords(b), s] for b, s in zip(preds, confidence, strict=True)],
            limits=limits[row["row_id"]] if limits is not None else [CUTOFF] * len(NAMES),
        )
    data = json.dumps(review, allow_nan=False)
    (folder / "review.json").write_text(data)
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8-sig")
    (folder / "index.html").write_text(template.replace("__REVIEW_DATA__", data), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    build(args.dataset.resolve(), args.folder.resolve())
