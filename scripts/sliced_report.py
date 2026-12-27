"""Compare the full-frame control with SAHI and one fixed small-box supplement."""

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts.error_review import CUTOFF, analyze, read_frames
from scripts.pilot import SCORES, checked, scores
from scripts.pilot_charts import BLUE, TEAL, bars, canvas, text
from scripts.prepare_ppe import NAMES
from scripts.resolution_benchmark import ROUNDS, WARMUP, summarize
from scripts.resolution_report import MIB, paired_cases
from scripts.sliced_inference import BATCH, FULL, MERGE, OVERLAP, TILE
from scripts.validation_predictions import PILOT_SHA
from scripts.verify_ppe import MANIFEST_SHA


def validate(record, mode):
    expected = dict(
        mode=mode,
        weights=PILOT_SHA,
        manifest=MANIFEST_SHA,
        tile=TILE,
        full=FULL,
        batch=BATCH,
        overlap=OVERLAP,
        merge=MERGE,
        confidence=0.001 if mode == "quality" else CUTOFF,
    )
    if any(record.get(k) != value for k, value in expected.items()):
        raise ValueError("Different SAHI configuration")


def conflict(a, b):
    """Do two predictions describe the same person, head or torso region?"""
    if (0, 1, 2, 1, 2)[a[0]] != (0, 1, 2, 1, 2)[b[0]]:
        return False
    _, _, x1, y1, x2, y2 = a
    _, _, u1, v1, u2, v2 = b
    intersection = max(0, min(x2, u2) - max(x1, u1)) * max(0, min(y2, v2) - max(y1, v1))
    return intersection >= 0.5 * min((x2 - x1) * (y2 - y1), (u2 - u1) * (v2 - v1))


def supplement(whole, sliced, long_side):
    result = list(whole)
    for box in sorted(sliced, key=lambda b: -b[1]):
        _, _, x1, y1, x2, y2 = box
        if min(x2 - x1, y2 - y1) * 640 / long_side < 8 and not any(
            conflict(box, other) for other in result
        ):
            result.append(box)
    return result


def at_seam(box, windows, width, height):
    """Flag predicted edges within two original pixels of an internal tile boundary."""
    _, _, x1, y1, x2, y2 = box
    for lft, top, right, bottom in windows:
        if max(y1, top) < min(y2, bottom) and (
            (lft > 0 and abs(x1 - lft) <= 2) or (right < width and abs(x2 - right) <= 2)
        ):
            return True
        if max(x1, lft) < min(x2, right) and (
            (top > 0 and abs(y1 - top) <= 2) or (bottom < height and abs(y2 - bottom) <= 2)
        ):
            return True
    return False


def validate_windows(windows, width, height):
    if not windows:
        raise ValueError("Missing tile layout")
    for left, top, right, bottom in windows:
        if not (
            all(type(v) is int for v in (left, top, right, bottom))
            and 0 <= left < right <= width
            and 0 <= top < bottom <= height
            and right - left == bottom - top == TILE
        ):
            raise ValueError("Invalid tile coordinates")


def evaluate(root, record, method, rows):
    images = record["images"]
    predictions = {}
    for row in rows:
        key = str(row["row_id"])
        image = images[key]
        if method == "supplement":
            whole = [p for p in image["whole"] if p[1] >= CUTOFF]
            sliced = [p for p in image["sliced"] if p[1] >= CUTOFF]
            values = supplement(whole, sliced, max(row["width"], row["height"]))
        elif method == "raw":
            values = [p[1:] for p in image["raw"]]
        else:
            values = image[method]
        predictions[key] = [p for p in values if p[1] >= CUTOFF]
    frames = read_frames(
        root, dict(weights=PILOT_SHA, manifest=MANIFEST_SHA, predictions=predictions)
    )
    report = analyze(frames, CUTOFF)
    pairings = {}
    duplicates = seams = extras = 0
    by_row = {r["row_id"]: r for r in rows}
    for idx, r, p, a, b, score, near in report.pop("events"):
        if r is not None:
            pairings[idx, r] = (p, a == b, score)
        else:
            extras += 1
            duplicates += int(near is not None and near[1] >= 0.5)
            row = by_row[idx]
            seams += int(
                at_seam(
                    predictions[str(idx)][p],
                    images[str(idx)]["windows"],
                    row["width"],
                    row["height"],
                )
            )
    tp, fp, fn = (report["counts"][k] for k in ("tp", "fp", "fn"))
    report.update(
        duplicates=duplicates,
        seams=seams,
        extras=extras,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn),
    )
    return report, frames, pairings


def timings(folder, method, quality):
    record = json.loads((folder / f"{method}.json").read_text())
    validate(record, method)
    if any(quality[k] != record[k] for k in ("sahi", "gpu", "cuda", "torch", "ultralytics")):
        raise ValueError("Inconsistent runtime")
    samples = record["samples_ms"]
    if len(samples) != 204 * ROUNDS or record["warmup"] != WARMUP or record["rounds"] != ROUNDS:
        raise ValueError("Timing sample incomplete")
    memory = [record[k] for k in ("peak_allocated", "peak_reserved", "process_peak_rss")]
    if any(type(x) is not int or x <= 0 for x in memory) or memory[0] > memory[1]:
        raise ValueError("Invalid memory measurements")
    return dict(
        **summarize(samples),
        allocated=record["peak_allocated"] / MIB,
        reserved=record["peak_reserved"] / MIB,
        rss=record["process_peak_rss"] / MIB,
    )


def charts(folder, reports, gpu):
    series = []
    for name, label, color in [("whole", "Full 960", BLUE), ("sliced", "SAHI + full 960", TEAL)]:
        item = reports[name]
        group = item["size"]["small"]
        values = [
            item["precision"],
            item["recall"],
            group["matched"] / group["total"],
            group["no_helmet_matched"] / group["no_helmet"],
            group["no_vest_matched"] / group["no_vest"],
            item["ap"]["mean"]["ap50_95"],
        ]
        series.append((label, values, color))
    bars(
        folder / "quality.png",
        "SAHI   /   Validation quality",
        "Same 204 images   |   Fixed threshold for box counts   |   AP uses ranked detections",
        ["Precision", "Recall", "Small-box recall", "Tiny no_helmet", "Tiny no_vest", "mAP50-95"],
        series,
    )
    runtime_chart(
        folder,
        gpu,
        "SAHI",
        [
            ("Full 960", reports["whole"]["runtime"], BLUE),
            ("SAHI", reports["sliced"]["runtime"], TEAL),
        ],
    )


def runtime_chart(folder, gpu, title, series):
    image, draw = canvas(
        565,
        f"{title}   /   Cost per source image",
        f"{gpu}   |   FP32   |   {204 * ROUNDS} samples per mode   |   Independent row scales",
    )
    for i, (label, key, unit) in enumerate(
        [
            ("Median latency", "p50_ms", "ms"),
            ("p95 latency", "p95_ms", "ms"),
            ("Throughput", "fps", "FPS"),
            ("Peak GPU allocation", "allocated", "MiB"),
        ]
    ):
        peak = max(values[key] for _, values, _ in series)
        y = 153 + 105 * i
        text(draw, 20, y + 14, label, 21, bold=True)
        for j, (name, values, color) in enumerate(series):
            value = values[key]
            h = y + j * 35
            text(draw, 270, h, name, 18, color, True)
            end = 390 + 610 * value / peak
            draw.rectangle((390, h - 10, end, h + 10), fill=color)
            text(draw, end + 12, h, f"{value:.1f} {unit}", 20, color, True)
    image.save(folder / "runtime.png")


def build(root, folder):
    ap = json.loads((folder / "ap.json").read_text())
    record = json.loads(checked(folder / "quality.json", ap["capture_sha256"]))
    validate(record, "quality")
    manifest = checked(root / "manifest.jsonl", MANIFEST_SHA)
    rows = [r for r in map(json.loads, manifest.splitlines()) if r["split"] == "val"]
    if len(record["images"]) != 204:
        raise ValueError("Invalid capture length")
    for row in rows:
        windows = record["images"][str(row["row_id"])]["windows"]
        validate_windows(windows, row["width"], row["height"])
    results = {
        name: evaluate(root, record, name, rows)
        for name in ("whole", "raw", "sliced", "supplement")
    }
    summary = {name: result[0] for name, result in results.items()}
    for name in ("whole", "sliced"):
        if set(ap[name]["classes"]) != set(NAMES):
            raise ValueError("Incomplete validation metrics")
        for row in (ap[name]["mean"], *ap[name]["classes"].values()):
            scores(row[key] for key in SCORES)
        summary[name].update(runtime=timings(folder, name, record), ap=ap[name])
    view = paired_cases(root, folder, [results["whole"], results["sliced"]])
    view["sahi"] = True
    for idx, frame in view["frames"].items():
        frame["windows"] = record["images"][str(idx)]["windows"]
    summary["changes"] = Counter(c["outcome"] for c in view["cases"])
    summary["tiles"] = sum(len(f["windows"]) for f in view["frames"].values())
    charts(folder, summary, record["gpu"])
    template = Path(__file__).with_name("resolution_report.html").read_text(encoding="utf-8-sig")
    (folder / "index.html").write_text(
        template.replace("__DATA__", json.dumps(view, allow_nan=False)), encoding="utf-8"
    )
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(summary["changes"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    build(args.dataset.resolve(), args.folder.resolve())
