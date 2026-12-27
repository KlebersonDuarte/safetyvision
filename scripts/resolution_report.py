"""Compare paired validation references and independent batch-one timing runs."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from urllib.parse import quote

from scripts.error_review import CUTOFF, analyze, coords, read_frames
from scripts.pilot import SCORES, checked, scores
from scripts.pilot_charts import BLUE, TEAL, bars, canvas, text
from scripts.prepare_ppe import NAMES
from scripts.resolution_benchmark import ROUNDS, WARMUP, summarize
from scripts.validation_predictions import PILOT_SHA
from scripts.verify_ppe import MANIFEST_SHA

SIZES = (640, 960)
MIB = 2**20


def load_timing(record, mode, size, *, expected_sha=PILOT_SHA):
    expected = {
        "mode": mode,
        "resolution": size,
        "manifest": MANIFEST_SHA,
        "weights": expected_sha,
        "batch": 1,
        "precision": "FP32",
        "warmup": WARMUP,
        "rounds": ROUNDS,
    }
    if any(record.get(k) != v for k, v in expected.items()):
        raise ValueError("Mismatched timing configuration")
    samples = record["samples_ms"]
    if len(samples) != 204 * ROUNDS:
        raise ValueError("Incomplete timing sample")
    memory = [record[k] for k in ("peak_allocated", "peak_reserved", "process_peak_rss")]
    if any(type(x) is not int or x <= 0 for x in memory) or memory[0] > memory[1]:
        raise ValueError("Invalid memory measurements")
    stats = summarize(samples)
    return {
        **stats,
        "rounds": [summarize(samples[i : i + 204]) for i in range(0, len(samples), 204)],
        "allocated_mib": record["peak_allocated"] / MIB,
        "reserved_mib": record["peak_reserved"] / MIB,
        "rss_mib": record["process_peak_rss"] / MIB,
    }


def validation(root, record, size, contrast="original", *, expected_sha=PILOT_SHA):
    if record["resolution"] != size or record.get("contrast", "original") != contrast:
        raise ValueError("Mismatched validation configuration")
    if set(record["per_class"]) != set(NAMES):
        raise ValueError("Missing validation classes")
    for row in (record["mean"], *record["per_class"].values()):
        scores(row[k] for k in SCORES)
    frames = read_frames(root, record, expected_sha=expected_sha)
    report = analyze(frames, CUTOFF)
    pairings = {
        (row, r): (p, a == b, score)
        for row, r, p, a, b, score, _ in report.pop("events")
        if r is not None
    }
    report.update(
        mean=record["mean"],
        per_class=record["per_class"],
        allocated_mib=record["peak_allocated"] / MIB,
        reserved_mib=record["peak_reserved"] / MIB,
    )
    tp, fp, fn = (report["counts"][key] for key in ("tp", "fp", "fn"))
    if not tp + fp:
        raise ValueError("No accepted predictions for the precision plot")
    report["precision"] = tp / (tp + fp)
    report["recall"] = tp / (tp + fn)
    return report, frames, pairings


def outcome(first, second):
    if first:
        return "both" if second else "lost"
    return "gained" if second else "neither"


def paired_cases(root, folder, inputs):
    frames = {}
    cases = []
    for left, right in zip(inputs[0][1], inputs[1][1], strict=True):
        row, refs = left[:2]
        if left[:2] != right[:2]:
            raise ValueError("Validation references differ")
        idx = row["row_id"]
        path = root / "images/val" / row["file"]
        checked(path, row["image_sha256"])
        width, height = row["width"], row["height"]
        frames[idx] = dict(
            image=quote(Path(os.path.relpath(path, folder)).as_posix()),
            w=width,
            h=height,
            refs=list(map(coords, refs)),
        )
        for r, ref in enumerate(refs):
            matches = []
            for (_, _, mapping), (_, _, preds, confidence) in zip(
                inputs, (left, right), strict=True
            ):
                p, correct, score = mapping[idx, r]
                box = None if p is None else [*coords(preds[p]), confidence[p]]
                matches.append(dict(correct=correct, box=box, iou=score))
            short = 640 * min(ref.w * width, ref.h * height) / max(width, height)
            cases.append(
                dict(
                    row=idx,
                    ref=r,
                    category=ref.category,
                    short=short,
                    outcome=outcome(*(m["correct"] for m in matches)),
                    matches=matches,
                )
            )
    return dict(frames=frames, cases=cases, names=NAMES)


def plots(folder, reports):
    series = []
    for s, color in zip(SIZES, (BLUE, TEAL), strict=True):
        v = reports[s]
        small = v["size"]["small"]
        values = [
            v["mean"]["ap50"],
            v["mean"]["ap50_95"],
            v["precision"],
            v["recall"],
            small["matched"] / small["total"],
        ]
        series.append((f"{s} px", values, color))
    bars(
        folder / "quality.png",
        "YOLO26n   /   Same weights, different input sizes",
        "204 validation images    |    Precision and recall at 25% confidence, IoU >= 0.50",
        ["mAP50", "mAP50-95", "Pooled precision", "Pooled recall", "Small-box recall"],
        series,
    )
    image, draw = canvas(
        720,
        "Resolution cost   /   RTX 3060",
        "Batch 1   |   612 samples per setting   |   FP32   |   Peak allocated GPU memory",
    )
    for i, (title, key, unit) in enumerate(
        [
            ("Median latency", "p50_ms", "ms"),
            ("p95 latency", "p95_ms", "ms"),
            ("Throughput", "fps", "FPS"),
            ("GPU memory", "allocated_mib", "MiB"),
        ]
    ):
        x, y = 24 + 576 * (i % 2), 128 + 290 * (i // 2)
        draw.rounded_rectangle((x, y, x + 553, y + 270), 12, fill="white")
        text(draw, x + 20, y + 30, title, 24, bold=True)
        limit = max(reports[s][mode][key] for s in SIZES for mode in ("forward", "pipeline"))
        for j, (mode, label) in enumerate(
            [("forward", "Model only"), ("pipeline", "JPEG to boxes")]
        ):
            text(draw, x + 20, y + 95 + j * 96, label, 17, bold=True)
            for k, (s, color) in enumerate(zip(SIZES, (BLUE, TEAL), strict=True)):
                v = reports[s][mode][key]
                h = y + 72 + j * 96 + k * 34
                text(draw, x + 157, h + 10, str(s), 17, color, True)
                end = x + 202 + 217 * v / limit
                draw.rectangle((x + 202, h, end, h + 19), fill=color)
                text(draw, end + 6, h + 9, f"{v:.1f} {unit}", 17, color, True)
    image.save(folder / "runtime.png")


def build(root, folder):
    inputs = []
    summaries = {}
    devices = set()
    for size in SIZES:
        val = json.loads((folder / f"val-{size}.json").read_text())
        item = validation(root, val, size)
        inputs.append(item)
        summary = item[0]
        for mode in ("forward", "pipeline"):
            record = json.loads((folder / f"{mode}-{size}.json").read_text())
            if record["ultralytics"] != val["ultralytics"]:
                raise ValueError("Inconsistent validator version")
            devices.add(tuple(record[k] for k in ("gpu", "cuda", "torch", "ultralytics", "opencv")))
            summary[mode] = load_timing(record, mode, size)
        summaries[size] = summary
    if len(devices) != 1:
        raise ValueError("Inconsistent benchmark environment")
    view = paired_cases(root, folder, inputs)
    summaries["changes"] = Counter(c["outcome"] for c in view["cases"])
    summaries["environment"] = next(iter(devices))
    extra = folder / "contrast-960.json"
    if extra.exists():
        contrast = json.loads(extra.read_text())
        if contrast["ultralytics"] != summaries["environment"][3]:
            raise ValueError("Inconsistent contrast validator version")
        summaries["clahe"] = validation(root, contrast, 960, "clahe")[0]
    plots(folder, summaries)
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8-sig")
    page = template.replace("__DATA__", json.dumps(view, allow_nan=False))
    (folder / "index.html").write_text(page, encoding="utf-8")
    (folder / "summary.json").write_text(json.dumps(summaries, indent=2, allow_nan=False))
    print(summaries["changes"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    build(args.dataset.resolve(), args.folder.resolve())
