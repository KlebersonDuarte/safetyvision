"""Compare fixed and cross-fitted thresholds with the same selective SAHI rule."""

import argparse
import json
from pathlib import Path

from scripts.calibration import by_class, calibrate, dataset, load, metrics, predictions
from scripts.error_review import CUTOFF, analyze, plot_matrix, read_frames, render
from scripts.pilot import checked
from scripts.pilot_charts import BLUE, TEAL, bars
from scripts.prepare_ppe import NAMES
from scripts.selection import GRID, SMALL_SHA
from scripts.sliced_report import runtime_chart, timings

BATCH_CAPTURE = "1d6e6274eb2e521a26c56667cd0cb44782641c9a8123a510761fd536590115e3"
VIEWS = {
    "batch": "Training review · 25%",
    "fixed": "Full 960 · 25%",
    "held": "Full 960 · grouped thresholds",
    "held_tiles": "Selective SAHI · grouped thresholds",
}


def summarize(review):
    pooled = metrics(**review["counts"], beta=1)
    return dict(
        **pooled,
        classes=by_class(review["matrix"]),
        matrix=review["matrix"],
        small=review["size"]["small"],
        family=review["family"],
    )


def review_page(root, folder, method, frames, limits=None, offsets=None):
    dest = folder / method
    dest.mkdir(exist_ok=True)
    review = analyze(frames, CUTOFF, limits=limits)
    review.update(setting=VIEWS[method], offsets=offsets)
    label = "Grouped class limits" if limits else "Confidence >= 0.25"
    plot_matrix(review["matrix"], dest / "matrix.png", "YOLO26s", label)
    render(root, dest, review, frames, limits=limits)
    return summarize(review), review["events"]


def examples(events):
    """Link by stable row/annotation identity, even when prediction order changes."""
    links = {}
    for key, method, row, ref, actual, predicted in (
        ("fixed", "fixed", 55, 27, 4, 4),
        ("miss", "held", 55, 27, 4, 5),
        ("recovered", "held_tiles", 55, 27, 4, 4),
        ("swap", "batch", 263, 20, 2, 4),
        ("overlap", "batch", 122, 21, 4, 5),
        ("extra", "held_tiles", 125, None, 5, 4),
    ):
        for i, (idx, r, _, a, b, _, near) in enumerate(events[method]):
            if (idx, r, a, b) != (row, ref, actual, predicted):
                continue
            if key == "extra" and (not near or not 0.49 <= near[1] < 0.50):
                continue
            links[key] = f"{method}/index.html#{i}"
            break
    return links


def verify_timing(folder, mode, record, expected, policy):
    stats = timings(folder, mode, record, expected_sha=SMALL_SHA, floor=min(GRID))
    timing = json.loads((folder / f"{mode}.json").read_bytes())
    if (
        timing["limits"] != [policy["limits"][name] for name in NAMES]
        or timing["replay"] != expected
    ):
        raise ValueError("Timed predictions differ from the refit policy")
    return stats


def build(root, folder, batched):
    record, frames = load(root, folder)
    policy = calibrate(frames)
    if json.loads(json.dumps(policy)) != json.loads((folder / "policy.json").read_bytes()):
        raise ValueError("Policy differs from grouped calibration")
    batch = read_frames(root, json.loads(checked(batched, BATCH_CAPTURE)), expected_sha=SMALL_SHA)
    results, events = {}, {}
    for name, inputs in (("batch", batch), ("fixed", frames)):
        results[name], events[name] = review_page(root, folder, name, inputs)
    limits = {}
    for row, *_ in frames:
        fold = policy["assignments"][row["group"]]
        limits[row["row_id"]] = [policy["folds"][fold]["limits"][name] for name in NAMES]
    results["held"], events["held"] = review_page(root, folder, "held", frames, limits)
    held = predictions(record, frames, policy)
    augmented = predictions(record, frames, policy, selective=True)
    offsets = {i: len(img["whole"]) for i, img in record["images"].items()}
    candidates = {
        i: img["whole"] + augmented[i][len(held[i]) :] for i, img in record["images"].items()
    }
    results["held_tiles"], events["held_tiles"] = review_page(
        root, folder, "held_tiles", dataset(root, record, candidates), limits, offsets
    )
    for mode in ("fixed", "held", "refit"):
        for selective in (False, True):
            name = mode + ("_tiles" if selective else "")
            boxes = predictions(record, frames, policy, selective=selective, mode=mode)
            report = summarize(analyze(dataset(root, record, boxes), min(GRID)))
            if name in results and results[name] != report:
                raise ValueError("Viewer count mismatch")
            results[name] = report
            if mode == "refit":
                report["runtime"] = verify_timing(
                    folder, "sliced" if selective else "whole", record, boxes, policy
                )
    runtime_chart(
        folder,
        record["gpu"],
        "YOLO26s",
        [
            ("Full 960", results["refit"]["runtime"], BLUE),
            ("Selective", results["refit_tiles"]["runtime"], TEAL),
        ],
    )
    for metric in ("precision", "recall"):
        bars(
            folder / f"{metric}.png",
            f"YOLO26s   /   {metric.title()} by class",
            "Cross-fitted class thresholds   |   Each scene group held out once   |   IoU >= 0.50",
            NAMES,
            [
                (label, [results[key]["classes"][n][metric] for n in NAMES], color)
                for label, key, color in [
                    ("Full 960", "held", BLUE),
                    ("Selective SAHI", "held_tiles", TEAL),
                ]
            ],
        )
    summary = dict(
        examples=examples(events),
        results=results,
        limits=policy["limits"],
        folds=policy["folds"],
        groups=len(policy["assignments"]),
        tiles=sum(len(i["windows"]) for i in record["images"].values()),
    )
    data = json.dumps(summary, indent=2, allow_nan=False)
    (folder / "summary.json").write_text(data)
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8-sig")
    (folder / "index.html").write_text(template.replace("__SUMMARY__", data), encoding="utf-8")
    for key, r in results.items():
        print(key, r["tp"], r["fp"], r["fn"], r["small"]["matched"], r.get("runtime", ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("batched", type=Path)
    args = parser.parse_args()
    build(args.dataset.resolve(), args.folder.resolve(), args.batched.resolve())
