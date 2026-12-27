"""Choose per-class confidence thresholds with scene-grouped validation."""

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts.error_review import CUTOFF, analyze, read_frames
from scripts.prepare_ppe import NAMES
from scripts.selection import GRID, SMALL_SHA, select
from scripts.sliced_report import validate, validate_windows
from scripts.verify_ppe import MANIFEST_SHA

FOLDS = 5
BETA = {name: 0.5 if name.startswith("no_") else 1.0 for name in NAMES}


def assign(groups):
    """Balance image counts while keeping all rows of a scene together."""
    sizes = Counter(groups)
    if len(sizes) < FOLDS:
        raise ValueError("Too few independent groups")
    bins = [0] * FOLDS
    result = {}
    for group in sorted(sizes, key=lambda g: (-sizes[g], g)):
        fold = bins.index(min(bins))
        result[group] = fold
        bins[fold] += sizes[group]
    return result


def metrics(tp, fp, fn, beta):
    b = beta**2
    denominator = (1 + b) * tp + fp + b * fn
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        objective=(1 + b) * tp / denominator if denominator else 0,
    )


def by_class(matrix):
    result = {}
    for i, name in enumerate(NAMES):
        tp = matrix[i][i]
        result[name] = metrics(
            tp, sum(row[i] for row in matrix) - tp, sum(matrix[i]) - tp, BETA[name]
        )
    return result


def choose(curve):
    if not any(m["tp"] for m in curve.values()):
        return CUTOFF
    return max(curve, key=lambda t: (curve[t]["objective"], -abs(round(t * 100) - 25), t))


def fit(sweeps, exclude=None):
    included = [fold for i, fold in enumerate(sweeps) if i != exclude]
    curves = {}
    for name in NAMES:
        curve = {}
        for threshold in GRID:
            counts = [
                sum(fold[threshold][name][key] for fold in included) for key in ("tp", "fp", "fn")
            ]
            curve[threshold] = metrics(*counts, BETA[name])
        curves[name] = curve
    return {name: choose(curve) for name, curve in curves.items()}, curves


def dataset(root, record, predictions):
    return read_frames(
        root,
        dict(weights=record["weights"], manifest=record["manifest"], predictions=predictions),
        expected_sha=SMALL_SHA,
    )


def load(root, folder):
    record = json.loads((folder / "quality.json").read_bytes())
    validate(record, "quality", expected_sha=SMALL_SHA, floor=min(GRID))
    images = record["images"]
    frames = dataset(root, record, {k: v["whole"] for k, v in images.items()})
    dataset(root, record, {k: v["sliced"] for k, v in images.items()})
    for row, *_ in frames:
        validate_windows(images[str(row["row_id"])]["windows"], row["width"], row["height"])
    return record, frames


def calibrate(frames):
    assignments = assign(row["group"] for row, *_ in frames)
    parts = [[] for _ in range(FOLDS)]
    for frame in frames:
        parts[assignments[frame[0]["group"]]].append(frame)
    sweeps = [{t: by_class(analyze(part, t)["matrix"]) for t in GRID} for part in parts]
    limits, curves = fit(sweeps)
    folds = [
        dict(images=len(part), limits=fit(sweeps, i)[0], support=sweeps[i][CUTOFF])
        for i, part in enumerate(parts)
    ]
    return dict(
        version="yolo26s-960-v1",
        weights=SMALL_SHA,
        manifest=MANIFEST_SHA,
        beta=BETA,
        limits=limits,
        assignments=assignments,
        folds=folds,
        curves=curves,
    )


def predictions(record, frames, policy, *, selective=False, mode="held"):
    result = {}
    for row, *_ in frames:
        key = str(row["row_id"])
        image = record["images"][key]
        if mode == "fixed":
            limits = [CUTOFF] * len(NAMES)
        else:
            config = policy
            if mode == "held":
                config = policy["folds"][policy["assignments"][row["group"]]]
            elif mode != "refit":
                raise ValueError("Unknown evaluation mode")
            limits = [config["limits"][name] for name in NAMES]
        result[key] = select(
            image["whole"],
            limits,
            image["sliced"] if selective else None,
            max(row["width"], row["height"]),
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    _, frames = load(args.dataset, args.folder)
    policy = calibrate(frames)
    with (args.folder / "policy.json").open("x") as out:
        json.dump(policy, out, indent=2, allow_nan=False)
    print(policy["limits"])
    for fold in policy["folds"]:
        print(fold["images"], fold["limits"])
