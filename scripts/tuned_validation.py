"""Measure selected checkpoints separately and pair their validation references offline."""

import argparse
import json
import math
import tempfile
from collections import Counter
from pathlib import Path

from scripts.pilot_charts import BLUE, TEAL, bars
from scripts.resolution_benchmark import benchmark
from scripts.resolution_report import load_timing, paired_cases, validation
from scripts.sliced_report import runtime_chart
from scripts.tuning_report import MODELS, read_run
from scripts.validation_predictions import capture


def measure(root, pair, output, name, mode):
    record = read_run(pair, name)
    if record["status"] != "complete":
        raise ValueError("Complete training before evaluation")
    path = output / f"{name}-{mode}.json"
    if path.exists():
        raise FileExistsError(path)
    weights = pair / name / "fit/weights/best.pt"
    digest = record["selected_weights"]
    if mode == "pipeline":
        result = benchmark(root, weights, 960, mode, expected_sha=digest)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            result = capture(root, weights, Path(tmp), 960, expected_sha=digest)
    with path.open("x") as handle:
        json.dump(result, handle, allow_nan=False)


def verify_replay(run, result, timing):
    if run["status"] != "complete" or run["ultralytics"] != result["ultralytics"]:
        raise ValueError("Incompatible validation run")
    if any(run[key] != timing[key] for key in ("gpu", "torch", "cuda", "ultralytics")):
        raise ValueError("Inconsistent benchmark environment")
    for metric, value in run["tuned_all"]["mean"].items():
        if not math.isclose(value, result["mean"][metric], abs_tol=1e-6):
            raise ValueError("Standalone validation did not reproduce the selected model")
    return load_timing(timing, "pipeline", 960, expected_sha=run["selected_weights"])


def build(root, pair, folder):
    methods = []
    summary = {}
    quality = []
    costs = []
    for name, color in zip(reversed(MODELS), (BLUE, TEAL), strict=True):
        run = read_run(pair, name)
        result = json.loads((folder / f"{name}-quality.json").read_bytes())
        timing = json.loads((folder / f"{name}-pipeline.json").read_bytes())
        runtime = verify_replay(run, result, timing)
        item = validation(root, result, 960, expected_sha=run["selected_weights"])
        methods.append(item)
        stats = item[0]
        stats.update(runtime=runtime, weights=run["selected_weights"])
        summary[name] = stats
        label = name.replace("yolo", "YOLO")
        small = stats["size"]["small"]
        values = [
            stats["mean"]["ap50_95"],
            stats["precision"],
            stats["recall"],
            small["matched"] / small["total"],
            small["no_helmet_matched"] / small["no_helmet"],
            small["no_vest_matched"] / small["no_vest"],
        ]
        quality.append((label, values, color))
        costs.append((label, dict(**runtime, allocated=runtime["allocated_mib"]), color))
    view = paired_cases(root, folder, methods)
    view["tuned"] = True
    summary["changes"] = Counter(c["outcome"] for c in view["cases"])
    bars(
        folder / "quality.png",
        "YOLO26   /   Selected weights at 960 px",
        "204 images   |   Box counts at 25% confidence and IoU >= 0.50   |   AP uses ranking",
        ["mAP50-95", "Precision", "Recall", "Small-box recall", "Tiny no_helmet", "Tiny no_vest"],
        quality,
    )
    runtime_chart(folder, timing["gpu"], "YOLO26", costs)
    template = Path(__file__).with_name("resolution_report.html").read_text(encoding="utf-8-sig")
    (folder / "index.html").write_text(
        template.replace("__DATA__", json.dumps(view, allow_nan=False)), encoding="utf-8"
    )
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(summary["changes"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("pair", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--mode", choices=("pipeline", "quality"))
    args = parser.parse_args()
    if bool(args.model) != bool(args.mode):
        parser.error("Specify both model and mode or neither")
    if args.model:
        measure(args.dataset, args.pair, args.output, args.model, args.mode)
    else:
        build(args.dataset.resolve(), args.pair.resolve(), args.output.resolve())
