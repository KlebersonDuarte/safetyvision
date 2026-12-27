"""Build an offline progress page for the two training jobs."""

import argparse
import csv
import json
import math
import time
from datetime import UTC, datetime
from html import escape
from pathlib import Path

from scripts.fine_tune import CHECKPOINTS, EVAL, TRAIN
from scripts.pilot import SCORES, checked, scores
from scripts.pilot_charts import BLUE, TEAL, bars
from scripts.prepare_ppe import NAMES
from scripts.verify_ppe import MANIFEST_SHA

MODELS = ("yolo26s", "yolo26n")


def read_run(folder, stem):
    file = folder / stem / "run.json"
    if not file.exists():
        return {"status": "queued"}
    record = json.loads(file.read_bytes())
    if record["status"] in ("starting", "incomplete"):
        return record
    if (
        record["model"] != stem
        or record["base_weights"] != CHECKPOINTS[stem + ".pt"]
        or record["manifest"] != MANIFEST_SHA
        or record["training"] != TRAIN
        or record["evaluation"] != EVAL
        or record["settings"]["imgsz"] != 960
        or record["settings"]["seed"] != 42
    ):
        raise ValueError("Mismatched training protocol")
    if record["status"] == "complete":
        checked(file.parent / "fit/weights/best.pt", record["selected_weights"])
        if not 1 <= record["best_epoch"] <= len(record["history"]) <= TRAIN["epochs"]:
            raise ValueError("Invalid selected epoch")
        for name in ("baseline", "tuned_person", "tuned_all"):
            result = record[name]
            classes = NAMES if name == "tuned_all" else NAMES[:1]
            if set(result["classes"]) != set(classes):
                raise ValueError("Missing validation classes")
            for row in [result["mean"], *result["classes"].values()]:
                scores(row[k] for k in SCORES)
    return record


def gpu(folder):
    with (folder / "gpu.csv").open() as f:
        rows = list(csv.reader(f, skipinitialspace=True))[1:]
    samples = []
    for row in rows:
        if len(row) != 5:
            continue
        try:
            values = list(map(float, row[1:]))
        except ValueError:
            continue
        if all(math.isfinite(v) for v in values):
            samples.append(values)
    if not samples:
        return "Awaiting GPU telemetry"
    temp, util, mib, power = samples[-1]
    return (
        f"{temp:.0f} °C · {util:.0f}% GPU · {mib / 1024:.1f} GiB · {power:.0f} W"
        f" &nbsp; | &nbsp; Peak observed {max(s[0] for s in samples):.0f} °C"
        f" · {max(s[2] for s in samples) / 1024:.1f} GiB"
    )


def card(stem, record):
    rows = record.get("history", [])
    name = stem.replace("yolo", "YOLO")
    progress = f"{len(rows)} / {TRAIN['epochs']}"
    title = (
        f"<header><h2>{name}</h2><strong>{escape(record['status'])} · {progress}</strong></header>"
    )
    if not rows:
        return title + "<p>Curves appear after the first saved epoch.</p>"
    row = rows[-1]
    best = record["best_epoch"]
    peak = rows[best - 1]["metrics/mAP50-95(B)"]
    value = row["metrics/mAP50-95(B)"]
    return (
        title + f'<progress value="{len(rows)}" max="{TRAIN["epochs"]}"></progress>'
        f"<p>Latest mAP50-95 <b>{value:.2%}</b> · Best <b>{peak:.2%}</b> at epoch {best}</p>"
        f'<img src="{stem}/learning.png" alt="{name} raw validation and loss curves">'
    )


def comparison(folder, records):
    for key, title, labels, metric in (
        ("scores", "Selected checkpoints", ["Precision", "Recall", "mAP50", "mAP50-95"], None),
        ("classes", "Average precision by class", NAMES, "ap50_95"),
    ):
        series = []
        for stem, color in zip(MODELS, (TEAL, BLUE), strict=True):
            result = records[stem]["tuned_all"]
            values = (
                [result["classes"][name][metric] for name in NAMES]
                if metric
                else [result["mean"][m] for m in SCORES]
            )
            series.append((stem.replace("yolo", "YOLO"), values, color))
        bars(
            folder / f"{key}.png",
            title,
            "Validation at 960 px   |   Five classes   |   FP32"
            + ("   |   AP50-95" if metric else ""),
            labels,
            series,
        )


def build(folder, live=False):
    records = {name: read_run(folder, name) for name in MODELS}
    complete = all(r["status"] == "complete" for r in records.values())
    failed = any(r["status"] == "incomplete" for r in records.values())
    stale = not (complete or failed) and time.time() - (folder / "gpu.csv").stat().st_mtime > 120
    refresh = live and not (complete or failed or stale)
    cards = "".join(f"<section>{card(name, r)}</section>" for name, r in records.items())
    result = "<h2>Telemetry stopped. Verify the container before resuming.</h2>" if stale else ""
    if complete:
        if records[MODELS[0]]["settings"] != records[MODELS[1]]["settings"]:
            raise ValueError("Incompatible training settings")
        comparison(folder, records)
        result = (
            "<h2>Separate validation of selected weights</h2><main>"
            '<img src="scores.png" alt="Overall scores">'
            '<img src="classes.png" alt="AP50-95 by class"></main>'
        )
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8-sig")
    page = (
        template.replace(
            "__REFRESH__", '<meta http-equiv="refresh" content="15">' if refresh else ""
        )
        .replace("__STAMP__", datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC"))
        .replace("__GPU__", gpu(folder))
        .replace("__CARDS__", cards)
        .replace("__RESULT__", result)
    )
    tmp = folder / "index.tmp"
    tmp.write_text(page, encoding="utf-8")
    tmp.replace(folder / "index.html")
    return refresh


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    while build(args.folder, args.watch):
        time.sleep(10)
