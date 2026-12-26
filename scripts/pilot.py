"""Run the original COCO person baseline and a short, isolated GPU pilot."""

import argparse
import csv
import hashlib
import json
import math
import platform
import tempfile
import time
from collections import Counter
from pathlib import Path

from scripts.prepare_ppe import NAMES
from scripts.verify_ppe import MANIFEST_SHA

WEIGHTS_SHA = "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"
SCORES = ("precision", "recall", "ap50", "ap50_95")
EPOCHS = 5


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected digest for {path.name}")
    return data


def stage(source, target):
    """Copy verified training and validation pairs only. Keep label caches disposable."""
    rows = checked(source / "manifest.jsonl", MANIFEST_SHA)
    totals = Counter()
    for line in rows.splitlines():
        row = json.loads(line)
        split = row["split"]
        if split not in ("train", "val"):
            continue
        image = Path(row["file"])
        for folder, name, key in (
            ("images", image, "image_sha256"),
            ("labels", image.with_suffix(".txt"), "label_sha256"),
        ):
            path = Path(folder) / split / name
            data = checked(source / path, row[key])
            (target / path).parent.mkdir(parents=True, exist_ok=True)
            (target / path).write_bytes(data)
        if split == "val":
            totals.update(row["counts"])
    config = target / "data.yaml"
    config.write_text(json.dumps({"train": "images/train", "val": "images/val", "names": NAMES}))
    return str(config), totals


def scores(values):
    result = dict(zip(SCORES, map(float, values), strict=True))
    if not all(0 <= v <= 1 for v in result.values()):
        raise ValueError("Invalid validation metric")
    return result


def summarize(metrics, counts, person_only):
    names = NAMES[:1] if person_only else NAMES
    if list(metrics.box.ap_class_index) != list(range(len(names))):
        raise ValueError("Unexpected validation classes")
    result = {}
    for i, name in enumerate(names):
        support = int(metrics.nt_per_class[i])
        if support != counts[name]:
            raise ValueError(f"Unexpected validation support for {name}")
        result[name] = {"boxes": support, **scores(metrics.box.class_result(i))}
    return {"classes": result, "mean": scores(metrics.box.mean_results())}


def save(output, record):
    tmp = output / "run.tmp"
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    tmp.replace(output / "run.json")


def experiment(options, scratch, record):
    import torch
    import ultralytics
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise RuntimeError("The pilot requires CUDA")
    checked(options.weights, WEIGHTS_SHA)
    data, counts = stage(options.dataset, scratch)
    output = options.output
    common = dict(
        data=data,
        device=0,
        imgsz=640,
        batch=options.batch,
        workers=0,
        plots=False,
        project=str(output),
        seed=42,
        deterministic=True,
        verbose=False,
    )
    record.update(
        manifest=MANIFEST_SHA,
        base_weights=WEIGHTS_SHA,
        gpu=torch.cuda.get_device_name(0),
        python=platform.python_version(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        ultralytics=ultralytics.__version__,
        batch=options.batch,
        seed=42,
        imgsz=640,
        evaluation=dict(conf=0.001, iou=0.7, max_det=300, half=False, rect=True, split="val"),
    )

    def evaluate(weights, name, person_only):
        model = YOLO(weights)
        names = NAMES[:1] if person_only else NAMES
        if any(model.names[i] != label for i, label in enumerate(names)):
            raise ValueError("Model class mapping mismatch")
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        metrics = model.val(
            **common, **record["evaluation"], name=name, classes=[0] if person_only else None
        )
        values = summarize(metrics, counts, person_only)
        values.update(
            seconds=time.perf_counter() - start, peak_allocated=torch.cuda.max_memory_allocated()
        )
        record[name] = values
        save(output, record)
        print(name, values, flush=True)

    evaluate(options.weights, "baseline", True)
    record["status"] = "training"
    model = YOLO(options.weights)

    def started(trainer):
        record["trainable"] = [n for n, p in trainer.model.named_parameters() if p.requires_grad]
        record["amp"] = bool(trainer.amp)
        record["optimizer"] = type(trainer.optimizer).__name__
        save(output, record)

    def progress(trainer):
        with trainer.csv.open() as f:
            history = [{k.strip(): float(v) for k, v in row.items()} for row in csv.DictReader(f)]
        if not all(math.isfinite(v) for row in history for v in row.values()):
            raise ValueError("Non-finite learning curve")
        record["history"] = history
        record["peak_allocated"] = torch.cuda.max_memory_allocated()
        record["peak_reserved"] = torch.cuda.max_memory_reserved()
        if trainer.best_fitness == trainer.fitness:
            record["best_epoch"] = trainer.epoch + 1
        save(output, record)
        print("Completed epoch", history[-1], flush=True)

    model.add_callback("on_train_start", started)
    model.add_callback("on_model_save", progress)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    model.train(
        **common,
        name="pilot",
        epochs=EPOCHS,
        freeze=10,
        amp=True,
        optimizer="AdamW",
        lr0=0.001,
        warmup_epochs=1.0,
        save=True,
        val=True,
        mosaic=0.0,
        close_mosaic=0,
        mixup=0.0,
        cutmix=0.0,
        copy_paste=0.0,
        translate=0.0,
        scale=0.0,
        fliplr=0.5,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.15,
    )
    record["training_seconds"] = time.perf_counter() - start
    best = model.trainer.best
    if len(record["history"]) != EPOCHS or not best.is_file():
        raise RuntimeError("Incomplete training run")
    record["selected_weights"] = hashlib.sha256(best.read_bytes()).hexdigest()
    record["status"] = "evaluating"
    save(output, record)
    evaluate(best, "pilot_person", True)
    evaluate(best, "pilot_all", False)
    record["status"] = "complete"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch", choices=(4, 8), type=int, default=8)
    options = parser.parse_args()
    options.output = options.output.resolve()
    options.output.mkdir(parents=True, exist_ok=False)
    record = {"status": "starting"}
    save(options.output, record)
    try:
        with tempfile.TemporaryDirectory() as scratch:
            experiment(options, Path(scratch), record)
    except BaseException:
        record["status"] = "incomplete"
        raise
    finally:
        save(options.output, record)


if __name__ == "__main__":
    main()
