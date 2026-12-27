"""Fine-tune one verified YOLO26 checkpoint on the frozen development split."""

import argparse
import csv
import hashlib
import json
import math
import platform
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

from scripts.pilot import WEIGHTS_SHA, checked, save, stage, summarize
from scripts.pilot_charts import curves
from scripts.prepare_ppe import NAMES
from scripts.verify_ppe import MANIFEST_SHA

CHECKPOINTS = {
    "yolo26n.pt": WEIGHTS_SHA,
    "yolo26s.pt": "646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b",
}
TRAIN = dict(
    epochs=40,
    patience=10,
    freeze=0,
    batch=8,
    workers=2,
    amp=True,
    optimizer="AdamW",
    lr0=0.001,
    cos_lr=True,
    warmup_epochs=3.0,
    save=True,
    val=True,
    cache=False,
    mosaic=0.0,
    close_mosaic=0,
    mixup=0.0,
    cutmix=0.0,
    copy_paste=0.0,
    translate=0.05,
    scale=0.15,
    fliplr=0.5,
    hsv_h=0.0,
    hsv_s=0.15,
    hsv_v=0.15,
)
EVAL = dict(
    batch=8, workers=0, conf=0.001, iou=0.7, max_det=300, half=False, rect=True, split="val"
)


def history(path):
    with path.open() as f:
        rows = [{k.strip(): float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    if not rows or len(rows) > TRAIN["epochs"]:
        raise ValueError("Invalid epoch count")
    for i, row in enumerate(rows, 1):
        if row["epoch"] != i or not all(math.isfinite(v) for v in row.values()):
            raise ValueError("Invalid learning curve")
        if not 0 <= row["metrics/mAP50-95(B)"] <= 1:
            raise ValueError("Invalid validation score")
    return rows


def restore(folder, digest, output, record):
    """Seed a fresh run from a verified best checkpoint, retaining only its history."""
    prior = json.loads((folder / "run.json").read_bytes())
    for field in (
        "model",
        "manifest",
        "base_weights",
        "training",
        "evaluation",
        "settings",
        "torch",
        "ultralytics",
    ):
        if prior[field] != record[field]:
            raise ValueError(f"Different resume configuration for {field}")
    if prior["status"] not in ("training", "incomplete"):
        raise ValueError("Expected an interrupted training run")
    epoch = prior["best_epoch"]
    csv_path = folder / "fit/results.csv"
    rows = history(csv_path)[:epoch]
    for row in rows[prior.get("resumed_epoch", 0) :]:
        row["time"] += prior.get("prior_seconds", 0)
    if not 0 < epoch < TRAIN["epochs"] or len(rows) != epoch or rows != prior["history"][:epoch]:
        raise ValueError("Inconsistent checkpoint history")
    data = checked(folder / "fit/weights/best.pt", digest)
    checkpoint = output / "fit/weights/best.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=False)
    checkpoint.write_bytes(data)
    with (output / "fit/results.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    record.update(
        resumed_epoch=epoch,
        resumed_weights=digest,
        prior_seconds=rows[-1]["time"],
        best_epoch=epoch,
        history=rows,
        baseline=prior["baseline"],
        peak_allocated=prior["peak_allocated"],
        peak_reserved=prior["peak_reserved"],
    )
    return checkpoint


def train(root, weights, output, scratch, record, resume):
    import torch
    import ultralytics
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for full training")
    digest = CHECKPOINTS[weights.name]
    checked(weights, digest)
    data, counts = stage(root, scratch)
    common = dict(device=0, imgsz=960, plots=False, seed=42, deterministic=True, verbose=False)
    record.update(
        manifest=MANIFEST_SHA,
        base_weights=digest,
        model=weights.stem,
        gpu=torch.cuda.get_device_name(0),
        python=platform.python_version(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        ultralytics=ultralytics.__version__,
        settings=common,
        training=TRAIN,
        evaluation=EVAL,
        status="baseline",
    )
    save(output, record)

    def evaluate(path, name, person_only):
        model = YOLO(path)
        if model.names[0] != "person" or (
            not person_only and model.names != dict(enumerate(NAMES))
        ):
            raise ValueError("Unexpected model class mapping")
        start = time.perf_counter()
        metrics = model.val(
            **common,
            **EVAL,
            data=data,
            project=str(output),
            name=name,
            classes=[0] if person_only else None,
        )
        record[name] = summarize(metrics, counts, person_only)
        record[name]["seconds"] = time.perf_counter() - start
        save(output, record)

    if resume:
        checkpoint = restore(Path(resume[0]), resume[1], output, record)
        model = YOLO(checkpoint)
        if model.ckpt["epoch"] + 1 != record["resumed_epoch"] or not model.ckpt.get("optimizer"):
            raise ValueError("Expected a resumable best checkpoint")
    else:
        evaluate(weights, "baseline", True)
        model = YOLO(weights)

    def started(trainer):
        if (
            trainer.start_epoch != record.get("resumed_epoch", 0)
            or trainer.save_dir != output / "fit"
        ):
            raise RuntimeError("Unexpected starting epoch or output directory")
        params = dict(trainer.model.named_parameters())
        record.update(
            status="training",
            amp=bool(trainer.amp),
            optimizer=type(trainer.optimizer).__name__,
            trainable=[n for n, p in params.items() if p.requires_grad],
            frozen=[n for n, p in params.items() if not p.requires_grad],
            trainable_count=sum(p.numel() for p in params.values() if p.requires_grad),
        )
        if not record["amp"] or not any(n.startswith("model.0.") for n in record["trainable"]):
            raise RuntimeError("Expected AMP and a trainable backbone")
        save(output, record)
        if resume:
            curves(output / "learning.png", record["history"], weights.stem.replace("yolo", "YOLO"))

    def progress(trainer):
        rows = history(trainer.csv)
        for row in rows[record.get("resumed_epoch", 0) :]:
            row["time"] += record.get("prior_seconds", 0)
        if trainer.batch_size != TRAIN["batch"] or len(rows) != trainer.epoch + 1:
            raise RuntimeError("Unexpected training schedule")
        if trainer.best_fitness == trainer.fitness:
            record["best_epoch"] = trainer.epoch + 1
        record.update(
            history=rows,
            peak_allocated=max(record.get("peak_allocated", 0), torch.cuda.max_memory_allocated()),
            peak_reserved=max(record.get("peak_reserved", 0), torch.cuda.max_memory_reserved()),
            updated=datetime.now(UTC).isoformat(),
        )
        save(output, record)
        curves(output / "progress.png", rows, weights.stem.replace("yolo", "YOLO"))
        (output / "progress.png").replace(output / "learning.png")
        print("Epoch saved", weights.stem, rows[-1], flush=True)

    model.add_callback("on_train_start", started)
    model.add_callback("on_model_save", progress)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    model.train(
        **common,
        **TRAIN,
        data=data,
        project=str(output),
        name="fit",
        resume=bool(resume),
        save_dir=str(output / "fit"),
        save_period=5,
    )
    record["training_seconds"] = time.perf_counter() - start + record.get("prior_seconds", 0)
    best = model.trainer.best
    epochs = len(record["history"])
    if (
        not best.is_file()
        or "best_epoch" not in record
        or (epochs < TRAIN["epochs"] and epochs - record["best_epoch"] < TRAIN["patience"])
    ):
        raise RuntimeError("Incomplete training")
    record.update(
        selected_weights=hashlib.sha256(best.read_bytes()).hexdigest(),
        stop="budget" if epochs == TRAIN["epochs"] else "early",
        status="evaluating",
    )
    save(output, record)
    del model
    torch.cuda.empty_cache()
    evaluate(best, "tuned_person", True)
    evaluate(best, "tuned_all", False)
    record["status"] = "complete"


def run(root, weights, output, resume=None):
    output.mkdir(parents=True, exist_ok=False)
    record = {"status": "starting", "started": datetime.now(UTC).isoformat()}
    save(output, record)
    try:
        with tempfile.TemporaryDirectory() as temp:
            train(root, weights, output, Path(temp), record, resume)
    except BaseException:
        record["status"] = "incomplete"
        raise
    finally:
        record["finished"] = datetime.now(UTC).isoformat()
        save(output, record)


def pair(root, base, output, resume=None):
    for file, digest in CHECKPOINTS.items():
        checked(base / file, digest)
    output.mkdir(parents=True, exist_ok=False)
    with (output / "gpu.csv").open("x") as samples:
        monitor = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=timestamp,temperature.gpu,utilization.gpu,memory.used,power.draw",
                "--format=csv,nounits",
                "-l",
                "5",
            ],
            stdout=samples,
        )
        try:
            for stem in ("yolo26s", "yolo26n"):
                subprocess.run(
                    [
                        "python",
                        "-u",
                        "-m",
                        "scripts.fine_tune",
                        str(root),
                        str(base / f"{stem}.pt"),
                        str(output / stem),
                        *(["--resume-small", *resume] if resume and stem == "yolo26s" else []),
                        "--single",
                    ],
                    check=True,
                )
        finally:
            monitor.terminate()
            monitor.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--single", action="store_true")
    parser.add_argument("--resume-small", nargs=2, metavar=("FOLDER", "BEST_SHA256"))
    args = parser.parse_args()
    action = run if args.single else pair
    action(args.dataset.resolve(), args.weights.resolve(), args.output.resolve(), args.resume_small)
