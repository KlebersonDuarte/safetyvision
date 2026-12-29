"""Paired continuation from one pinned checkpoint, using only train and validation data."""

import argparse
import json
import tempfile
import time
from hashlib import sha256
from pathlib import Path

import numpy as np

from safetyvision.images import decode
from scripts.fine_tune import TRAIN, history
from scripts.pilot import checked, save, stage
from scripts.pilot_charts import curves
from scripts.prepare_ppe import NAMES
from scripts.selection import SMALL_SHA
from scripts.sliced_metrics import average_precision
from scripts.verify_ppe import MANIFEST_SHA

ARMS = {"uniform": 0.0, "weighted": 0.5}
RECIPE = dict(
    TRAIN,
    epochs=4,
    freeze=10,
    lr0=0.0001,
    warmup_epochs=0.0,
    warmup_bias_lr=0.0,
    imgsz=960,
    device=0,
    seed=42,
    deterministic=True,
    verbose=False,
    plots=False,
)


def validate_names(model):
    if model.task != "detect" or model.names != dict(enumerate(NAMES)):
        raise ValueError("Incompatible detector")


def capture(root, weights, output, record):
    from ultralytics import YOLO

    digest = record["selected"]
    checked(weights, digest)
    model = YOLO(weights)
    validate_names(model)
    images = {}
    for row in map(json.loads, checked(root / "manifest.jsonl", MANIFEST_SHA).splitlines()):
        if row["split"] != "val":
            continue
        data = checked(root / "images/val" / row["file"], row["image_sha256"])
        image = decode(data, "image/jpeg")[0]
        (result,) = model.predict(
            [np.asarray(image)[:, :, ::-1].copy()],
            imgsz=960,
            conf=0.0,
            iou=0.5,
            max_det=1000,
            device="cuda:0",
            save=False,
            verbose=False,
        )
        if model.predictor.device.type != "cuda":
            raise RuntimeError("CUDA required")
        boxes = [
            [int(k), s, x, y, u, v]
            for x, y, u, v, s, k in result.boxes.data.cpu().tolist()
            if s >= 0.001
        ]
        images[str(row["row_id"])] = dict(full=boxes)
    if len(images) != 204:
        raise ValueError("Incomplete validation")
    cache = dict(weights=digest, manifest=MANIFEST_SHA, images=images)
    record["ap"] = average_precision(root, cache, "full", expected_sha=digest)
    payload = json.dumps(cache, allow_nan=False).encode()
    record["capture"] = sha256(payload).hexdigest()
    (output / "validation.json").write_bytes(payload)


def run(root, weights, output, arm):
    import torch
    import ultralytics
    from ultralytics import YOLO

    checked(weights, SMALL_SHA)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    config = {} if arm == "original" else dict(RECIPE, cls_pw=ARMS[arm])
    output.mkdir(parents=True, exist_ok=False)
    record = dict(
        status="starting",
        arm=arm,
        recipe=config,
        source=SMALL_SHA,
        manifest=MANIFEST_SHA,
        torch=torch.__version__,
        ultralytics=ultralytics.__version__,
        gpu=torch.cuda.get_device_name(0),
    )
    save(output, record)

    def started(trainer):
        actual = getattr(trainer.model, "class_weights", None)
        if not trainer.amp or trainer.start_epoch or trainer.args.cls_pw != config["cls_pw"]:
            raise RuntimeError("Unexpected training settings")
        if arm == "weighted" and (actual is None or actual[4] <= actual[2]):
            raise RuntimeError("Expected increased weight for no_vest")
        record.update(
            status="training",
            class_weights=actual.tolist() if actual is not None else [1.0] * len(NAMES),
            trainable=sum(p.numel() for p in trainer.model.parameters() if p.requires_grad),
        )
        save(output, record)

    def progress(trainer):
        rows = history(trainer.csv)
        record.update(history=rows, peak_mib=torch.cuda.max_memory_allocated() / 2**20)
        save(output, record)
        curves(output / "learning.png", rows, "YOLO26s · " + arm)
        print(arm, "epoch", trainer.epoch + 1, rows[-1]["metrics/mAP50-95(B)"], flush=True)

    try:
        if arm == "original":
            record["selected"] = SMALL_SHA
            capture(root, weights, output, record)
            record["status"] = "complete"
            return
        with tempfile.TemporaryDirectory() as folder:
            data, _ = stage(root, Path(folder))
            model = YOLO(weights)
            validate_names(model)
            model.add_callback("on_train_start", started)
            model.add_callback("on_model_save", progress)
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            model.train(
                data=data, project=str(output), name="fit", save_dir=str(output / "fit"), **config
            )
            last = output / "fit/weights/last.pt"
            if len(record["history"]) != config["epochs"] or last != model.trainer.last:
                raise RuntimeError("Incomplete continuation")
            record.update(
                status="evaluating",
                seconds=time.monotonic() - start,
                selected=sha256(last.read_bytes()).hexdigest(),
            )
            save(output, record)
            del model
            torch.cuda.empty_cache()
            capture(root, last, output, record)
            record["status"] = "complete"
    except BaseException:
        record["status"] = "incomplete"
        raise
    finally:
        save(output, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("original", *ARMS))
    args = parser.parse_args()
    run(Path("/ppe"), Path("/base/best.pt"), Path("/results") / args.arm, args.arm)
