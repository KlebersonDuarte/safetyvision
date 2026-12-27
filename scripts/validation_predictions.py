"""Capture pilot validation predictions before confidence filtering for error review."""

import argparse
import json
import tempfile
from pathlib import Path

from scripts.pilot import checked, scores
from scripts.prepare_ppe import NAMES
from scripts.verify_ppe import MANIFEST_SHA

PILOT_SHA = "f5d8a41dba2a68554be303bba931b10fc7bbc250c0fe564f27282d0a34a169eb"


def stage_validation(root, scratch):
    manifest = checked(root / "manifest.jsonl", MANIFEST_SHA)
    rows = {}
    for line in manifest.splitlines():
        item = json.loads(line)
        if item["split"] != "val":
            continue
        name = Path(item["file"])
        for folder, file, key in [
            ("images", name, "image_sha256"),
            ("labels", name.with_suffix(".txt"), "label_sha256"),
        ]:
            path = Path(folder) / "val" / file
            data = checked(root / path, item[key])
            (scratch / path).parent.mkdir(exist_ok=True, parents=True)
            (scratch / path).write_bytes(data)
        rows[name.name] = item["row_id"]
    return rows


def enhance_luminance(rgb):
    """Apply a fixed local contrast experiment to the resized RGB input."""
    import cv2

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def capture(root, weights, scratch, resolution=640, clahe=False, *, expected_sha=PILOT_SHA):
    import torch
    from ultralytics import YOLO, __version__
    from ultralytics.models.yolo.detect.val import DetectionValidator

    checked(weights, expected_sha)
    rows = stage_validation(root, scratch)
    data = scratch / "validation.yaml"
    # The dataset reader requires a train key even for validation-only runs.
    data.write_text(json.dumps({"train": "images/val", "val": "images/val", "names": NAMES}))
    predictions = {}

    class ReviewValidator(DetectionValidator):
        def preprocess(self, batch):
            if clahe:
                for image in batch["img"]:
                    rgb = image.permute(1, 2, 0).contiguous().numpy()
                    image.copy_(torch.from_numpy(enhance_luminance(rgb)).permute(2, 0, 1))
            return super().preprocess(batch)

        def update_metrics(self, preds, batch):
            super().update_metrics(preds, batch)
            for pred, target in zip(preds, self._prepare_batch(batch), strict=True):
                index = rows[Path(target["im_file"]).name]
                if index in predictions:
                    raise ValueError("Repeated validation image")
                boxes = self.scale_preds(pred, target)["bboxes"].tolist()
                predictions[index] = [
                    [int(cls), conf, *box]
                    for cls, conf, box in zip(
                        pred["cls"].tolist(), pred["conf"].tolist(), boxes, strict=True
                    )
                    if conf >= 0.05
                ]

    model = YOLO(weights)
    if model.names != dict(enumerate(NAMES)):
        raise ValueError("Checkpoint class order mismatch")
    torch.cuda.reset_peak_memory_stats()
    result = model.val(
        validator=ReviewValidator,
        data=str(data),
        device=0,
        batch=8,
        imgsz=resolution,
        conf=0.001,
        iou=0.7,
        max_det=300,
        rect=True,
        workers=0,
        seed=42,
        plots=False,
        verbose=False,
        project=str(scratch),
        name="review",
        split="val",
    )
    if set(predictions) != set(rows.values()) or len(rows) != 204:
        raise ValueError("Incomplete validation run")
    return dict(
        weights=expected_sha,
        manifest=MANIFEST_SHA,
        ultralytics=__version__,
        resolution=resolution,
        contrast="clahe" if clahe else "original",
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
        per_class={name: scores(result.box.class_result(i)) for i, name in enumerate(NAMES)},
        mean=scores(result.box.mean_results()),
        predictions=predictions,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resolution", type=int, choices=(640, 960), default=640)
    parser.add_argument("--clahe", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with tempfile.TemporaryDirectory() as temp:
        record = capture(args.dataset, args.weights, Path(temp), args.resolution, args.clahe)
    with args.output.open("x") as file:
        json.dump(record, file, allow_nan=False)
    print(record["mean"])
