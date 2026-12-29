"""Score cached whole-frame and sliced boxes on the same original pixel grid."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.pilot import checked, scores
from scripts.prepare_ppe import NAMES, parse_labels
from scripts.validation_predictions import PILOT_SHA
from scripts.verify_ppe import MANIFEST_SHA


def average_precision(root, record, method, *, expected_sha=PILOT_SHA):
    if record["weights"] != expected_sha or record["manifest"] != MANIFEST_SHA:
        raise ValueError("Unexpected validation artifacts")
    inputs = []
    for row in map(json.loads, checked(root / "manifest.jsonl", MANIFEST_SHA).splitlines()):
        if row["split"] != "val":
            continue
        file = Path(row["file"])
        label = checked(root / "labels/val" / file.with_suffix(".txt"), row["label_sha256"])
        refs, _ = parse_labels(label.decode(), sum(row["counts"].values()))
        inputs.append((row, refs, record["images"][str(row["row_id"])][method]))
    return ranked_metrics(inputs, NAMES, 2213)


def ranked_metrics(inputs, names, support):
    """Use the same AP implementation for verified splits and supported class sets."""
    import torch
    from ultralytics.models.yolo.detect.val import DetectionValidator
    from ultralytics.utils.metrics import DetMetrics

    metrics = DetMetrics(names=dict(enumerate(names)))
    validator = DetectionValidator(save_dir=Path("/tmp/sahi-metrics"), args={"plots": False})
    for row, refs, values in inputs:
        file = Path(row["file"])
        w, h = row["width"], row["height"]
        cls = torch.tensor([b.category for b in refs], dtype=torch.float32)
        xyxy = torch.tensor(
            [
                [(b.x - b.w / 2) * w, (b.y - b.h / 2) * h, (b.x + b.w / 2) * w, (b.y + b.h / 2) * h]
                for b in refs
            ],
            dtype=torch.float32,
        ).reshape(-1, 4)
        pred = torch.tensor(sorted(values, key=lambda p: -p[1])[:300], dtype=torch.float32).reshape(
            -1, 6
        )
        stats = validator._process_batch(
            {"bboxes": pred[:, 2:], "cls": pred[:, 0]}, {"bboxes": xyxy, "cls": cls}
        )
        metrics.update_stats(
            dict(
                **stats,
                conf=pred[:, 1].numpy(),
                pred_cls=pred[:, 0].numpy(),
                target_cls=cls.numpy(),
                target_img=np.unique(cls.numpy()),
                im_name=file.name,
            )
        )
    metrics.process(plot=False)
    if (
        list(metrics.box.ap_class_index) != list(range(len(names)))
        or sum(metrics.nt_per_class) != support
    ):
        raise ValueError("Unexpected class support")
    return dict(
        mean=scores(metrics.box.mean_results()),
        classes={name: scores(metrics.box.class_result(i)) for i, name in enumerate(names)},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    capture = (args.folder / "quality.json").read_bytes()
    data = json.loads(capture)
    if data["mode"] != "quality" or data["confidence"] != 0.001 or len(data["images"]) != 204:
        raise ValueError("Incomplete validation capture")
    result = {name: average_precision(args.dataset, data, name) for name in ("whole", "sliced")}
    result["capture_sha256"] = hashlib.sha256(capture).hexdigest()
    (args.folder / "ap.json").write_text(json.dumps(result, allow_nan=False, indent=2))
    print(result)
