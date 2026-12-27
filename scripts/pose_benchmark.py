"""Time the complete detector and association path with an optional second GPU model."""

import argparse
import json
from pathlib import Path

from PIL import Image

from safetyvision import association, pose
from scripts.error_review import CUTOFF
from scripts.pilot import checked
from scripts.prepare_ppe import NAMES
from scripts.sliced_inference import FULL, run

POSE_SHA = "a083adb42303728ae14c4bd6bd56d80da46f82fb2564dbd6f31dcc92ea321646"


def evaluate(root, weights, checkpoint):
    model = None
    if checkpoint:
        from ultralytics import YOLO

        checked(checkpoint, POSE_SHA)
        model = YOLO(str(checkpoint))
        if model.task != "pose" or model.names != {0: "person"}:
            raise ValueError("Expected COCO person pose weights")

    def review(rgb, boxes):
        poses = None
        if model is not None:
            result = model.predict(
                rgb[:, :, ::-1].copy(), device="cuda:0", conf=CUTOFF, imgsz=FULL, verbose=False
            )[0]
            poses = [
                dict(box=box[:4], score=box[4], points=points)
                for box, points in zip(
                    result.boxes.data.cpu().tolist(),
                    result.keypoints.data.cpu().tolist(),
                    strict=True,
                )
            ]
        detections = [association.Detection(NAMES[c], s, tuple(xy)) for c, s, *xy in boxes]
        frame = association.review_frame(
            Image.fromarray(rgb), detections, poses=poses, cutoff=CUTOFF
        )
        return dict(boxes=boxes, poses=poses, frame=frame)

    data = run(root, weights, "whole", tuned=True, limits=[CUTOFF] * len(NAMES), review=review)
    if model is not None:
        predictor = model.predictor
        if predictor.device.type != "cuda" or predictor.model.fp16:
            raise RuntimeError("Expected FP32 CUDA pose inference")
    data.update(
        mode="pose" if model else "geometry",
        pose_weights=POSE_SHA if model else None,
        association=association.POLICY,
        pose_policy=pose.POLICY if model else None,
    )
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "weights", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--pose", type=Path)
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = evaluate(args.dataset, args.weights, args.pose)
    with args.output.open("x") as file:
        json.dump(result, file, allow_nan=False)
    print({k: result[k] for k in ("mode", "gpu", "fps", "p50_ms", "p95_ms", "peak_allocated")})
