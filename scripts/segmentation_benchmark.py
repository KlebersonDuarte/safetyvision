"""Paired CUDA measurements with optional instance-mask screening."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from safetyvision import association, segmentation, selective
from scripts.error_review import CUTOFF
from scripts.pilot import checked
from scripts.prepare_ppe import NAMES
from scripts.sliced_inference import FULL, run

SEG_SHA = "3da1d83e31caec96f9300eb4064f4f62882c133c7c264d63dfe61a7c197837a4"


def as_detections(boxes):
    return [association.Detection(NAMES[c], s, tuple(box)) for c, s, *box in boxes]


def reviewer(mode, checkpoint, folder=None):
    """Share identical routing and association between still frames and video."""
    model = None
    if (mode in {"segment", "selective"}) != bool(checkpoint):
        raise ValueError("Segmentation modes require a segmentation checkpoint")
    if checkpoint:
        from ultralytics import YOLO

        checked(checkpoint, SEG_SHA)
        model = YOLO(str(checkpoint))
        if model.task != "segment" or model.names.get(0) != "person":
            raise ValueError("Expected COCO segmentation checkpoint")
    latest = None

    def review(rgb, boxes):
        nonlocal latest
        instances = None
        image = Image.fromarray(rgb)
        detections = as_detections(boxes)
        route = selective.plan(image, detections, CUTOFF) if mode == "selective" else None
        latest = None
        if checkpoint and (route is None or route["reasons"]):
            result = model.predict(
                rgb[:, :, ::-1].copy(),
                device="cuda:0",
                classes=[0],
                conf=CUTOFF,
                imgsz=FULL,
                retina_masks=True,
                verbose=False,
            )[0]
            xy = result.boxes.xyxy.cpu().tolist()
            latest = (
                result.masks.data.cpu().numpy().astype(bool, copy=False)
                if result.masks is not None
                else np.empty((0, *rgb.shape[:2]), dtype=bool)
            )
            instances = list(zip(xy, latest, strict=True))
        frame = association.review_frame(
            image,
            detections,
            guarded=mode == "guarded",
            instances=instances,
            cutoff=CUTOFF,
            obstructions=route["lines"] if route else None,
        )
        if route is not None:
            frame.update(routing=route, policy_version=selective.POLICY["version"])
        return dict(boxes=boxes, frame=frame)

    def save(idx):
        if latest is None:
            return
        # Store packed mask pixels outside the synchronized per-frame timer.
        with (folder / f"{idx}.npy").open("xb") as file:
            np.save(file, np.packbits(latest, axis=2), allow_pickle=False)

    return review, save if checkpoint and folder else None, model


def evaluate(root, weights, mode, checkpoint, folder):
    review, save, model = reviewer(mode, checkpoint, folder)
    data = run(
        root,
        weights,
        "whole",
        tuned=True,
        limits=[CUTOFF] * len(NAMES),
        review=review,
        save_artifacts=save,
    )
    if checkpoint and (
        model.predictor is None
        or model.predictor.device.type != "cuda"
        or model.predictor.model.fp16
    ):
        raise RuntimeError("Expected CUDA FP32 segmentation")
    data.update(
        mode=mode,
        seg_weights=SEG_SHA if checkpoint else None,
        association=association.POLICY,
        mask_policy=segmentation.POLICY if checkpoint else None,
    )
    if mode == "selective":
        data["routing_policy"] = selective.POLICY
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "weights", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("mode", choices=("geometry", "guarded", "segment", "selective"))
    cli.add_argument("--segment", type=Path)
    cli.add_argument("--masks", type=Path)
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.masks:
        args.masks.mkdir()
    result = evaluate(args.root, args.weights, args.mode, args.segment, args.masks)
    with args.output.open("x") as file:
        json.dump(result, file, allow_nan=False)
    print({k: result[k] for k in ("mode", "gpu", "fps", "p50_ms", "p95_ms", "peak_allocated")})
