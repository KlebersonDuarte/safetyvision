"""Measure synchronized batch-one GPU latency in an isolated process per configuration."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from scripts.pilot import checked
from scripts.validation_predictions import PILOT_SHA
from scripts.verify_ppe import MANIFEST_SHA

WARMUP = 10
ROUNDS = 3


def summarize(samples):
    values = np.asarray(samples, dtype=float)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all() or min(values) <= 0:
        raise ValueError("Expected positive finite milliseconds")
    return dict(
        p50_ms=float(np.median(values)),
        p95_ms=float(np.percentile(values, 95)),
        fps=float(1000 / np.mean(values)),
    )


def benchmark(root, weights, size, mode, *, expected_sha=PILOT_SHA):
    import resource

    import cv2
    import torch
    import ultralytics
    from ultralytics import YOLO

    checked(weights, expected_sha)
    manifest = checked(root / "manifest.jsonl", MANIFEST_SHA)
    rows = [r for r in map(json.loads, manifest.splitlines()) if r["split"] == "val"]
    if len(rows) != 204 or not torch.cuda.is_available():
        raise RuntimeError("Expected the complete validation set and CUDA")
    cv2.setNumThreads(1)
    net = YOLO(weights)
    options = dict(
        imgsz=size, rect=False, device=0, conf=0.25, iou=0.7, max_det=300, save=False, verbose=False
    )

    def decode(buf):
        frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Invalid validation image")
        return frame

    def pipeline(buf):
        return net.predict(decode(buf), **options)[0].boxes.data.cpu()

    def encoded(row):
        content = checked(root / "images/val" / row["file"], row["image_sha256"])
        return np.frombuffer(content, dtype=np.uint8)

    samples = []
    with torch.inference_mode():
        for row in rows[:WARMUP]:
            pipeline(encoded(row))
        predictor = net.predictor
        if predictor.model.fp16 or predictor.device.type != "cuda":
            raise RuntimeError("Expected CUDA FP32")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(ROUNDS):
            for row in rows:
                buf = encoded(row)
                if mode == "forward":
                    tensor = predictor.preprocess([decode(buf)])
                    if tuple(tensor.shape) != (1, 3, size, size):
                        raise ValueError("Unexpected input shape")
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                if mode == "forward":
                    predictor.inference(tensor)
                else:
                    pipeline(buf)
                torch.cuda.synchronize()
                samples.append((time.perf_counter_ns() - start) / 1e6)
                if mode == "forward":
                    del tensor
    return dict(
        mode=mode,
        resolution=size,
        manifest=MANIFEST_SHA,
        weights=expected_sha,
        gpu=torch.cuda.get_device_name(0),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        ultralytics=ultralytics.__version__,
        opencv=cv2.__version__,
        warmup=WARMUP,
        rounds=ROUNDS,
        batch=1,
        precision="FP32",
        samples_ms=samples,
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
        process_peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        **summarize(samples),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("resolution", type=int, choices=[640, 960])
    parser.add_argument("mode", choices=["forward", "pipeline"])
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    record = benchmark(args.dataset, args.weights, args.resolution, args.mode)
    with args.output.open("x") as f:
        json.dump(record, f, allow_nan=False)
    print({k: v for k, v in record.items() if k != "samples_ms"})
