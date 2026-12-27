"""Capture validation predictions or synchronized latency with the SAHI adapter."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from scripts.error_review import CUTOFF
from scripts.pilot import checked
from scripts.prepare_ppe import NAMES
from scripts.resolution_benchmark import ROUNDS, WARMUP, summarize
from scripts.selection import SMALL_SHA, select
from scripts.torso_roi import POLICY, refine
from scripts.validation_predictions import PILOT_SHA
from scripts.verify_ppe import MANIFEST_SHA

TILE = 640
FULL = 960
OVERLAP = 0.2
BATCH = 8
MERGE = dict(
    postprocess_type="NMS",
    postprocess_match_metric="IOS",
    postprocess_match_threshold=0.5,
    postprocess_class_agnostic=False,
)


def serialize(predictions):
    return [
        [int(p.category.id), float(p.score.value), *map(float, p.bbox.to_xyxy())]
        for p in predictions
    ]


def run(root, weights, mode, *, tuned=False, limits=None, review=None, save_artifacts=None):
    import resource

    import cv2
    import sahi
    import torch
    import ultralytics
    from sahi.models.ultralytics import UltralyticsDetectionModel
    from sahi.predict import get_prediction, get_sliced_prediction
    from sahi.slicing import get_slice_bboxes

    digest = SMALL_SHA if tuned else PILOT_SHA
    checked(weights, digest)
    rows = [
        r
        for r in map(json.loads, checked(root / "manifest.jsonl", MANIFEST_SHA).splitlines())
        if r["split"] == "val"
    ]
    if not torch.cuda.is_available() or len(rows) != 204:
        raise RuntimeError("Expected the frozen validation set and CUDA")
    cv2.setNumThreads(1)
    capture = mode == "quality"
    if (limits is not None) != (tuned and not capture):
        raise ValueError("Only tuned timing runs require calibrated limits")

    class AuditModel(UltralyticsDetectionModel):
        def convert_original_predictions(self, *args, **kwargs):
            super().convert_original_predictions(*args, **kwargs)
            if tuned and not capture and mode == "sliced":
                self.latest = self.object_prediction_list_per_image[-1]
            if capture:
                for group in self.object_prediction_list_per_image:
                    self.groups.append(serialize(p.get_shifted_object_prediction() for p in group))

    model = AuditModel(
        model_path=str(weights),
        device="cuda:0",
        half=False,
        confidence_threshold=0.05 if tuned else (0.001 if capture else CUTOFF),
        image_size=FULL if mode in ("whole", "roi") else TILE,
    )
    if model.model.names != dict(enumerate(NAMES)):
        raise ValueError("Unexpected checkpoint classes")
    # Keep crop predictor setup independent from the full-frame adapter.
    if mode == "roi":
        crop_model = ultralytics.YOLO(str(weights))
    slicing = dict(
        slice_height=TILE,
        slice_width=TILE,
        overlap_height_ratio=OVERLAP,
        overlap_width_ratio=OVERLAP,
        auto_slice_resolution=False,
    )

    def encoded(row):
        data = checked(root / "images/val" / row["file"], row["image_sha256"])
        return np.frombuffer(data, dtype=np.uint8)

    def infer(buf):
        rgb = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        if mode in ("whole", "roi"):
            result = get_prediction(rgb, model, verbose=0)
        else:
            model.groups = []
            result = get_sliced_prediction(
                rgb,
                model,
                **slicing,
                **MERGE,
                standard_pred_image_size=FULL,
                perform_standard_pred=True,
                force_postprocess_type=True,
                verbose=0,
                batch_size=BATCH,
            )
        boxes = serialize(result.object_prediction_list)
        if limits is None:
            return boxes
        if mode == "roi":
            return refine(crop_model, rgb, select(boxes, limits), limits)
        if mode == "whole":
            accepted = select(boxes, limits)
            return review(rgb, accepted) if review else accepted
        return select(serialize(model.latest), limits, boxes, max(rgb.shape[:2]))

    record = dict(
        weights=digest,
        manifest=MANIFEST_SHA,
        mode=mode,
        sahi=sahi.__version__,
        ultralytics=ultralytics.__version__,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),
        tile=TILE,
        full=FULL,
        batch=BATCH,
        overlap=OVERLAP,
        merge=MERGE,
        confidence=model.confidence_threshold,
    )
    if mode == "roi":
        record["roi"] = POLICY
    with torch.inference_mode():
        if capture:
            images = {}
            for i, row in enumerate(rows):
                predictions = infer(encoded(row))
                windows = get_slice_bboxes(row["height"], row["width"], **slicing)
                if len(model.groups) != len(windows) + 1:
                    raise RuntimeError("Expected tiles followed by one full-frame pass")
                raw = [
                    [j, *p] for j, group in enumerate(model.groups) for p in group if p[1] >= CUTOFF
                ]
                images[row["row_id"]] = dict(
                    windows=windows, raw=raw, whole=model.groups[-1], sliced=predictions
                )
                if (i + 1) % 25 == 0:
                    print(f"{i + 1}/{len(rows)} images", flush=True)
            record["images"] = images
        else:
            for row in rows[:WARMUP]:
                infer(encoded(row))
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            samples = []
            replay = {}
            for iteration in range(ROUNDS):
                for row in rows:
                    buf = encoded(row)
                    torch.cuda.synchronize()
                    start = time.perf_counter_ns()
                    boxes = infer(buf)
                    torch.cuda.synchronize()
                    samples.append((time.perf_counter_ns() - start) / 1e6)
                    if tuned and iteration == 0:
                        replay[row["row_id"]] = boxes
                        if save_artifacts is not None:
                            save_artifacts(row["row_id"])
                print(summarize(samples[-len(rows) :]), flush=True)
            record.update(samples_ms=samples, rounds=ROUNDS, warmup=WARMUP, **summarize(samples))
            if tuned:
                record.update(limits=limits, replay=replay)
    for detector in [model.model, crop_model] if mode == "roi" else [model.model]:
        predictor = detector.predictor
        if predictor is None or predictor.device.type != "cuda" or predictor.model.fp16:
            raise RuntimeError("Expected CUDA FP32")
    record.update(
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
        process_peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    )
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("mode", choices=["quality", "whole", "sliced", "roi"])
    parser.add_argument("--tuned", action="store_true")
    parser.add_argument("--policy", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    limits = None
    if args.mode == "roi" and not args.tuned:
        parser.error("ROI requires --tuned and --policy")
    if args.policy:
        policy = json.loads(args.policy.read_bytes())
        if policy["weights"] != SMALL_SHA or policy["manifest"] != MANIFEST_SHA:
            raise ValueError("Policy does not match the tuned run")
        limits = [policy["limits"][name] for name in NAMES]
    result = run(args.dataset, args.weights, args.mode, tuned=args.tuned, limits=limits)
    with args.output.open("x") as file:
        json.dump(result, file, allow_nan=False)
    print({k: v for k, v in result.items() if k not in ("images", "samples_ms", "replay")})
