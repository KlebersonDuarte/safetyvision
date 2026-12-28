"""Run the frozen selective pipeline once per frame and record an offline timing trace."""

import argparse
import json
import time
from pathlib import Path

from safetyvision import association, temporal
from scripts.error_review import CUTOFF
from scripts.pilot import checked
from scripts.prepare_ppe import NAMES
from scripts.resolution_benchmark import summarize
from scripts.segmentation_benchmark import SEG_SHA, as_detections, reviewer
from scripts.selection import SMALL_SHA
from scripts.sliced_inference import FULL
from scripts.video_clips import SHOTS, decode, digest


def observe(detector, review, image, trackers, us):
    result = detector.predict(
        image.to_ndarray(format="bgr24"), device="cuda:0", conf=0.05, imgsz=FULL, verbose=False
    )[0]
    boxes = [
        [int(c), score, x, y, r, b]
        for x, y, r, b, score, c in result.boxes.data.cpu().tolist()
        if score >= CUTOFF
    ]
    frame = review(image.to_ndarray(format="rgb24"), boxes)["frame"]
    detections = as_detections(boxes)
    baseline, rows = [tracker.update(us, detections, frame) for tracker in trackers]
    for row, original, raw in zip(rows, baseline, frame["reviews"], strict=True):
        if row["signals"] != original["signals"]:
            raise RuntimeError("Resuming a track changed the evidence")
        row["adjacent"] = original["track"]
        row["box"] = boxes[row["person_detection_id"]][2:]
        for item in association.ITEMS:
            row["signals"][item].update(state=raw[item]["state"], reason=raw[item]["reason_code"])
    return dict(us=us, reasons=frame["routing"]["reasons"], people=rows, counts=frame["counts"])


def run(root, weights, masks, output):
    import torch
    from ultralytics import YOLO

    checked(weights, SMALL_SHA)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    detector = YOLO(str(weights))
    if detector.names != dict(enumerate(NAMES)) or detector.task != "detect":
        raise ValueError("Unexpected detector")
    review, _, segmenter = reviewer("selective", masks)
    output.mkdir()
    stats = dict(
        gpu=torch.cuda.get_device_name(),
        weights=SMALL_SHA,
        segment=SEG_SHA,
        temporal=temporal.POLICY,
        size=FULL,
        cutoff=CUTOFF,
        clips={},
    )
    with torch.inference_mode():
        for index, (us, image) in enumerate(decode(root / "pair.mp4", SHOTS["pair"][2])):
            if index == 10:
                break
            if index == 0:
                segmenter.predict(
                    image.to_ndarray(format="bgr24"),
                    device="cuda:0",
                    conf=CUTOFF,
                    classes=[0],
                    imgsz=FULL,
                    retina_masks=True,
                    verbose=False,
                )
            observe(detector, review, image, trackers(), us)
        for model in (detector, segmenter):
            if model.predictor.device.type != "cuda" or model.predictor.model.fp16:
                raise RuntimeError("Expected CUDA FP32")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        samples = []
        for name, (_, _, count) in SHOTS.items():
            pair = trackers()
            clip = root / f"{name}.mp4"
            with (output / f"{name}.jsonl").open("x") as file:
                start = time.perf_counter()
                for index, (us, image) in enumerate(decode(clip, count)):
                    frame = observe(detector, review, image, pair, us)
                    torch.cuda.synchronize()
                    frame["ms"] = (time.perf_counter() - start) * 1000
                    frame["index"] = index
                    samples.append(frame["ms"])
                    print(json.dumps(frame, allow_nan=False), file=file)
                    start = time.perf_counter()
            stats["clips"][name] = dict(
                sha256=digest(clip), frames=count, **summarize(samples[-count:])
            )
            print(name, count, stats["clips"][name]["fps"])
    stats.update(
        **summarize(samples),
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
    )
    with (output / "timing.json").open("x") as file:
        json.dump(stats, file, indent=2, allow_nan=False)
    print(stats)


def trackers():
    return temporal.ShotTracker(), temporal.ShotTracker(resume=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "weights", "segment", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    run(args.root, args.weights, args.segment, args.output)
