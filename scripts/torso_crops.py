"""Capture selective upper-body predictions on frozen development frames only."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from safetyvision.images import decode
from safetyvision.inference import CATALOG, LABELS, PPE
from scripts.people_benchmark import PROFILE, datasets, pixels
from scripts.people_report import CAPTURES, CLOTHING, checked, timing

ARMS = ("tuned", "split")
SIZE = 640
MARGIN = 0.20
ABSENT = "potentially_missing"
SOURCE = Path("runs/people-01")
EXTRA_SHA = "9aba978aba695079d8c2b60b96b9d562d94dd52914c40f3f91ba65eebfe4b38a"
CONFIG = dict(
    size=SIZE,
    margin=MARGIN,
    model=PROFILE["tuned"],
    cutoff=PROFILE["cutoff"],
    sources={arm: CAPTURES[arm] for arm in ARMS},
    extra=EXTRA_SHA,
)


def original(arm):
    raw = json.loads(checked(SOURCE / f"{arm}.json", CONFIG["sources"][arm]))
    if raw["profile"] != PROFILE or raw["mode"] != arm:
        raise ValueError("Unexpected source capture")
    return raw["groups"]


def targets(frame, width, height):
    regions = {}
    for person in frame["reviews"]:
        item = person[CLOTHING]
        if item["state"] not in (ABSENT, "not_detected"):
            continue
        if item["signal"] not in ("screen_passed", "no_cue"):
            continue
        x, y, r, b = item["region"]
        if not (0 <= x < r <= width and 0 <= y < b <= height):
            raise ValueError("Invalid torso")
        dx, dy = (r - x) * MARGIN, (b - y) * MARGIN
        regions[str(person["person_detection_id"])] = [
            max(0, round(x - dx)),
            max(0, round(y - dy)),
            min(width, round(r + dx)),
            min(height, round(b + dy)),
        ]
    return regions


def predict(image, regions, model):
    if not regions:
        return {}
    crops = [np.asarray(image.crop(rect))[:, :, ::-1].copy() for rect in regions.values()]
    results = model.predict(
        crops,
        imgsz=SIZE,
        conf=CONFIG["cutoff"],
        classes=[2, 4],
        device="cuda:0",
        verbose=False,
        save=False,
        rect=False,
    )
    if model.predictor.device.type != "cuda":
        raise RuntimeError("CUDA required")
    return {
        pid: dict(rect=rect, boxes=res.boxes.data.cpu().tolist())
        for (pid, rect), res in zip(regions.items(), results, strict=True)
    }


def capture(folder):
    import cv2
    import torch
    import ultralytics

    path = folder / "crops.json"
    if path.exists():
        raise FileExistsError(path)
    checked(folder / "more.json", EXTRA_SHA)
    groups = datasets(SOURCE)
    sources = {arm: original(arm) for arm in ARMS}
    weights = Path(CATALOG[PPE][0])
    checked(weights, CONFIG["model"])
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = ultralytics.YOLO(weights)
    if model.task != "detect" or model.names != dict(enumerate(LABELS)):
        raise ValueError("Unexpected weights")
    report = dict(
        config=CONFIG,
        gpu=torch.cuda.get_device_name(0),
        torch=torch.__version__,
        ultralytics=ultralytics.__version__,
        groups={},
    )
    for key, rows in groups.items():
        records = {arm: {} for arm in ARMS}
        warmed = False
        for i, row in enumerate(rows):
            idx = str(row["row_id"])
            image = decode(pixels(SOURCE, row), "image/jpeg")[0]
            for arm in ARMS if i % 2 == 0 else ARMS[::-1]:
                frame = sources[arm][key]["records"][idx]
                regions = targets(frame, *image.size)
                if regions and not warmed:
                    for _ in range(5):
                        predict(image, regions, model)
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    warmed = True
                torch.cuda.synchronize()
                start = time.perf_counter()
                crops = predict(image, regions, model)
                torch.cuda.synchronize()
                records[arm][idx] = dict(crops=crops, ms=1000 * (time.perf_counter() - start))
        report["groups"][key] = dict(
            records=records, peak_mib=torch.cuda.max_memory_allocated() / 2**20
        )
        for arm, frames in records.items():
            times = [f["ms"] for f in frames.values() if f["crops"]]
            print(key, arm, len(times), timing(times), flush=True)
    with path.open("x", encoding="utf-8") as file:
        json.dump(report, file, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    capture(parser.parse_args().folder)
