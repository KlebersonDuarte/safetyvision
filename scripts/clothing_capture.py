"""Run one prediction pass on the reserved image list with no reference labels mounted."""

import argparse
import json
from pathlib import Path

import numpy as np

from safetyvision.association import POLICY, review_frame
from safetyvision.images import decode
from safetyvision.inference import CATALOG, LABELS, PPE, SIZE
from scripts.clothing_sample import COUNT_NEW, USED
from scripts.people_benchmark import GENERAL_SHA, combine, network
from scripts.pilot import checked
from scripts.selection import SMALL_SHA
from scripts.torso_crops import CONFIG, predict, targets

FRAMES = "46231b2db540f72ee0f6785a70bb4edd06cd40080a9d471328565ff4a3647d62"
REFERENCE = "9a923f8282bf35e13a86d2b2b9ff651ff945088335e7f0a6d2843ebe2b92c1ed"
READINGS = "62ece043b88079dbd4ebaae9319f4337528b3a9a08488d8bbd3a7d03811f48f8"
PROFILE = dict(
    frames=FRAMES,
    reference=REFERENCE,
    readings=READINGS,
    tuned=SMALL_SHA,
    general=GENERAL_SHA,
    size=960,
    cutoff=0.25,
    policy="body-regions-v1",
    crop=CONFIG,
    source="f4673f7",
)


def frames(folder):
    rows = json.loads(checked(folder / "frames.json", FRAMES))
    if [r["row_id"] for r in rows] != list(range(USED + 1, USED + COUNT_NEW + 1)):
        raise ValueError("Incorrect frame list")
    return rows


def full_frame(image, detections):
    return dict(
        boxes=[[LABELS.index(d.label), d.score, *d.box] for d in detections],
        reviews=review_frame(image, detections, cutoff=PROFILE["cutoff"])["reviews"],
    )


def process(image, tuned, general, crop_model):
    bgr = np.asarray(image)[:, :, ::-1].copy()
    people = general(bgr)
    equipment = tuned(bgr)
    control = full_frame(image, equipment)
    split = full_frame(image, combine("split", equipment, people))
    regions = targets(split, *image.size)
    return dict(control=control, split=split, crops=predict(image, regions, crop_model))


def capture(folder, output):
    import cv2
    import torch
    import ultralytics

    if output.exists():
        raise FileExistsError(output)
    rows = frames(folder)
    if POLICY["version"] != PROFILE["policy"] or SIZE != PROFILE["size"]:
        raise ValueError("Changed configuration")
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    weights = Path(CATALOG[PPE][0])
    tuned = network(weights, SMALL_SHA, False)
    general = network(Path("weights/yolo26s.pt"), GENERAL_SHA, True)
    # Keep 640 px crop settings separate from the cached full-frame predictor.
    crop_model = ultralytics.YOLO(weights)
    results = {}
    for row in rows:
        idx = row["row_id"]
        raw = checked(folder / "images" / f"{idx}.jpg", row["sha"])
        image = decode(raw, "image/jpeg")[0]
        if image.size != (640, 640):
            raise ValueError("Unexpected frame geometry")
        results[idx] = process(image, tuned, general, crop_model)
    record = dict(
        profile=PROFILE,
        records=results,
        gpu=torch.cuda.get_device_name(0),
        torch=torch.__version__,
        ultralytics=ultralytics.__version__,
    )
    with output.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, allow_nan=False)
    print(len(results), "frames captured")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    capture(args.folder, args.output)
