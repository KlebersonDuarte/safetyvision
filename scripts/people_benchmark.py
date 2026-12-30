"""Compare same-size person detectors and two-network policies on development data."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from safetyvision.association import POLICY, Detection, coverage, review_frame
from safetyvision.images import decode
from safetyvision.inference import CATALOG, LABELS, PPE, SIZE
from safetyvision.pose import overlap
from scripts.fine_tune import CHECKPOINTS
from scripts.holdout import ROOT
from scripts.holdout_capture import measure
from scripts.people_sample import DEVELOPMENT_COUNT
from scripts.pilot import checked
from scripts.selection import SMALL_SHA
from scripts.verify_ppe import MANIFEST_SHA

DEV_SHA = "bd346009c01588196685cea012c3030b8233b5cdd102f792046f71a92d48e25d"
BLIND_SHA = "edabb713ffaf161ebf1c7aa5df921e9b0bee58113b7152161e74ca8d81f601c4"
MODES = ("tuned", "general", "split", "supplement")
GENERAL_SHA = CHECKPOINTS["yolo26s.pt"]
PROFILE = dict(
    tuned=SMALL_SHA,
    general=GENERAL_SHA,
    size=960,
    cutoff=0.25,
    policy="body-regions-v1",
    manifest=MANIFEST_SHA,
    development=DEV_SHA,
    readings=BLIND_SHA,
)


def datasets(folder):
    internal = [
        r
        for r in map(json.loads, checked(ROOT / "manifest.jsonl", MANIFEST_SHA).splitlines())
        if r["split"] == "val"
    ]
    dev = json.loads(checked(folder / "development.json", DEV_SHA))
    checked(folder / "blind.json", BLIND_SHA)
    if len(internal) != 204 or len(dev) != DEVELOPMENT_COUNT:
        raise ValueError("Unexpected development splits")
    return dict(construction=internal, chvg=dev)


def pixels(folder, row):
    if "member" in row:
        return checked(folder / "images" / f"{row['row_id']}.jpg", row["sha"])
    return checked(ROOT / "images/val" / row["file"], row["image_sha256"])


def combine(mode, tuned, general):
    if mode == "tuned":
        return tuned
    if mode == "general":
        return general
    if mode == "split":
        return general + [d for d in tuned if d.label != "person"]
    if mode != "supplement":
        raise ValueError("Unknown policy")
    people = [d.box for d in tuned if d.label == "person"]
    merged = tuned.copy()
    for candidate in sorted(general, key=lambda d: -d.score):
        box = candidate.box
        if any(
            overlap(box, b) >= 0.50 or max(coverage(box, b), coverage(b, box)) >= 0.80
            for b in people
        ):
            continue
        merged.append(candidate)
        people.append(box)
    return merged


def network(path, digest, person_only):
    from ultralytics import YOLO

    checked(path, digest)
    model = YOLO(path)
    expected = {0: "person"} if person_only else dict(enumerate(LABELS))
    if model.task != "detect" or any(model.names.get(k) != name for k, name in expected.items()):
        raise ValueError("Unexpected label map")

    def predict(bgr):
        (result,) = model.predict(
            [bgr],
            imgsz=SIZE,
            device="cuda:0",
            conf=0.0,
            classes=[0] if person_only else None,
            save=False,
            verbose=False,
        )
        if model.predictor.device.type != "cuda":
            raise RuntimeError("Expected CUDA")
        return [
            Detection(LABELS[int(k)], score, (left, t, r, b))
            for left, t, r, b, score, k in result.boxes.data.cpu().tolist()
            if score >= PROFILE["cutoff"]
        ]

    return predict


def infer(bgr, mode, tuned, general):
    people = general(bgr) if mode != "tuned" else []
    ppe = tuned(bgr) if mode != "general" else []
    return combine(mode, ppe, people)


def process(raw, mode, tuned, general):
    import torch

    image = decode(raw, "image/jpeg")[0]
    start = time.perf_counter()
    bgr = np.asarray(image)[:, :, ::-1].copy()
    det = infer(bgr, mode, tuned, general)
    torch.cuda.synchronize()
    detector_ms = (time.perf_counter() - start) * 1000
    reviews = review_frame(
        image,
        det,
        cutoff=PROFILE["cutoff"],
        capability="people_only" if mode == "general" else "ppe",
    )["reviews"]
    return dict(
        boxes=[[LABELS.index(d.label), d.score, *d.box] for d in det],
        reviews=reviews,
        detector_ms=detector_ms,
    )


def rotating_order(i):
    start = i % len(MODES)
    return MODES[start:] + MODES[:start]


def timing_rows(rows):
    if len(rows) < 24:
        raise ValueError("Expected at least 24 frames")
    return [rows[i] for i in np.linspace(0, len(rows) - 1, 24, dtype=int)]


def paired(folder, groups, tuned, general, record):
    """Counterbalance order. Both networks remain loaded. Use separate runs for memory."""
    import torch

    output = folder / "paired.json"
    if output.exists():
        raise FileExistsError(output)
    result = {}
    for key, rows in groups.items():
        samples = {m: [] for m in MODES}
        # Uniformly spaced in manifest order, independent of predictions.
        selected = timing_rows(rows)
        data = [pixels(folder, row) for row in selected]
        for image in data[:3]:
            for m in MODES:
                process(image, m, tuned, general)
        for i, raw in enumerate(data):
            for mode in rotating_order(i):
                torch.cuda.synchronize()
                start = time.perf_counter()
                frame = process(raw, mode, tuned, general)
                torch.cuda.synchronize()
                elapsed = (time.perf_counter() - start) * 1000
                samples[mode].append(
                    dict(row=selected[i]["row_id"], ms=elapsed, boxes=frame["boxes"])
                )
        result[key] = samples
        print(key, "paired", len(data), flush=True)
    with output.open("x", encoding="utf-8") as f:
        record["groups"] = result
        json.dump(record, f, allow_nan=False)


def benchmark(folder, mode):
    import cv2
    import torch
    import ultralytics

    output = folder / f"{mode}.json"
    if output.exists():
        raise FileExistsError(output)
    if (
        SIZE != PROFILE["size"]
        or POLICY["version"] != PROFILE["policy"]
        or not torch.cuda.is_available()
    ):
        raise ValueError("Unexpected runtime")
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    groups = datasets(folder)
    tuned = network(Path(CATALOG[PPE][0]), SMALL_SHA, False) if mode != "general" else None
    general = network(Path("weights/yolo26s.pt"), GENERAL_SHA, True) if mode != "tuned" else None
    record = dict(
        profile=PROFILE,
        mode=mode,
        gpu=torch.cuda.get_device_name(0),
        torch=torch.__version__,
        ultralytics=ultralytics.__version__,
        groups={},
    )

    if mode == "paired":
        paired(folder, groups, tuned, general, record)
        return

    for key, rows in groups.items():
        predictions, timing = measure(
            rows, lambda raw: process(raw, mode, tuned, general), lambda r: pixels(folder, r)
        )
        record["groups"][key] = dict(records=predictions, timing=timing)
        print(mode, key, len(predictions), round(timing["fps"], 2), flush=True)
    with output.open("x", encoding="utf8") as stream:
        json.dump(record, stream, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("mode", choices=(*MODES, "paired"))
    args = parser.parse_args()
    benchmark(args.folder, args.mode)
