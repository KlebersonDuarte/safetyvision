"""Capture frozen PyTorch predictions and synchronized local timings, one model per process."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from safetyvision.association import POLICY
from safetyvision.images import decode
from safetyvision.inference import CATALOG, LABELS, SIZE, Engine, analyze
from scripts.holdout import ROOT, load, reviews
from scripts.pilot import checked
from scripts.prepare_ppe import NAMES
from scripts.sliced_metrics import ranked_metrics
from scripts.verify_ppe import MANIFEST_SHA


def measure(rows, run, prepare):
    import psutil
    import torch

    process = psutil.Process()
    samples, memory, outputs = [], [], {}
    for row in rows[:10]:
        run(prepare(row))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for row in rows:
        data = prepare(row)
        torch.cuda.synchronize()
        start = time.perf_counter()
        value = run(data)
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1000)
        memory.append(process.memory_info().rss)
        outputs[row["row_id"]] = value
    return outputs, dict(
        p50_ms=float(np.median(samples)),
        p95_ms=float(np.percentile(samples, 95)),
        fps=1000 / float(np.mean(samples)),
        rss_mib=max(memory) / 2**20,
        allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        ms=samples,
    )


def capture(folder, key):
    import cv2
    import torch
    import ultralytics

    path = folder / f"{key}.json"
    if path.exists():
        raise FileExistsError(path)
    rows, refs = load()
    reviews(folder, rows, refs)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    engine = Engine()
    engine.start()
    if (SIZE, POLICY["version"], engine.gpu) != (960, "body-regions-v1", "NVIDIA GeForce RTX 3060"):
        raise ValueError("Unexpected inference profile")
    if "cuda" not in engine.devices or not engine.valid(key):
        raise ValueError("Missing pinned weights or GPU")
    config = dict(model_id=key, device="cuda", runtime="pytorch", confidence_min=0.25)
    ranked = dict(config, confidence_min=0.001)

    def data(row):
        return checked(ROOT / "images/test" / row["file"], row["image_sha256"])

    def detector(image):
        return engine.predict(image, ranked)

    def application(raw):
        result = analyze(engine, raw, "image/jpeg", config)
        if result["artifact_digest"] != CATALOG[key][1] or result["provider"] != "cuda":
            raise ValueError("Different artifact or provider")
        return result["frame"]

    low, core = measure(rows, detector, lambda row: decode(data(row), "image/jpeg")[0])
    frames, full = measure(rows, application, data)
    names = NAMES[:1] if CATALOG[key][2] == "person_only" else NAMES
    records, inputs = {}, []
    for row in rows:
        i = row["row_id"]
        boxes = [[LABELS.index(d.label), d.score, *d.box] for d in low[i]]
        frame = frames[i]
        actual = [[LABELS.index(d["label"]), d["score"], *d["box"]] for d in frame["detections"]]
        if actual != [b for b in boxes if b[1] >= 0.25]:
            raise ValueError(f"Detector and application disagree on row {i}")
        records[i] = dict(boxes=boxes, reviews=frame["reviews"], counts=frame["counts"])
        inputs.append((row, [b for b in refs[i] if b.category < len(names)], boxes))
    ap = ranked_metrics(inputs, names, 215 if len(names) == 1 else 633)
    result = dict(
        manifest=MANIFEST_SHA,
        model=key,
        weights=CATALOG[key][1],
        gpu=engine.gpu,
        torch=engine.version,
        ultralytics=ultralytics.__version__,
        config=config,
        size=SIZE,
        policy=POLICY["version"],
        provider="cuda",
        detector=core,
        application=full,
        records=records,
        ap=ap,
    )
    with path.open("x") as file:
        json.dump(result, file, allow_nan=False)
    print(key, len(records), "verified frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("model", choices=CATALOG)
    args = parser.parse_args()
    capture(args.folder, args.model)
