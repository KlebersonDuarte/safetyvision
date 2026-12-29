"""Paired offline comparison of the pinned detector and its local FP32 export."""

import argparse
import json
import time
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from safetyvision.association import ITEMS, review_frame
from safetyvision.inference import LABELS, Engine
from safetyvision.onnx_detector import OnnxDetector
from scripts.error_review import analyze, read_frames
from scripts.onnx_export import DIGEST, MODEL
from scripts.pilot import checked
from scripts.sliced_metrics import average_precision
from scripts.verify_ppe import MANIFEST_SHA

ROOT = Path("datasets/construction-ppe/ppe-v1")
CUTOFF = 0.25


class OnnxEngine(Engine):
    """Isolated benchmark adapter. The application catalog stays unchanged."""

    def __init__(self, folder, device):
        super().__init__()
        self.folder = folder
        self.device = device
        self.provider = {"cuda": "CUDAExecutionProvider", "cpu": "CPUExecutionProvider"}[device]
        self.detector = None

    def start(self):
        super().start()
        import onnxruntime as ort

        if self.device not in self.devices or self.provider not in ort.get_available_providers():
            raise RuntimeError("Requested provider unavailable")
        meta = json.loads((self.folder / "export.json").read_bytes())
        if meta["source"] != DIGEST or meta["labels"] != list(LABELS) or not self.valid(MODEL):
            raise ValueError("Unexpected export")
        self.digest = meta["sha256"]
        self.detector = OnnxDetector(checked(self.folder / "ppe.onnx", self.digest), self.device)
        self.runtime_version = ort.__version__

    def ready(self, busy):
        status = super().ready(busy)
        model = next(m for m in status["models"] if m["model_id"] == MODEL)
        model.update(
            supported_runtimes=["onnx"],
            runtime_devices={"onnx": [self.device]},
            runtime_digests={"onnx": self.digest},
            devices=[self.device],
            version=self.digest[:12],
            artifact_digest=self.digest,
        )
        status.update(models=[model], providers=[self.provider])
        status["defaults"].update(runtime="onnx", device=self.device, model_id=MODEL)
        return status

    def predict_many(self, images, configs):
        return self.detector.predict_many(images, configs)


def frame_record(image, detections):
    reviews = review_frame(image, detections, cutoff=CUTOFF)["reviews"]
    states = {
        str(row["person_detection_id"]): [row[key]["state"] for key in ITEMS] for row in reviews
    }
    boxes = [[LABELS.index(d.label), d.score, *d.box] for d in detections]
    return dict(boxes=boxes, states=states)


def run(folder, runtime, device):
    import cv2
    import psutil
    import torch

    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    config = dict(model_id=MODEL, runtime=runtime, device=device, confidence_min=0.001)
    path = folder / f"{runtime}-{device}.json"
    if path.exists():
        raise FileExistsError(path)
    engine = OnnxEngine(folder, device) if runtime == "onnx" else Engine()
    engine.start()
    if device not in engine.devices or not engine.valid(MODEL):
        raise ValueError("Device or weights unavailable")
    rows = [
        r
        for r in map(json.loads, checked(ROOT / "manifest.jsonl", MANIFEST_SHA).splitlines())
        if r["split"] == "val"
    ]
    if len(rows) != 204:
        raise ValueError("Incomplete validation set")
    records = {}
    times = []
    rss = []
    process = psutil.Process()
    for i, row in enumerate(rows):
        data = checked(ROOT / "images/val" / row["file"], row["image_sha256"])
        with Image.open(BytesIO(data)) as original:
            image = original.convert("RGB")
        if image.size != (row["width"], row["height"]):
            raise ValueError("Unexpected dimensions")
        if not i:
            for _ in range(5):
                engine.predict(image, config)
        start = time.perf_counter()
        detections = engine.predict(image, config)
        times.append((time.perf_counter() - start) * 1000)
        records[str(row["row_id"])] = frame_record(image, detections)
        rss.append(process.memory_info().rss)
        if i % 50 == 0:
            print(runtime, device, i + 1, times[-1], flush=True)
    cached = dict(
        weights=DIGEST,
        manifest=MANIFEST_SHA,
        images={k: {"full": v["boxes"]} for k, v in records.items()},
    )
    ap = average_precision(ROOT, cached, "full", expected_sha=DIGEST)
    high = {k: [b for b in v["boxes"] if b[1] >= CUTOFF] for k, v in records.items()}
    frames = read_frames(
        ROOT, dict(weights=DIGEST, manifest=MANIFEST_SHA, predictions=high), expected_sha=DIGEST
    )
    counts = analyze(frames, CUTOFF)["counts"]
    tp = counts["tp"]
    summary = dict(
        runtime=runtime,
        device=device,
        source=DIGEST,
        manifest=MANIFEST_SHA,
        provider=getattr(engine, "provider", device),
        version=getattr(engine, "runtime_version", engine.version),
        artifact=getattr(engine, "digest", DIGEST),
        counts=counts,
        precision=tp / (tp + counts["fp"]),
        recall=tp / (tp + counts["fn"]),
        fps=1000 / np.mean(times),
        p50=np.median(times),
        p95=np.percentile(times, 95),
        rss_mib=max(rss) / 2**20,
        **ap,
    )
    path.write_text(json.dumps(dict(summary=summary, records=records, ms=times), allow_nan=False))
    print({k: v for k, v in summary.items() if k != "classes"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("runtime", choices=["pytorch", "onnx"])
    parser.add_argument("device", choices=["cuda", "cpu"])
    args = parser.parse_args()
    run(args.folder, args.runtime, args.device)
