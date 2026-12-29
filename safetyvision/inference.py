"""Offline, single-model runtime selector and image review pipeline."""

import hashlib
import math
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np

from safetyvision import association
from safetyvision.images import MAX_BYTES, MAX_PIXELS, Problem, decode

LABELS = ("person", "helmet", "vest", "no_helmet", "no_vest")
SIZE = 960
CATALOG = {
    "yolo26s-ppe": (
        "runs/tuning-02/pair/yolo26s/fit/weights/best.pt",
        "a603ef53c398f669059caaee87c6bc902fc09e2252477de5837e139baeb4311c",
        "ppe",
    ),
    "yolo26n-ppe": (
        "runs/tuning-02/pair/yolo26n/fit/weights/best.pt",
        "afba5872472b4fb04f1b3f9c461563b498f91476e290e97280a2f30e79d48974",
        "ppe",
    ),
    "yolo26n-coco": (
        "weights/yolo26n.pt",
        "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef",
        "person_only",
    ),
}


PPE = "yolo26s-ppe"
ONNX_PATH = "runs/onnx-02/ppe.onnx"
ONNX_DIGEST = "a87690e7119e345d39bc63a81a7d4b1c1fd3c440acb63d424b18415c19b8c0fd"


def provider(config):
    if config["runtime"] == "onnx":
        return "CUDAExecutionProvider" if config["device"] == "cuda" else "CPUExecutionProvider"
    return config["device"]


def settings(options, ready):
    selection = dict(ready["defaults"], **options)
    try:
        score = float(selection["confidence_min"])
    except (ValueError, TypeError):
        score = math.nan
    if not 0 <= score <= 1 or selection["device"] not in ("cpu", "cuda"):
        raise Problem(422, "invalid_settings", "Check the confidence, runtime and device.")
    model = next((m for m in ready["models"] if m["model_id"] == selection["model_id"]), None)
    if not model:
        raise Problem(422, "invalid_settings", "Select a model from the local catalog.")
    if selection["runtime"] not in model["supported_runtimes"]:
        raise Problem(422, "invalid_settings", "Select a runtime supported by this model.")
    if not model["available"]:
        raise Problem(503, "model_unavailable", model["reason"])
    runtime = selection["runtime"]
    digest = model["runtime_digests"][runtime]
    model = dict(model, artifact_digest=digest, version=digest[:12])
    if selection["device"] not in model["runtime_devices"][runtime]:
        raise Problem(
            503, "device_unavailable", "This device is unavailable. Select a listed device."
        )
    selection.update(
        confidence_min=score,
        revision=1,
        policy_version=association.POLICY["version"],
        preprocessing_version="exif-rgb-960-v1",
    )
    return model, selection


class Engine:
    def __init__(self, root=Path(".")):
        self.root = root
        self.loaded = None
        self.model = None
        self.failed = None
        self.checked = {}
        self.devices = []
        self.onnx_devices = []
        self.gpu = None
        self.version = None

    def start(self):
        os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
        try:
            import torch
            from ultralytics import YOLO

            self.factory = YOLO
            self.version = str(torch.__version__)
            self.devices = ["cpu"]
            if torch.cuda.is_available():
                self.gpu = torch.cuda.get_device_name(0)
                self.devices.insert(0, "cuda")
        except (ImportError, RuntimeError, OSError):
            return

        try:
            import onnxruntime as ort

            providers = ort.get_available_providers()
            self.onnx_devices = [
                device
                for device in self.devices
                if provider(dict(runtime="onnx", device=device)) in providers
            ]
        except (ImportError, RuntimeError, OSError):
            self.onnx_devices = []

    def valid(self, key):
        relative, digest, _ = CATALOG[key]
        return self._verified(relative, digest)

    def _verified(self, relative, digest):
        key = (relative, digest)
        path = self.root / relative
        try:
            stat = path.stat()
            stamp = (stat.st_size, stat.st_mtime_ns, stat.st_ino)
            if self.checked.get(key) != stamp:
                with path.open("rb") as file:
                    if hashlib.file_digest(file, "sha256").hexdigest() != digest:
                        return False
                self.checked[key] = stamp
            return True
        except OSError:
            return False

    def ready(self, busy):
        models = []
        loaded, failed = self.loaded, self.failed
        for key, (_, digest, capability) in CATALOG.items():
            available = bool(self.devices) and self.valid(key)
            reason = "Local weights are missing or do not match the verified model."
            if not self.devices:
                reason = "PyTorch is unavailable. Start the local inference container."
            devices = {"pytorch": self.devices if available else []}
            digests = {"pytorch": digest}
            if (
                key == PPE
                and available
                and self.onnx_devices
                and self._verified(ONNX_PATH, ONNX_DIGEST)
            ):
                devices["onnx"] = self.onnx_devices
                digests["onnx"] = ONNX_DIGEST
            models.append(
                dict(
                    model_id=key,
                    version=digest[:12],
                    artifact_digest=digest,
                    class_map_version="ppe-v1" if capability == "ppe" else "coco-person-v1",
                    capability=capability,
                    available=available,
                    reason=None if available else reason,
                    devices=self.devices if available else [],
                    supported_runtimes=list(devices),
                    runtime_devices=devices,
                    runtime_digests=digests,
                    loaded_runtime=loaded[2] if loaded and loaded[0] == key else None,
                    failed_runtime=failed[2] if failed and failed[0] == key else None,
                    loaded_device=loaded[1] if loaded and loaded[0] == key else None,
                    failed_device=failed[1] if failed and failed[0] == key else None,
                    input_size=[SIZE, SIZE],
                )
            )
        default = next((m for m in models if m["available"]), models[0])
        return dict(
            ready=default["available"],
            models=models,
            gpu=self.gpu,
            defaults=dict(
                model_id=default["model_id"],
                device=self.devices[0] if self.devices else "cpu",
                runtime="pytorch",
                confidence_min=0.25,
            ),
            limits=dict(
                max_bytes=MAX_BYTES,
                max_pixels=MAX_PIXELS,
                video_max_bytes=100 * 1024**2,
                video_max_seconds=60,
                video_max_fps=30,
                video_long_edge=1920,
                video_short_edge=1080,
            ),
            busy_mode="image" if busy else None,
            max_live_sources=0,
            available_live_slots=0,
            providers=self.devices,
            torch_version=self.version,
        )

    def load_onnx(self, device):
        from safetyvision.onnx_detector import OnnxDetector

        data = (self.root / ONNX_PATH).read_bytes()
        if hashlib.sha256(data).hexdigest() != ONNX_DIGEST:
            raise ValueError("Invalid ONNX artifact")
        return OnnxDetector(data, device)

    def predict(self, image, config):
        return self.predict_many([image], [config])[0]

    def predict_many(self, images, configs):
        config = configs[0]
        key, device = config["model_id"], config["device"]
        runtime = config["runtime"]
        identity = (key, device, runtime)
        baseline = CATALOG[key][2] == "person_only"
        try:
            if len(images) != len(configs) or any(
                (c["model_id"], c["device"], c["runtime"]) != identity for c in configs
            ):
                raise ValueError("Incompatible batch")
            if self.loaded != identity:
                self.loaded = self.model = None
                if not self.valid(key):
                    raise ValueError("Invalid artifact")
                if runtime == "onnx" and key == PPE and device in self.onnx_devices:
                    self.model = self.load_onnx(device)
                elif runtime == "pytorch":
                    model = self.factory(str(self.root / CATALOG[key][0]))
                    expected = {0: "person"} if baseline else dict(enumerate(LABELS))
                    if model.task != "detect" or any(
                        model.names.get(i) != v for i, v in expected.items()
                    ):
                        raise ValueError("Unexpected model")
                    self.model = model
                else:
                    raise ValueError("Unexpected runtime")
            if runtime == "onnx":
                detections = self.model.predict_many(images, configs)
            else:
                results = self.model.predict(
                    [np.asarray(image)[:, :, ::-1].copy() for image in images],
                    imgsz=SIZE,
                    conf=0.0,
                    classes=[0] if baseline else None,
                    device="cuda:0" if device == "cuda" else "cpu",
                    save=False,
                    verbose=False,
                )
                if self.model.predictor.device.type != device:
                    raise ValueError("Unexpected provider")
                detections = [
                    [
                        association.Detection(LABELS[int(c)], score, (x, y, r, b))
                        for x, y, r, b, score, c in result.boxes.data.cpu().tolist()
                        if score >= applied["confidence_min"]
                    ]
                    for result, applied in zip(results, configs, strict=True)
                ]
            self.loaded = identity
            self.failed = None
            return detections
        except Exception:
            self.failed = identity
            self.loaded = self.model = None
            raise Problem(
                500, "inference_failed", "The model could not run. Retry or change device."
            ) from None
        finally:
            # Ultralytics caches the last image and result on the reusable predictor.
            if runtime == "pytorch" and self.model is not None and self.model.predictor is not None:
                predictor = self.model.predictor
                predictor.dataset = predictor.batch = predictor.results = predictor.plotted_img = (
                    None
                )


def analyze(engine, data, mime, options):
    start = time.perf_counter()
    started = datetime.now(UTC)
    model, config = settings(options, engine.ready(True))
    image, kind = decode(data, mime)
    uid = uuid4().hex
    frame = review(engine, image, model, config, uid, start)
    return dict(
        run_id=uid,
        mode="image",
        status="completed",
        started_at=started,
        finished_at=datetime.now(UTC),
        config=config,
        model_version=model["version"],
        artifact_digest=model["artifact_digest"],
        class_map_version=model["class_map_version"],
        provider=provider(config),
        media=dict(
            kind="image", format=kind, display_width_px=image.width, display_height_px=image.height
        ),
        frame=frame,
    )


def review(engine, image, model, config, uid, start, index=0, timestamp=0, tracker=None):
    prepared = time.perf_counter()
    detections = engine.predict(image, config)
    return assessment(
        image,
        detections,
        model,
        config,
        uid,
        start,
        prepared,
        time.perf_counter(),
        index,
        timestamp,
        tracker,
    )


def assessment(
    image, detections, model, config, uid, start, prepared, inferred, index, timestamp, tracker=None
):
    result = association.review_frame(
        image,
        detections,
        cutoff=config["confidence_min"],
        capability="ppe" if model["capability"] == "ppe" else "people_only",
    )
    frame = dict(
        run_id=uid,
        frame_index=index,
        presentation_us=timestamp,
        config_revision=config["revision"],
        width_px=image.width,
        height_px=image.height,
        capability=model["capability"],
        people_count=result["people_count"],
        reviews=result["reviews"],
        counts=result["counts"],
        detections=[
            dict(detection_id=i, label=d.label, score=d.score, box=d.box)
            for i, d in enumerate(detections)
        ],
        unassigned_ids=result.get("unassigned_ids", []),
    )
    if tracker is not None:
        if frame["reviews"] is None:
            boxes = {i: d.box for i, d in enumerate(detections) if d.label == "person"}
            frame["tracks"] = tracker.link(timestamp, boxes)
        else:
            frame["tracks"] = tracker.update(timestamp, detections, frame)
    end = time.perf_counter()
    frame["timings"] = dict(
        preprocess_ms=(prepared - start) * 1000,
        inference_ms=(inferred - prepared) * 1000,
        postprocess_ms=(end - inferred) * 1000,
        total_ms=(end - start) * 1000,
    )
    return frame
