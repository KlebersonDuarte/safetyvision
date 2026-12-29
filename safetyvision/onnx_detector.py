"""Verified YOLO26s raw-head adapter shared by the application and offline lab."""

import numpy as np

from safetyvision.association import Detection
from safetyvision.inference import LABELS, SIZE


def decode(output, shape, images, configs):
    if output.ndim != 3 or output.shape[:2] != (len(images), 4 + len(LABELS)):
        raise ValueError("Expected raw predictions with five class scores")
    from ultralytics.utils import nms, ops

    # Mirror the application's predict defaults in Ultralytics 8.4.251.
    kept = nms.non_max_suppression(output, conf_thres=0.0, iou_thres=0.5, max_det=1000)
    results = []
    for rows, image, config in zip(kept, images, configs, strict=True):
        ops.scale_boxes(shape, rows[:, :4], (image.height, image.width))
        values = rows.cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError("Invalid predictions")
        results.append(
            [
                Detection(LABELS[int(c)], score, (x, y, r, b))
                for x, y, r, b, score, c in values.tolist()
                if score >= config["confidence_min"]
            ]
        )
    return results


class OnnxDetector:
    def __init__(self, data, device):
        import onnxruntime as ort

        self.device = device
        self.provider = {"cuda": "CUDAExecutionProvider", "cpu": "CPUExecutionProvider"}[device]
        if self.provider not in ort.get_available_providers():
            raise RuntimeError("Requested provider unavailable")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        provider_options = {"use_tf32": "0", "cudnn_conv_algo_search": "HEURISTIC"}
        provider = (self.provider, provider_options) if self.device == "cuda" else self.provider
        self.session = ort.InferenceSession(data, options, providers=[provider])
        self.session.disable_fallback()
        if self.session.get_providers()[0] != self.provider:
            raise RuntimeError("Provider fallback")
        shape = self.session.get_outputs()[0].shape
        if (
            len(shape) != 3
            or shape[-1] == 6
            or (isinstance(shape[1], int) and shape[1] != 4 + len(LABELS))
        ):
            raise ValueError("Unexpected detector head")

    def predict_many(self, images, configs):
        import torch
        from ultralytics.data.augment import LetterBox

        if any(
            (c["runtime"], c["device"], c["model_id"]) != ("onnx", self.device, "yolo26s-ppe")
            for c in configs
        ):
            raise ValueError("Incompatible inference batch")
        resize = LetterBox((SIZE, SIZE), auto=len({im.size for im in images}) == 1, stride=32)
        pixels = np.stack([resize(image=np.asarray(im)) for im in images])
        # A session can move between request and video worker threads. Let ORT
        # own the transfers and return a completed host array before postprocessing.
        tensor = np.ascontiguousarray(pixels.transpose(0, 3, 1, 2), dtype=np.float32)
        tensor /= 255
        (raw,) = self.session.run(["output0"], {"images": tensor})
        if not np.isfinite(raw).all():
            raise ValueError("Non-finite graph output")
        output = torch.from_numpy(raw).to(self.device)
        return decode(output, tensor.shape[2:], images, configs)
