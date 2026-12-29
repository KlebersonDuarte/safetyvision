"""Export only the pinned PPE checkpoint to a new, offline experiment directory."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from safetyvision.inference import CATALOG, LABELS, SIZE, Engine

MODEL = "yolo26s-ppe"
WEIGHTS, DIGEST, _ = CATALOG[MODEL]


def export(folder):
    import onnx
    import torch
    import ultralytics

    if not Engine().valid(MODEL):
        raise ValueError("Missing or unexpected source checkpoint")
    folder.mkdir(exist_ok=True)
    dest = folder / "ppe.onnx"
    manifest = folder / "export.json"
    if dest.exists() or manifest.exists():
        raise FileExistsError("Choose a fresh experiment directory")
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "ppe.pt"
        shutil.copyfile(WEIGHTS, source)
        model = ultralytics.YOLO(source)
        if model.task != "detect" or model.names != dict(enumerate(LABELS)):
            raise ValueError("Unexpected class map")
        path = model.export(
            format="onnx",
            imgsz=SIZE,
            device="cpu",
            batch=1,
            dynamic=True,
            simplify=False,
            opset=18,
            nms=None,
        )
        graph = onnx.load(path)
        onnx.checker.check_model(graph, full_check=True)
        graph = graph.graph
        dims = graph.input[0].type.tensor_type.shape.dim
        if (
            len(graph.output) != 1
            or len(dims) != 4
            or not all(dims[i].dim_param for i in (0, 2, 3))
            or graph.output[0].type.tensor_type.shape.dim[-1].dim_value == 6
        ):
            raise ValueError("Expected dynamic NCHW and one detection output")
        shutil.copyfile(path, dest)
    record = dict(
        source=DIGEST,
        sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
        labels=LABELS,
        size=SIZE,
        opset=18,
        precision="fp32",
        torch=str(torch.__version__),
        ultralytics=ultralytics.__version__,
        onnx=onnx.__version__,
        bytes=dest.stat().st_size,
    )
    manifest.write_text(json.dumps(record, indent=2))
    print(record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    export(parser.parse_args().folder)
