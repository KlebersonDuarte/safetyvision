"""Capture low-score person proposals and verify the previous video control on CUDA."""

import argparse
import json
from pathlib import Path

from scripts.error_review import CUTOFF
from scripts.pilot import checked
from scripts.prepare_ppe import NAMES
from scripts.selection import SMALL_SHA
from scripts.sliced_inference import FULL
from scripts.video_clips import SHOTS, decode, digest


def capture(clips, weights, prior, output):
    import torch
    from ultralytics import YOLO

    timing = json.loads((prior / "timing.json").read_text())
    if (timing["weights"], timing["cutoff"], timing["size"]) != (SMALL_SHA, CUTOFF, FULL):
        raise ValueError("Mismatched detector settings")
    checked(weights, SMALL_SHA)
    model = YOLO(str(weights))
    if model.names != dict(enumerate(NAMES)) or model.task != "detect":
        raise ValueError("Expected the PPE detector")
    shots = {}
    with torch.inference_mode():
        for name, (_, _, count) in SHOTS.items():
            path = clips / f"{name}.mp4"
            sha = digest(path)
            if sha != timing["clips"][name]["sha256"]:
                raise ValueError("Mismatched video fixtures")
            records = []
            with (prior / f"{name}.jsonl").open() as reference:
                for (us, image), line in zip(decode(path, count), reference, strict=True):
                    result = model.predict(
                        image.to_ndarray(format="bgr24"),
                        device="cuda:0",
                        conf=0.05,
                        imgsz=FULL,
                        verbose=False,
                    )[0]
                    people = [
                        row
                        for row in result.boxes.data.cpu().tolist()
                        if row[5] == 0 and row[4] > 0.10
                    ]
                    expected = json.loads(line)
                    if us != expected["us"] or [p[:4] for p in people if p[4] >= CUTOFF] != [
                        p["box"] for p in expected["people"]
                    ]:
                        raise ValueError("Person boxes or presentation times changed")
                    records.append(dict(us=us, people=people))
            shots[name] = dict(sha256=sha, rows=records)
            print(name, count, sum(len(r["people"]) for r in records))
    if model.predictor.device.type != "cuda" or model.predictor.model.fp16:
        raise RuntimeError("Expected CUDA FP32")
    with output.open("x") as file:
        json.dump(dict(weights=SMALL_SHA, shots=shots), file, allow_nan=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("clips", "weights", "prior", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    capture(args.clips, args.weights, args.prior, args.output)
