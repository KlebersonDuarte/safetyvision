"""Compare the full synthetic video path and isolate the native JPEG decoder cost."""

import argparse
import json
import time
from io import BytesIO
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from safetyvision.api import PREFIX, create_app
from safetyvision.images import decode
from safetyvision.inference import LABELS, PPE, provider
from scripts.runtime_report import parity
from scripts.video_sample import sample


def distribution(values):
    return {f"p{p}": round(float(np.percentile(values, p)), 3) for p in (50, 95)}


def decoders():
    import cv2

    # Only JPEGs generated here reach the experimental decoder, never client data.
    def opencv(data):
        rgb = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR_RGB)
        return Image.fromarray(rgb)

    def pillow(data):
        return decode(data, "image/jpeg")[0]

    timings = {"pillow": [], "opencv": []}
    with Image.open("web/public/site-demo.png") as source:
        scene = source.convert("RGB")
    for i in range(65):
        frame = scene.crop((i, 0, scene.width - i, scene.height)).resize((960, 640))
        buf = BytesIO()
        frame.save(buf, "JPEG", quality=85)
        data = buf.getvalue()
        pixels = []
        methods = [pillow, opencv]
        for method in methods if i % 2 else reversed(methods):
            start = time.perf_counter()
            image = method(data)
            elapsed = (time.perf_counter() - start) * 1000
            if i:
                timings[method.__name__].append(elapsed)
            pixels.append(image.tobytes())
        if pixels[0] != pixels[1]:
            raise ValueError("Pixel mismatch")
    return {name: distribution(values) for name, values in timings.items()}


def video(client, clip, config):
    # Warm up the actual adapter before timing the MP4 workflow.
    response = client.post(
        PREFIX + "/detect",
        files={"file": ("demo.png", Path("web/public/site-demo.png").read_bytes(), "image/png")},
        data=config,
    )
    response.raise_for_status()
    result = response.json()
    expected = provider(config)
    if result["provider"] != expected or result["config"]["runtime"] != config["runtime"]:
        raise ValueError("Image provider mismatch")
    res = client.post(
        PREFIX + "/videos", files={"file": ("sample.mp4", clip, "video/mp4")}, data=config
    )
    res.raise_for_status()
    url = res.headers["location"]
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        response = client.get(url)
        response.raise_for_status()
        job = response.json()
        if job["state"] not in {"running", "finalizing"}:
            break
        time.sleep(0.1)
    if (
        job["state"] != "completed"
        or job["processed_frames"] != 96
        or job["artifact_digest"] != result["artifact_digest"]
        or job["provider"] != expected
    ):
        raise RuntimeError("Video did not complete on the requested provider")
    rows = []
    for i in range(96):
        response = client.get(f"{url}/frames/{i}")
        response.raise_for_status()
        rows.append(response.json())
    client.delete(url).raise_for_status()
    stages = {
        key: distribution([row["timings"][key] for row in rows])
        for key in (
            "decode_ms",
            "preprocess_ms",
            "inference_ms",
            "postprocess_ms",
            "overlay_ms",
            "encode_ms",
        )
    }
    decisions = {
        str(row["presentation_us"]): {
            "boxes": [[LABELS.index(d["label"]), d["score"], *d["box"]] for d in row["detections"]],
            "states": {
                str(p["person_detection_id"]): [
                    p["helmet"]["state"],
                    p["high_visibility_clothing"]["state"],
                ]
                for p in row["reviews"]
            },
            "counts": row["counts"],
        }
        for row in rows
    }
    if len(decisions) != len(rows):
        raise ValueError("Repeated timestamp")
    return dict(
        provider=expected, frames=len(rows), fps=round(job["processing_fps"], 2), stage_ms=stages
    ), decisions


def main(folder, device):
    folder.mkdir(exist_ok=True)
    path = folder / f"media-{device}.json"
    if path.exists():
        raise FileExistsError(path)
    clip = folder / "synthetic.mp4"
    if not clip.exists():
        sample(clip)
    results = {"jpeg_ms": decoders()}
    states = []
    with TestClient(
        create_app(), base_url="http://127.0.0.1:8765", headers={"X-SafetyVision": "local"}
    ) as client:
        session = client.post(PREFIX + "/session").json()
        client.headers["X-Request-Token"] = session["token"]
        for runtime in ("pytorch", "onnx"):
            config = dict(runtime=runtime, model_id=PPE, device=device, confidence_min=0.25)
            results[runtime], review = video(client, clip.read_bytes(), config)
            states.append(review)
    left, right = states
    results["parity"] = parity(left, right)
    results["changed_counts_us"] = [k for k in left if left[k]["counts"] != right[k]["counts"]]
    results["ordered_state_differences_us"] = [
        k for k in left if list(left[k]["states"].values()) != list(right[k]["states"].values())
    ]
    for stamp in results["parity"]["rows_to_review"]:
        (folder / f"review-{device}-{stamp}.json").write_text(
            json.dumps([left[stamp], right[stamp]], indent=2)
        )
    path.write_text(json.dumps(results, indent=2))
    print(results)
    if not results["parity"]["passed"] or results["changed_counts_us"]:
        raise RuntimeError("Video parity failed. Inspect timestamps before promotion.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    main(args.folder, args.device)
