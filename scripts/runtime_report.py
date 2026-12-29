"""Pair final detections without relying on output order and chart measured capacity."""

import argparse
import json
from pathlib import Path

from scripts.annotation_lab import compare
from scripts.pilot_charts import BLUE, NAVY, ORANGE, TEAL, canvas, text
from scripts.prepare_ppe import Box
from scripts.runtime_lab import CUTOFF, DIGEST, MANIFEST_SHA


def candidates(frame):
    boxes = {}
    for i, (category, score, x, y, right, bottom) in enumerate(frame["boxes"]):
        if score >= 0.05:
            boxes[i] = Box(category, (x + right) / 2, (y + bottom) / 2, right - x, bottom - y)
    return boxes


def parity(left, right):
    if left.keys() != right.keys() or not left:
        raise ValueError("Different validation sets")
    paired, lost, added, crossings, changed, score_errors = 0, 0, 0, 0, 0, 0
    min_iou, max_delta = 1, 0
    people = 0
    examples = []
    for row, a in left.items():
        b = right[row]
        x, y = candidates(a), candidates(b)
        pairs = compare(list(x.values()), list(y.values()), threshold=0.95)
        ai, bi = list(x), list(y)
        common = 0
        before = changed + crossings + score_errors
        for match in pairs["pairs"]:
            i, j = ai[match["manual"]], bi[match["reference"]]
            pa, pb = a["boxes"][i][1], b["boxes"][j][1]
            if (pa >= CUTOFF) != (pb >= CUTOFF):
                crossings += 1
            if min(pa, pb) < CUTOFF:
                continue
            common += 1
            paired += 1
            min_iou = min(min_iou, match["iou"])
            max_delta = max(max_delta, abs(pa - pb))
            score_errors += int(abs(pa - pb) > 0.01)
            if x[i].category == 0:
                people += 1
                changed += sum(
                    old != new
                    for old, new in zip(a["states"][str(i)], b["states"][str(j)], strict=True)
                )
        missing = sum(v[1] >= CUTOFF for v in a["boxes"]) - common
        extra = sum(v[1] >= CUTOFF for v in b["boxes"]) - common
        lost += missing
        added += extra
        if missing or extra or before != changed + crossings + score_errors:
            examples.append(row)
    return dict(
        matched=paired,
        torch_only=lost,
        onnx_only=added,
        threshold_crossings=crossings,
        people=people,
        changed_states=changed,
        min_iou=min_iou,
        max_score_delta=max_delta,
        score_errors=score_errors,
        rows_to_review=examples,
        passed=bool(paired and people and not examples),
    )


def read(path):
    return json.loads(path.read_bytes())


def collect(folder):
    meta = read(folder / "export.json")
    if meta["source"] != DIGEST:
        raise ValueError("Wrong checkpoint")
    runs = {}
    for device in ["cuda", "cpu"]:
        pair = []
        for runtime in ["pytorch", "onnx"]:
            key = f"{runtime}-{device}"
            data = read(folder / f"{key}.json")
            item = data["summary"]
            artifact = meta["sha256"] if runtime == "onnx" else DIGEST
            if (
                item["runtime"],
                item["device"],
                item["manifest"],
                item["source"],
                item["artifact"],
            ) != (runtime, device, MANIFEST_SHA, DIGEST, artifact) or len(data["records"]) != 204:
                raise ValueError("Incompatible capture")
            pair.append(data["records"])
            runs[key] = item
        runs[device] = parity(*pair)
    return runs


def capacity(folder):
    logs = [read(folder / f"{name}-live.json") for name in ("pytorch", "onnx")]
    if (
        logs[1]["sha256"] != read(folder / "export.json")["sha256"]
        or logs[0]["gpu"] != logs[1]["gpu"]
    ):
        raise ValueError("Incompatible live artifacts")
    for log, name in zip(logs, ("pytorch", "onnx"), strict=True):
        if log["runtime"] != name or [
            (r["sources"], r["target"], r["batch"], r["seconds"]) for r in log["rows"]
        ] != [(n, 5, 4, 12) for n in (1, 2, 4, 8)]:
            raise ValueError("Incompatible live matrix")
        followup = read(folder / f"{name}-six.json")
        if any(
            followup.get(key) != log.get(key)
            for key in ("runtime", "gpu", "torch", "provider", "sha256")
        ) or [(r["sources"], r["target"], r["batch"], r["seconds"]) for r in followup["rows"]] != [
            (6, 5, 4, 30)
        ]:
            raise ValueError("Incompatible six-source follow-up")
        log["rows"].insert(3, followup["rows"][0])
    return logs


def plot(folder, runs, logs):
    image, draw = canvas(
        1026,
        "SafetyVision   /   PyTorch vs ONNX Runtime",
        "YOLO26s PPE   /   FP32 at 960 px   /   204 validation images   /   5 FPS per feed",
    )
    for x, title in zip(
        [32, 330, 465, 616, 743, 881, 1010],
        ["Detector", "Precision", "Recall", "mAP50-95", "FPS", "p50 ms", "p95 ms"],
        strict=True,
    ):
        text(draw, x, 148, title, 19, NAVY, True)
    for i, device in enumerate(("cuda", "cpu")):
        for j, (runtime, label, color) in enumerate(
            [("pytorch", "PyTorch", BLUE), ("onnx", "ONNX Runtime", TEAL)]
        ):
            y = 192 + i * 98 + j * 43
            r = runs[f"{runtime}-{device}"]
            text(draw, 32, y, f"{label}  /  {device.upper()}", 20, color, True)
            for x, v in zip(
                [330, 465, 616, 743, 881, 1010],
                [
                    f"{r['precision']:.2%}",
                    f"{r['recall']:.2%}",
                    f"{r['mean']['ap50_95']:.2%}",
                    f"{r['fps']:.2f}",
                    f"{r['p50']:.1f}",
                    f"{r['p95']:.1f}",
                ],
                strict=True,
            ):
                text(draw, x, y, v, 20, color)
    draw.rectangle((0, 374, 1180, 432), fill=NAVY)
    text(
        draw,
        32,
        403,
        "Live HTTP   /   RTX 3060    +    batch up to 4    +    12 s per load, 30 s for 6 feeds",
        23,
        "white",
        True,
    )
    for x, title in zip(
        [32, 165, 493, 685, 868, 1030],
        ["Feeds", "Total FPS", "Latency p95", "Age p95", "VRAM MiB", "Target"],
        strict=True,
    ):
        text(draw, x, 464, title, 19, NAVY, True)
    for j, (log, label, color) in enumerate(zip(logs, ["PT", "ORT"], [BLUE, TEAL], strict=True)):
        for i, r in enumerate(log["rows"]):
            y = 505 + i * 90 + j * 34
            text(draw, 32, y, f"{r['sources']}    {label}", 19, color, True)
            draw.rectangle((165, y - 8, 165 + 240 * r["throughput"] / 40, y + 8), fill=color)
            text(draw, 416, y, f"{r['throughput']:.2f}", 19, color, True)
            for x, v in zip(
                [493, 685, 868],
                [f"{r['p95']:.1f} ms", f"{r['age95']:.1f} ms", str(r["vram"])],
                strict=True,
            ):
                text(draw, x, y, v, 19, color)
            text(
                draw,
                1030,
                y,
                "Pass" if r["passed"] else "Miss",
                19,
                TEAL if r["passed"] else ORANGE,
                True,
            )
    text(
        draw,
        32,
        952,
        "Per feed target: 95% coverage and p95 age up to 250 ms. Times above pool all feeds.",
        18,
    )
    text(
        draw,
        32,
        987,
        "VRAM includes all processes, sampled every 250 ms. All camera feeds are simulated.",
        17,
    )
    image.save(folder / "comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    runs = collect(folder)
    logs = capacity(folder)
    plot(folder, runs, logs)
    (folder / "summary.json").write_text(json.dumps(runs, indent=2, allow_nan=False))
    print(runs["cuda"], runs["cpu"])
