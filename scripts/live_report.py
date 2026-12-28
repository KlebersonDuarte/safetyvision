"""Compare dispatch strategies with the live benchmark's aggregate measurements."""

import argparse
import json
from pathlib import Path

from scripts.pilot_charts import BLUE, GRAY, NAVY, ORANGE, TEAL, canvas, text


def plot(folder):
    data = json.loads((folder / "matrix.json").read_bytes())
    rows = data["rows"]
    by_key = {(row["sources"], row["batch"]): row for row in rows}
    if len(rows) != 8 or any(row["target"] != 5 for row in rows):
        raise ValueError("Expected the 5 FPS matrix with two batch settings and four source counts")
    image, draw = canvas(
        954,
        "SafetyVision   /   Concurrent camera simulations",
        f"{data['gpu']}    |    YOLO26s PPE    |    960 x 640 JPEG    |    Target 5 FPS per source",
    )
    for x, label, color in [
        (44, "One frame at a time", BLUE),
        (403, "Up to four frames per batch", TEAL),
    ]:
        draw.rounded_rectangle((x, 133, x + 20, 153), 5, color)
        text(draw, x + 30, 143, label, 20, color, True)
    text(draw, 1136, 143, f"{rows[0]['seconds']} s per configuration", 18, GRAY, anchor="rm")
    for i, (metric, title, unit, digits) in enumerate(
        [
            ("throughput", "Total throughput", "FPS", 2),
            ("p95", "Capture to overlay, p95", "ms", 1),
            ("age95", "Scheduled sample to overlay, p95", "ms", 1),
            ("allocated", "Peak GPU memory allocated by PyTorch", "MiB", 1),
        ]
    ):
        left = 26 + i % 2 * 578
        top = 184 + i // 2 * 329
        draw.rounded_rectangle((left, top, left + 550, top + 309), 14, "white")
        text(draw, left + 18, top + 30, title, 21, NAVY, True)
        text(draw, left + 532, top + 30, unit, 17, GRAY, anchor="rm")
        maximum = max(row[metric] for row in rows)
        for j, n in enumerate([1, 2, 4, 8]):
            y = top + 66 + j * 60
            text(draw, left + 18, y + 12, f"{n} feed" + ("s" if n > 1 else ""), 17, GRAY, True)
            for k, (batch, color) in enumerate([(1, BLUE), (4, TEAL)]):
                value = by_key[n, batch][metric]
                end = left + 110 + 325 * value / maximum
                yy = y + k * 22
                draw.rounded_rectangle((left + 110, yy, end, yy + 14), 4, color)
                text(draw, end + 9, yy + 7, f"{value:.{digits}f}", 16, color, True)
    passed = ", ".join(str(n) for n in [1, 2, 4, 8] if by_key[n, 4]["passed"]) or "none"
    text(
        draw,
        34,
        872,
        f"With batching, these source counts met both targets  /  {passed}",
        22,
        ORANGE,
        True,
    )
    text(
        draw,
        34,
        914,
        "Synthetic HTTP replay. GPU allocation excludes other applications and cached blocks.",
        18,
        GRAY,
    )
    image.save(folder / "capacity.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
