"""Plot the local pilot record without opening any dataset image or checkpoint."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from scripts.pilot import SCORES

NAVY = "#112f44"
TEAL = "#00766c"
ORANGE = "#b84e18"
BLUE = "#3368ac"
GRAY = "#506576"
GRID = "#d8e4e7"


def text(draw, x, y, value, size=21, color=NAVY, bold=False, anchor="lm"):
    try:
        font = ImageFont.truetype("segoeuib.ttf" if bold else "segoeui.ttf", size)
    except OSError:
        font = ImageFont.load_default(size=size)
    draw.text((x, y), value, font=font, fill=color, anchor=anchor)


def canvas(height, title, subtitle):
    image = Image.new("RGB", (1180, height), "#f3f7f7")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 1180, 108), fill=NAVY)
    text(draw, 32, 36, title, 31, "white", True)
    text(draw, 32, 79, subtitle, 20, "#b8e4e3")
    return image, draw


def bars(path, title, subtitle, labels, series):
    image, draw = canvas(185 + len(labels) * 88, title, subtitle)
    for j, (name, values, color) in enumerate(series):
        x = 276 + j * 300
        draw.rectangle((x, 138, x + 21, 153), fill=color)
        text(draw, x + 33, 145, name, 21, color, True)
        for i, value in enumerate(values):
            y = 189 + i * 88 + j * 30
            end = 276 + 772 * value
            draw.rectangle((276, y, 1048, y + 19), fill="#dfebee")
            draw.rectangle((276, y, end, y + 19), fill=color)
            text(draw, end + 10, y + 9, f"{value:.1%}", 19, color, True)
    for i, label in enumerate(labels):
        text(draw, 34, 213 + i * 88, label, 22, bold=True)
    image.save(path)


def curves(path, rows, model="YOLO26n"):
    image, draw = canvas(
        868,
        f"Training progress   /   {model}",
        "Validation on five classes    |    Unsmoothed values    |    Horizontal axis = epoch",
    )
    panels = [
        ("Average precision", "metrics/mAP50(B)", "metrics/mAP50-95(B)", "mAP50", "mAP50-95"),
        (
            "Precision and recall",
            "metrics/precision(B)",
            "metrics/recall(B)",
            "Precision",
            "Recall",
        ),
        ("Box loss", "train/box_loss", "val/box_loss", "Training", "Validation"),
        ("Classification loss", "train/cls_loss", "val/cls_loss", "Training", "Validation"),
    ]
    for index, (title, a, b, first, second) in enumerate(panels):
        x, y = 24 + (index % 2) * 578, 130 + (index // 2) * 366
        draw.rounded_rectangle((x, y, x + 555, y + 346), 15, fill="white")
        text(draw, x + 22, y + 30, title, 24, bold=True)
        percent = index < 2
        limit = 1 if percent else max(r[key] for r in rows for key in (a, b)) * 1.08
        limit = max(limit, 1e-6)
        for i in range(5):
            level = limit * i / 4
            h = y + 300 - i * 50
            draw.line((x + 75, h, x + 525, h), GRID, 2)
            text(
                draw,
                x + 63,
                h,
                f"{level:.0%}" if percent else f"{level:.2f}",
                17,
                GRAY,
                anchor="rm",
            )
        xs = [x + 80 + i * 438 / max(1, len(rows) - 1) for i in range(len(rows))]
        step = max(1, (len(rows) + 8) // 10)
        for pos, row in zip(xs[::step], rows[::step], strict=True):
            text(draw, pos, y + 324, str(int(row["epoch"])), 18, GRAY, anchor="mm")
        for key, label, color, offset in [(a, first, TEAL, 22), (b, second, ORANGE, 262)]:
            last = rows[-1][key]
            value = f"{last:.1%}" if percent else f"{last:.3f}"
            text(draw, x + offset, y + 68, f"{label}   {value}", 20, color, True)
            points = [
                (pos, y + 300 - row[key] * 200 / limit) for pos, row in zip(xs, rows, strict=True)
            ]
            if len(points) > 1:
                draw.line(points, color, 4)
            for point in points:
                draw.circle(point, 3 if len(rows) > 20 else 6, fill=color)
    image.save(path)


def render(folder):
    record = json.loads((folder / "run.json").read_text())
    if record["status"] != "complete":
        raise ValueError("Final charts require a complete pilot")
    bars(
        folder / "people.png",
        "Person detection   /   YOLO26n",
        "Validation    |    Person only    |    Each model uses its own F1 operating point",
        ["Precision", "Recall", "AP50", "AP50-95"],
        [
            (label, [record[key]["mean"][metric] for metric in SCORES], color)
            for label, key, color in [
                ("Original COCO", "baseline", BLUE),
                ("Selected pilot", "pilot_person", TEAL),
            ]
        ],
    )
    classes = record["pilot_all"]["classes"]
    bars(
        folder / "classes.png",
        "What the pilot detects",
        "All classes    |    Numbers in parentheses count reference boxes on validation",
        [f"{name}  ({item['boxes']})" for name, item in classes.items()],
        [
            (key.title(), [item[key] for item in classes.values()], color)
            for key, color in [("precision", TEAL), ("recall", ORANGE)]
        ],
    )
    curves(folder / "learning.png", record["history"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    render(parser.parse_args().folder)
