"""Compare local training annotations and exercise paired image/box transforms."""

import argparse
import json
import math
import random
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageEnhance, ImageOps

from scripts.prepare_ppe import NAMES, Box, parse_box
from scripts.verify_ppe import MANIFEST_SHA


def from_corners(category, edges, canvas):
    """Convert a tight XYXY rectangle on an unpadded canvas to a local class box."""
    left, top, right, bottom = edges
    width, height = canvas
    if type(category) is not int or category not in range(len(NAMES)):
        raise ValueError("Unknown local class")
    if not all(math.isfinite(v) for v in (*edges, *canvas)):
        raise ValueError("Non-finite coordinates")
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("Invalid rectangle")
    return Box(
        category,
        (left + right) / (2 * width),
        (top + bottom) / (2 * height),
        (right - left) / width,
        (bottom - top) / height,
    )


def manual_boxes(people, canvas):
    boxes = []
    for person in people:
        boxes.append(from_corners(0, person["person"], canvas))
        for key, classes in (("head", (1, 3)), ("torso", (2, 4))):
            region = person[key]
            if region is None:
                continue
            category, *edges = region
            if category not in classes:
                raise ValueError("Wrong class for body region")
            boxes.append(from_corners(category, edges, canvas))
    if len(set(boxes)) != len(boxes):
        raise ValueError("Duplicate manual annotation")
    return boxes


def iou(a, b):
    dx = min(a.x + a.w / 2, b.x + b.w / 2) - max(a.x - a.w / 2, b.x - b.w / 2)
    dy = min(a.y + a.h / 2, b.y + b.h / 2) - max(a.y - a.h / 2, b.y - b.h / 2)
    intersection = max(0, dx) * max(0, dy)
    return intersection / (a.w * a.h + b.w * b.h - intersection)


def compare(manual, reference, threshold=0.5):
    """Greedily match the highest same-class IoUs, once per box."""
    candidates = sorted(
        (
            (iou(a, b), i, j)
            for i, a in enumerate(manual)
            for j, b in enumerate(reference)
            if a.category == b.category
        ),
        reverse=True,
    )
    remaining_a, remaining_b = set(range(len(manual))), set(range(len(reference)))
    pairs = []
    for score, i, j in candidates:
        if score >= threshold and i in remaining_a and j in remaining_b:
            pairs.append(dict(manual=i, reference=j, iou=round(score, 6)))
            remaining_a.remove(i)
            remaining_b.remove(j)
    return dict(pairs=pairs, manual_only=sorted(remaining_a), reference_only=sorted(remaining_b))


@dataclass(frozen=True)
class Transform:
    mirror: bool = False
    brightness: float = 1.0
    scale: float = 1.0

    def apply(self, image, boxes):
        if not 0.85 <= self.brightness <= 1.15 or not 0.85 <= self.scale <= 1:
            raise ValueError("Outside practice limits")
        width, height = image.size
        w, h = max(1, round(width * self.scale)), max(1, round(height * self.scale))
        left, top = (width - w) // 2, (height - h) // 2
        result = ImageOps.mirror(image) if self.mirror else image.copy()
        if self.brightness != 1:
            result = ImageEnhance.Brightness(result).enhance(self.brightness)
        if (w, h) != image.size:
            padded = Image.new("RGB", image.size, (114, 114, 114))
            padded.paste(result.resize((w, h), Image.Resampling.BILINEAR), (left, top))
            result = padded
        transformed = []
        for b in boxes:
            x = 1 - b.x if self.mirror else b.x
            if (w, h) == image.size:
                transformed.append(replace(b, x=x))
            else:
                transformed.append(
                    Box(
                        b.category,
                        (x * w + left) / width,
                        (b.y * h + top) / height,
                        b.w * w / width,
                        b.h * h / height,
                    )
                )
        return result, transformed


def training_transform(seed, epoch, row_id):
    """Stable per sample and epoch, independent of loader order."""
    rng = random.Random(f"{seed}/{epoch}/{row_id}")
    return Transform(
        rng.random() < 0.5,
        rng.uniform(0.85, 1.15),
        rng.uniform(0.85, 1) if rng.random() < 0.25 else 1.0,
    )


def training_rows(root):
    content = (root / "manifest.jsonl").read_bytes()
    if sha256(content).hexdigest() != MANIFEST_SHA:
        raise ValueError("Expected the frozen v1 manifest")
    return {r["row_id"]: r for r in map(json.loads, content.splitlines()) if r["split"] == "train"}


def read_pair(root, row):
    if row["split"] != "train":
        raise ValueError("Training only")
    image_path = root / "images" / "train" / row["file"]
    data = image_path.read_bytes()
    text = (root / "labels" / "train" / image_path.with_suffix(".txt").name).read_bytes()
    if (
        sha256(data).hexdigest() != row["image_sha256"]
        or sha256(text).hexdigest() != row["label_sha256"]
    ):
        raise ValueError("Frozen training pair changed")
    boxes = [parse_box(line)[0] for line in text.decode().splitlines()]
    with Image.open(BytesIO(data)) as image:
        return image.convert("RGB"), boxes


def encode(boxes):
    # Local IDs are already remapped. Do not apply the supplier mapping a second time.
    return "".join(box.label_line(box.category) + "\n" for box in boxes)


def exercise(root, source, output, seed):
    rows = training_rows(root)
    manual = json.loads(source.read_bytes())
    samples = {sample["row_id"]: sample["people"] for sample in manual["images"]}
    if not samples or len(samples) != len(manual["images"]) or not samples.keys() <= rows.keys():
        raise ValueError("Expected unique training rows")
    if output.resolve().is_relative_to(root.resolve()) or output.exists():
        raise ValueError("Choose a new output directory outside the frozen dataset")
    marks = {i: manual_boxes(people, manual["canvas"]) for i, people in samples.items()}
    totals = Counter()
    reviews = {}
    by_class = {name: Counter() for name in NAMES}
    for i, row in rows.items():
        image, reference = read_pair(root, row)
        plan = training_transform(seed, 0, i)
        variant, labels = plan.apply(image, reference)
        if variant.size != image.size or len(reference) != len(labels):
            raise ValueError("Transform lost an image or label")
        for line in encode(labels).splitlines():
            parse_box(line)
        totals.update(
            images=1, boxes=len(labels), mirrored=int(plan.mirror), scaled=int(plan.scale < 1)
        )
        if i not in marks:
            continue
        review = compare(marks[i], reference)
        reviews[i] = review
        for b in marks[i]:
            by_class[NAMES[b.category]]["manual"] += 1
        for b in reference:
            by_class[NAMES[b.category]]["reference"] += 1
        for pair in review["pairs"]:
            by_class[NAMES[marks[i][pair["manual"]].category]]["matched"] += 1

    summary = dict(seed=seed, epoch=0, training=totals, reviewed=len(marks), by_class=by_class)
    output.mkdir(parents=True)
    for i, boxes in marks.items():
        (output / f"{i}.txt").write_text(encode(boxes), encoding="utf-8", newline="\n")
    (output / "report.json").write_text(
        json.dumps(dict(summary=summary, rows=reviews), indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("manual", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(exercise(args.root, args.manual, args.output, args.seed), indent=2))
