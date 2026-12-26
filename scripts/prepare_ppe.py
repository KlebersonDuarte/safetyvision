"""Build a five-class YOLO dataset from the pinned Construction-PPE release."""

import argparse
import json
import math
import re
import shutil
import tempfile
from collections import Counter
from dataclasses import dataclass
from hashlib import file_digest, sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

ARCHIVE_SHA = "e5817aa9c73f33e525d76ca6bc6af4e4eac9dcea9bcfef1cfd1a71c09fbc1232"
ROOT = "construction-ppe"
SOURCE = "https://docs.ultralytics.com/datasets/detect/construction-ppe/"
CREDIT = "Ultralytics Construction-PPE Dataset, Ultralytics team, November 2026, CC BY 4.0"
NAMES = ("person", "helmet", "vest", "no_helmet", "no_vest")
CLASS_MAP = {5: 0, 0: 1, 2: 2, 6: 3, 11: 4}
SPLITS = ("train", "val", "test")
TOLERANCE = 0.000005 + 1e-12

# Zero-based rows in the SHA-pinned manifest. Group related viewpoints conservatively.
SCENES = {
    "site_entrances": (
        0,
        6,
        19,
        63,
        71,
        86,
        106,
        112,
        117,
        130,
        141,
        147,
        162,
        183,
        188,
        189,
        190,
        191,
        207,
        218,
        222,
        224,
        233,
        251,
        254,
        262,
        264,
        270,
        280,
    ),
    "concrete_facade": (11, 31, 33, 45, 114, 164, 215, 230),
    "warehouse_aisles": (
        7,
        35,
        36,
        53,
        89,
        94,
        115,
        119,
        132,
        133,
        142,
        178,
        194,
        197,
        216,
        232,
        258,
        263,
        266,
    ),
    "sunlit_factory": (97, 247),
    "wind_turbine": (4, 13, 25, 49, 85, 138, 139, 181, 203, 249, 283),
    "water_channel": (78, 160, 161, 217),
    "brick_building": (46, 62, 90, 122, 136, 159, 163, 246),
    "loading_bays": (81, 102, 274),
    "mixer_trucks": (120, 140),
    "floor_pour": (5, 27, 56, 57, 60, 83, 99, 127, 137, 165, 176, 187, 199, 211, 242),
    "decking": (8, 9, 10, 21, 30, 101, 125, 155, 168, 200, 202, 225, 231, 245, 252, 265),
    "pipe_trench": (149, 184, 238, 253, 286, 292),
    "distribution": (22, 26, 28, 51, 66, 67, 131, 135, 169, 173, 209, 236, 237, 255, 259, 282),
    "upper_floors": (55, 77, 118, 206, 239, 289),
    "yard_walk": (16, 18, 23, 72, 107, 108, 144, 157, 210, 214, 223),
    "doorway_pair": (379, 979),
}


def split_plan(rows):
    """Keep original validation examples out of training, even for mixed groups."""
    plan = [(r["split"], f"sample_{i}") for i, r in enumerate(rows)]
    seen = set()
    for group, members in SCENES.items():
        if seen.intersection(members):
            raise ValueError("Overlapping scene groups")
        seen.update(members)
        split = "val" if any(rows[i]["split"] == "val" for i in members) else "train"
        if group in {"site_entrances", "distribution", "water_channel"}:
            split = "test"
        for i in members:
            plan[i] = split, group
    # Reserve recurring numbered series together within the original validation cohort.
    for i, row in enumerate(rows):
        if i >= 293 and row["split"] == "val" and (i - 293) % 25 in (21, 23):
            plan[i] = "test", f"series_{(i - 293) % 25}"
    return plan


@dataclass(frozen=True)
class Box:
    category: int
    x: float
    y: float
    w: float
    h: float

    def yolo(self):
        return self.label_line(CLASS_MAP[self.category])

    def label_line(self, class_id):
        return f"{class_id} {self.x:.9f} {self.y:.9f} {self.w:.9f} {self.h:.9f}"


def parse_box(line):
    fields = line.split()
    if len(fields) != 5 or not fields[0].isdigit() or int(fields[0]) not in range(12):
        raise ValueError("Invalid YOLO class or field count")
    x, y, w, h = map(float, fields[1:])
    if not all(map(math.isfinite, (x, y, w, h))) or min(w, h) <= 0:
        raise ValueError("Invalid box values")
    left, top, right, bottom = x - w / 2, y - h / 2, x + w / 2, y + h / 2
    excess = max(-left, -top, right - 1, bottom - 1)
    if excess > TOLERANCE:
        raise ValueError("Box exceeds rounding tolerance")
    left, top = max(0, left), max(0, top)
    right, bottom = min(1, right), min(1, bottom)
    if right <= left or bottom <= top:
        raise ValueError("Empty clipped box")
    return Box(
        int(fields[0]), (left + right) / 2, (top + bottom) / 2, right - left, bottom - top
    ), excess > 1e-12


def parse_labels(text, expected):
    lines = text.splitlines()
    if len(lines) != expected:
        raise ValueError("Annotation count mismatch")
    parsed = [parse_box(line) for line in lines]
    boxes = [box for box, _ in parsed]
    if len(boxes) != len(set(boxes)):
        raise ValueError("Duplicate annotation")
    return boxes, sum(clipped for _, clipped in parsed)


def check_image(data, row):
    if sha256(data).hexdigest() != row["sha256"]:
        raise ValueError("Image checksum mismatch")
    with Image.open(BytesIO(data)) as image:
        if image.format != "JPEG" or image.getexif().get(274, 1) != 1:
            raise ValueError("Unexpected format or orientation")
        if image.width != row.get("width", image.width) or image.height != row.get(
            "height", image.height
        ):
            raise ValueError("Image size mismatch")
        image.load()
        return image.size, sha256(image.convert("RGB").tobytes()).hexdigest()


def convert(archive, out):
    rows = [json.loads(line) for line in archive.read(f"{ROOT}/manifest.jsonl").splitlines()]
    if Counter(r["split"] for r in rows) != {"train": 800, "val": 200}:
        raise ValueError("Unexpected source split")
    if len(archive.infolist()) != 2004 or len(set(archive.namelist())) != 2004:
        raise ValueError("Unexpected archive inventory")
    for split in SPLITS:
        for folder in ("images", "labels"):
            (out / folder / split).mkdir(parents=True)
    originals = Counter()
    stats = {s: Counter() for s in SPLITS}
    manifest = []
    pixels = set()
    names = set()
    corrections = 0
    for i, (row, (split, group)) in enumerate(zip(rows, split_plan(rows), strict=True)):
        filename, source = row["file"], row["split"]
        if not re.fullmatch(r"[a-z0-9-]+\.jpg", filename) or filename in names:
            raise ValueError("Unsafe or duplicate name")
        names.add(filename)
        data = archive.read(f"{ROOT}/images/{source}/{filename}")
        size, pixel_hash = check_image(data, row)
        if (size, pixel_hash) in pixels:
            raise ValueError("Repeated decoded image")
        pixels.add((size, pixel_hash))
        label = filename[:-4] + ".txt"
        raw = archive.read(f"{ROOT}/labels/{source}/{label}").decode()
        boxes, fixed = parse_labels(raw, row["annotations"])
        corrections += fixed
        originals.update(box.category for box in boxes)
        kept = [box for box in boxes if box.category in CLASS_MAP]
        labels = "".join(box.yolo() + "\n" for box in kept).encode()
        (out / "images" / split / filename).write_bytes(data)
        (out / "labels" / split / label).write_bytes(labels)
        counts = Counter(NAMES[CLASS_MAP[box.category]] for box in kept)
        stats[split].update(counts)
        stats[split].update(images=1, backgrounds=int(not kept), boxes=len(kept))
        manifest.append(
            dict(
                row_id=i,
                file=filename,
                original_split=source,
                split=split,
                group=group,
                image_sha256=row["sha256"],
                label_sha256=sha256(labels).hexdigest(),
                width=size[0],
                height=size[1],
                counts=counts,
                clipped_source_boxes=fixed,
            )
        )
    if sum(originals.values()) != 14863 or any(
        not all(c[n] for n in NAMES) for c in stats.values()
    ):
        raise ValueError("Unexpected class coverage")
    content = "".join(json.dumps(r, sort_keys=True) + "\n" for r in manifest).encode()
    (out / "manifest.jsonl").write_bytes(content)
    summary = dict(
        archive_sha256=ARCHIVE_SHA,
        manifest_sha256=sha256(content).hexdigest(),
        attribution=CREDIT,
        source=SOURCE,
        original_counts=originals,
        clipped_source_boxes=corrections,
        splits=stats,
        class_map=CLASS_MAP,
    )
    (out / "audit.json").write_bytes(json.dumps(summary, indent=2).encode())
    config = "train: images/train\nval: images/val\ntest: images/test\nnames:\n"
    config += "".join(f"  {i}: {name}\n" for i, name in enumerate(NAMES))
    (out / "data.yaml").write_bytes(config.encode())
    (out / "LICENSE.txt").write_bytes(archive.read(f"{ROOT}/LICENSE.txt"))
    (out / "NOTICE.txt").write_text(
        f"{CREDIT}\n{SOURCE}\nhttps://creativecommons.org/licenses/by/4.0/\n"
        "Filtered and renumbered labels, clipped rounding errors and regrouped splits. "
        "Original JPEG bytes unchanged. Internal test only.\n",
        encoding="utf-8",
    )
    return summary


def prepare(path, destination):
    if destination.exists():
        raise FileExistsError("Choose a fresh output directory")
    with path.open("rb") as file:
        if file_digest(file, "sha256").hexdigest() != ARCHIVE_SHA:
            raise ValueError("Expected the November 2026 archive. Check the SHA-256.")
        destination.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(dir=destination.parent))
        try:
            with ZipFile(file) as archive:
                summary = convert(archive, staging)
            staging.rename(destination)
            return summary
        except BaseException:
            shutil.rmtree(staging)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.archive, args.destination), indent=2))
