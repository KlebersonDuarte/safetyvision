"""Select and prepare the registered external review. No inference or model imports."""

import argparse
import json
import re
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from scripts.holdout import ROOT
from scripts.pilot import checked
from scripts.pilot_charts import NAVY, TEAL, text
from scripts.verify_ppe import MANIFEST_SHA

ARCHIVE = Path("datasets/external-ppe/chvg.zip")
SOURCE_SHA = "bb3d20d7f9bdcfff221d49a4cdbc4aa9a5a1617160e98a27ece0859b78744610"
COUNT = 48


def fingerprint(img):
    import cv2

    gray = np.asarray(img.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    d = cv2.dct(gray)[:8, :8].flatten()[1:]
    mid = np.median(d)
    return sum(1 << i for i, x in enumerate(d) if x > mid)


def history():
    for row in map(json.loads, checked(ROOT / "manifest.jsonl", MANIFEST_SHA).splitlines()):
        raw = checked(ROOT / "images" / row["split"] / row["file"], row["image_sha256"])
        with Image.open(BytesIO(raw)) as image:
            yield row["image_sha256"], fingerprint(image)


def boxes(xml):
    root = ElementTree.fromstring(xml)
    if [int(root.findtext("size/" + k)) for k in ("width", "height")] != [640, 640]:
        raise ValueError("Unexpected annotation size")
    result = {"person": [], "vest": []}
    for obj in root.findall("object"):
        name = obj.findtext("name")
        if name not in result:
            continue
        x, y, r, b = [int(obj.findtext("bndbox/" + k)) for k in ("xmin", "ymin", "xmax", "ymax")]
        if not (0 <= x < r <= 640 and 0 <= y < b <= 640):
            return None
        result[name].append([x, y, r, b])
    return result


def similar(pair, previous):
    return any((a ^ b).bit_count() <= 12 for a in pair for b in previous)


def select(archive, prior, *, count=COUNT):
    names = [
        n
        for n in archive.namelist()
        if re.fullmatch(r"CHVG-Dataset/ppe_\d+_jpg\.rf\.[^/]+\.xml", n)
    ]
    if len(names) != 1329 or len(prior) != 1000:
        raise ValueError("Unexpected archive or comparison set")
    selected = []
    stats = Counter()
    hashes = set()
    seen = set()
    for name in sorted(names, key=lambda p: sha256(("sv11-chvg-v1:" + p).encode()).digest()):
        stats["screened"] += 1
        ann = boxes(archive.read(name))
        if ann is None or not ann["person"]:
            stats["ineligible"] += 1
            continue
        member = name[:-4] + ".jpg"
        raw = archive.read(member)
        digest = sha256(raw).hexdigest()
        with Image.open(BytesIO(raw)) as image:
            if (
                image.size != (640, 640)
                or image.format != "JPEG"
                or image.getexif().get(274, 1) != 1
            ):
                raise ValueError("Unexpected JPEG geometry")
            pair = fingerprint(image), fingerprint(ImageOps.mirror(image))
        if digest in prior or similar(pair, prior.values()):
            stats["prior_match"] += 1
        elif digest in seen or similar(pair, hashes):
            stats["sample_match"] += 1
        else:
            hashes.add(pair[0])
            seen.add(digest)
            selected.append(dict(row_id=len(selected) + 1, member=member, sha=digest, **ann))
            if len(selected) == count:
                return dict(source=SOURCE_SHA, manifest=MANIFEST_SHA, screen=stats, rows=selected)
    raise ValueError("Incomplete external sample")


def scene(archive, row):
    raw = archive.read(row["member"])
    if sha256(raw).hexdigest() != row["sha"]:
        raise ValueError("Image changed")
    with Image.open(BytesIO(raw)) as img:
        return img.convert("RGB")


def contact(archive, rows, folder, link=False):
    cells = []
    for row in rows:
        image = scene(archive, row)
        for person, rect in enumerate(row["person"]):
            key = f"{row['row_id']:02d}.{person}"
            if link and not row["vest"]:
                continue
            cell = Image.new("RGB", (405, 222), "#f2f7fc")
            draw = ImageDraw.Draw(cell)
            x, y, r, b = rect
            context = image.copy()
            overlay = ImageDraw.Draw(context)
            overlay.rectangle(rect, outline="#00ddff", width=4)
            if link:
                for idx, vest in enumerate(row["vest"]):
                    overlay.rectangle(vest, outline="#ff9000", width=3)
                    left, t, _, _ = vest
                    overlay.rectangle((left, t, left + 31, t + 35), fill=NAVY)
                    text(overlay, left + 14, t + 17, str(idx), 29, "white", True, "mm")
            cell.paste(context.resize((210, 210)), (0, 6))
            pad = max(8, round(max(r - x, b - y) * 0.08))
            crop = image.crop(
                (max(0, x - pad), max(0, y - pad), min(640, r + pad), min(640, b + pad))
            )
            cell.paste(ImageOps.contain(crop, (185, 180)), (215, 36))
            text(draw, 215, 16, key, 21, TEAL, True)
            cells.append(cell)
    for offset in range(0, len(cells), 18):
        page = Image.new("RGB", (1215, 1332), "white")
        for i, cell in enumerate(cells[offset : offset + 18]):
            page.paste(cell, (405 * (i % 3), 222 * (i // 3)))
        page.save(folder / f"{'links' if link else 'blind'}-{offset // 18}.jpg", quality=94)


def prepare(folder, prior):
    with ZipFile(BytesIO(checked(ARCHIVE, SOURCE_SHA))) as archive:
        sample = select(archive, prior)
        path = folder / "sample.json"
        with path.open("x", encoding="utf-8") as out:
            json.dump(sample, out, sort_keys=True)
        print(sha256(path.read_bytes()).hexdigest(), sample["screen"])
        print("People", sum(len(r["person"]) for r in sample["rows"]))
        contact(archive, sample["rows"], folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=False)
    prepare(args.folder, dict(history()))
