"""Build a disjoint CHVG development extension and inspect historical misses offline."""

import argparse
import json
from collections import Counter
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageDraw

from safetyvision.association import Detection
from safetyvision.pose import overlap
from scripts.external_review import CAPTURE_SHA, SAMPLE_SHA, links, missed_reason
from scripts.external_sample import ARCHIVE, COUNT, SOURCE_SHA, contact, scene, select
from scripts.holdout import ROOT
from scripts.pilot import checked
from scripts.pilot_charts import NAVY, text
from scripts.verify_ppe import MANIFEST_SHA

HISTORY_SHA = "41bbebc450d6ba69dfc75b13a1a8cfbdb32058c5c38ecd2586d53f53e98cb797"
DEVELOPMENT_COUNT = 96
REVIEW_COUNT = 24


def extension(sample, old):
    rows = sample["rows"]
    if len(rows) != COUNT + DEVELOPMENT_COUNT or rows[:COUNT] != old:
        raise ValueError("Expected the frozen sample as an exact prefix")
    if len({r["sha"] for r in rows}) != len(rows):
        raise ValueError("Repeated image")
    return rows[COUNT:]


def inspect(archive, rows, record, folder):
    tiles = []
    misses = []
    for row in rows:
        idx = row["row_id"]
        det = [Detection(**d) for d in record["frames"][str(idx)]]
        matched = links(row, det)
        people = [d.box for d in det if d.label == "person"]
        marked = scene(archive, row)
        draw = ImageDraw.Draw(marked)
        for box in people:
            draw.rectangle(box, outline="#00dbff", width=4)
        missing = 0
        for j, rect in enumerate(row["person"]):
            if j in matched:
                continue
            missing += 1
            reason = missed_reason(rect, people)
            best = max((overlap(rect, p) for p in people), default=0)
            misses.append(dict(row=idx, person=j, reason=reason, iou=best))
            draw.rectangle(rect, outline="#ff7615", width=5)
        if missing:
            tile = Image.new("RGB", (320, 350), NAVY)
            tile.paste(marked.resize((320, 320)), (0, 30))
            text(
                ImageDraw.Draw(tile),
                10,
                14,
                f"Scene {idx:02d}    /    Unmatched {missing}",
                16,
                "white",
                True,
            )
            tiles.append(tile)
    for n in range(0, len(tiles), 12):
        page = Image.new("RGB", (1280, 1050), "white")
        for j, tile in enumerate(tiles[n : n + 12]):
            page.paste(tile, (320 * (j % 4), 350 * (j // 4)))
        page.save(folder / f"misses-{n // 12}.jpg", quality=95)
    print(len(tiles), Counter(m["reason"] for m in misses))
    (folder / "misses.json").write_text(json.dumps(misses, indent=2))


def prepare(folder, previous):
    old = json.loads(checked(previous / "sample.json", SAMPLE_SHA))["rows"]
    record = json.loads(checked(previous / "gpu.json", CAPTURE_SHA))
    hashes = json.loads(checked(previous / "history.json", HISTORY_SHA))
    manifest = map(json.loads, checked(ROOT / "manifest.jsonl", MANIFEST_SHA).splitlines())
    prior = dict(zip((r["image_sha256"] for r in manifest), hashes, strict=True))
    folder.mkdir(parents=True, exist_ok=False)
    with ZipFile(BytesIO(checked(ARCHIVE, SOURCE_SHA))) as archive:
        inspect(archive, old, record, folder)
        sample = select(archive, prior, count=COUNT + DEVELOPMENT_COUNT)
        rows = extension(sample, old)
        (folder / "development.json").write_text(json.dumps(rows, sort_keys=True))
        images = folder / "images"
        images.mkdir()
        for row in rows:
            (images / f"{row['row_id']}.jpg").write_bytes(archive.read(row["member"]))
        contact(archive, rows[:REVIEW_COUNT], folder)
        print(sample["screen"], sum(len(r["person"]) for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    prepare(args.folder, Path("runs/external-01"))
