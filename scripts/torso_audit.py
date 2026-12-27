"""Create a prediction-blind local contact sheet from frozen validation labels."""

import argparse
import csv
import io
import json
from pathlib import Path

from PIL import Image, ImageDraw

from scripts.error_review import read_frames
from scripts.pilot import checked
from scripts.pilot_charts import NAVY, text
from scripts.selection import SMALL_SHA
from scripts.verify_ppe import MANIFEST_SHA

FIELDS = ["row", "reference", "visibility", "obstruction", "reason"]
REASONS = {
    "sufficient": {"consistent"},
    "insufficient": {"scale", "blur", "occlusion", "crop"},
    "unknown": {"garment", "position", "owner"},
}


def assess(visibility, cues, *, cropped=False, disputed=False, uncertain_position=False):
    """Exercise BR08-BR11 for one torso with independently reviewed evidence."""
    if visibility not in REASONS or not cues <= {"vest", "no_vest"}:
        raise ValueError("Invalid torso evidence")
    if disputed:
        return "inconclusive", "ambiguous_owner"
    if len(cues) > 1:
        return "inconclusive", "conflicting_evidence"
    if cropped:
        return "inconclusive", "region_cropped"
    if uncertain_position:
        return "inconclusive", "uncertain_position"
    if visibility == "insufficient" or (visibility == "unknown" and cues):
        return "inconclusive", "low_visibility"
    if "vest" in cues:
        return "detected", "worn_in_region"
    if "no_vest" in cues:
        return "potentially_missing", "visible_uncovered_torso"
    return "not_detected", "no_qualifying_evidence"


def references(frames):
    return sorted(
        (
            (row, i, box)
            for row, refs, *_ in frames
            for i, box in enumerate(refs)
            if box.category == 4
        ),
        key=lambda item: (item[0]["row_id"], item[1]),
    )


def sheets(root, folder, cases, prefix):
    """Show the original box with context. The frame outside the image is dark."""
    for n, (row, index, box) in enumerate(cases):
        if n % 25 == 0:
            page = Image.new("RGB", (1100, 1000), NAVY)
            draw = ImageDraw.Draw(page)
        data = checked(root / "images/val" / row["file"], row["image_sha256"])
        with Image.open(io.BytesIO(data)) as source:
            w, h = source.size
            x, y, bw, bh = box.x * w, box.y * h, box.w * w, box.h * h
            scale = min(110 / bw, 94 / bh)
            tile = source.transform(
                (218, 174),
                Image.Transform.EXTENT,
                (x - 109 / scale, y - 87 / scale, x + 109 / scale, y + 87 / scale),
                Image.Resampling.BILINEAR,
                fillcolor="#17232a",
            )
        dx, dy = 220 * (n % 5), 200 * ((n // 5) % 5)
        page.paste(tile, (dx, dy + 25))
        label = f"{n + 1:03}   {row['row_id']}/{index}    {bw:.0f} x {bh:.0f} px"
        text(draw, dx + 6, dy + 12, label, 14, "white", True)
        u, v = dx + 109, dy + 112
        a, b = bw * scale / 2 + 1, bh * scale / 2 + 1
        draw.rectangle((u - a, v - b, u + a, v + b), outline="#00ffff")
        if n % 25 == 24 or n == len(cases) - 1:
            page.save(folder / f"{prefix}-{n // 25 + 1}.png")


def read_audit(path, cases):
    expected = [(row["row_id"], i) for row, i, _ in cases]
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        entries = list(reader)
        if reader.fieldnames != FIELDS or len(entries) != len(expected):
            raise ValueError("Incomplete audit")
    results = {}
    for entry, key in zip(entries, expected, strict=True):
        if (int(entry["row"]), int(entry["reference"])) != key or key in results:
            raise ValueError("Unexpected reference order")
        if entry["reason"] not in REASONS.get(entry["visibility"], set()) or entry[
            "obstruction"
        ] not in {"visible", "unclear", "none_seen"}:
            raise ValueError("Invalid visibility review")
        results[key] = entry
    return results


def prepare(root, folder):
    rows = map(json.loads, checked(root / "manifest.jsonl", MANIFEST_SHA).splitlines())
    empty = {str(row["row_id"]): [] for row in rows if row["split"] == "val"}
    record = dict(manifest=MANIFEST_SHA, weights=SMALL_SHA, predictions=empty)
    cases = references(read_frames(root, record, expected_sha=SMALL_SHA))
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "audit.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(FIELDS)
        for row, i, _ in cases:
            writer.writerow([row["row_id"], i, "", "", ""])
    sheets(root, folder, cases, "reference")
    print(len(cases), "references")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    prepare(args.root, args.folder)
