"""Integrity checks and prediction-blind sample for the registered internal test."""

import hashlib
import json
from collections import Counter
from io import BytesIO
from pathlib import Path

from PIL import Image

from scripts.pilot import checked
from scripts.prepare_ppe import NAMES, parse_labels
from scripts.verify_ppe import MANIFEST_SHA

ROOT = Path("datasets/construction-ppe/ppe-v1")


def sample(rows):
    ranked = sorted(
        (r for r in rows if r["counts"].get("person", 0)),
        key=lambda r: hashlib.sha256(f"sv11:{r['row_id']}".encode()).digest(),
    )
    groups = set()
    first, rest = [], []
    for row in ranked:
        (rest if row["group"] in groups else first).append(row)
        groups.add(row["group"])
    selected = (first + rest)[:40]
    if len(selected) != 40:
        raise ValueError("Insufficient sample")
    return selected


def verify_rows(entries):
    if len(entries) != 1000 or {r["split"] for r in entries} != {"train", "val", "test"}:
        raise ValueError("Unexpected release")
    for key in ("row_id", "file", "image_sha256"):
        if len({r[key] for r in entries}) != len(entries):
            raise ValueError(f"Duplicate {key}")
    groups = {}
    for r in entries:
        if groups.setdefault(r["group"], r["split"]) != r["split"]:
            raise ValueError("Group crosses splits")
    rows = [r for r in entries if r["split"] == "test"]
    if len(rows) != 105:
        raise ValueError("Incomplete test set")
    return rows


def load(root=ROOT):
    rows = verify_rows(
        list(map(json.loads, checked(root / "manifest.jsonl", MANIFEST_SHA).splitlines()))
    )
    totals = Counter()
    refs = {}
    for r in rows:
        file = Path(r["file"])
        data = checked(root / "images/test" / file, r["image_sha256"])
        with Image.open(BytesIO(data)) as image:
            image.load()
            if image.size != (r["width"], r["height"]) or image.getexif().get(274, 1) != 1:
                raise ValueError("Unexpected image geometry")
        labels = checked(root / "labels/test" / file.with_suffix(".txt"), r["label_sha256"])
        boxes, _ = parse_labels(labels.decode(), sum(r["counts"].values()))
        counts = Counter(NAMES[b.category] for b in boxes)
        if counts != Counter(r["counts"]):
            raise ValueError("Unexpected class counts")
        totals.update(counts)
        refs[r["row_id"]] = boxes
    if [totals[k] for k in NAMES] != [215, 87, 104, 122, 105]:
        raise ValueError("Unexpected test support")
    return rows, refs


LEDGER_SHA = "5191870a8d41f77b979b8be169186464cc43784a478feccd247af04456d9d40a"


def reviews(folder, rows, refs):
    from safetyvision.association import ITEMS
    from scripts.association_report import ledger

    path = folder / "ledger.csv"
    checked(path, LEDGER_SHA)
    entries = ledger(path, refs, allow_unlinked=True)
    expected = {
        (r["row_id"], j, item)
        for r in sample(rows)
        for j, b in enumerate(refs[r["row_id"]])
        if b.category == 0
        for item in ITEMS
    }
    if {(x["row"], x["person"], x["item"]) for x in entries} != expected:
        raise ValueError("Incomplete person sample")
    return entries
