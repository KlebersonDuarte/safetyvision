"""Select an untouched suffix of the registered CHVG order without inference."""

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from scripts.external_review import SAMPLE_SHA
from scripts.external_sample import ARCHIVE, COUNT, SOURCE_SHA, contact, select
from scripts.holdout import ROOT
from scripts.people_benchmark import DEV_SHA
from scripts.people_sample import DEVELOPMENT_COUNT, HISTORY_SHA
from scripts.pilot import checked
from scripts.verify_ppe import MANIFEST_SHA

COUNT_NEW = 64
USED = COUNT + DEVELOPMENT_COUNT


def suffix(rows, consumed):
    if len(consumed) != USED or len(rows) != USED + COUNT_NEW or rows[:USED] != consumed:
        raise ValueError("Different selection or previous cohort")
    if len({r["sha"] for r in rows}) != len(rows):
        raise ValueError("Repeated scene")
    return rows[USED:]


def prepare(folder):
    external = Path("runs/external-01")
    first = json.loads(checked(external / "sample.json", SAMPLE_SHA))["rows"]
    dev = json.loads(checked(Path("runs/people-01/development.json"), DEV_SHA))
    fingerprints = json.loads(checked(external / "history.json", HISTORY_SHA))
    manifest = map(json.loads, checked(ROOT / "manifest.jsonl", MANIFEST_SHA).splitlines())
    prior = dict(zip((r["image_sha256"] for r in manifest), fingerprints, strict=True))
    with ZipFile(BytesIO(checked(ARCHIVE, SOURCE_SHA))) as archive:
        sample = select(archive, prior, count=USED + COUNT_NEW)
        rows = suffix(sample["rows"], first + dev)
        folder.mkdir(parents=True, exist_ok=False)
        images = folder / "images"
        images.mkdir()
        for row in rows:
            (images / f"{row['row_id']}.jpg").write_bytes(archive.read(row["member"]))
        # The GPU worker needs only frame numbers and byte digests.
        capture = [dict(row_id=r["row_id"], sha=r["sha"]) for r in rows]
        for name, data in (("reference", rows), ("frames", capture)):
            raw = json.dumps(data, sort_keys=True).encode()
            (folder / f"{name}.json").write_bytes(raw)
            print(name, sha256(raw).hexdigest())
        print(sample["screen"], sum(len(r["person"]) for r in rows))
        contact(archive, rows, folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    prepare(parser.parse_args().folder)
