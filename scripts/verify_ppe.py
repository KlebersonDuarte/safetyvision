"""Verify the frozen local split against its digest and the actual YOLO reader."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

MANIFEST_SHA = "137cf2de3eaa14f755bc4d368686a1a542218ae37d47d38162a7afa48a83e82d"


def verify(root):
    from ultralytics.data.utils import check_det_dataset, verify_image_label

    manifest = (root / "manifest.jsonl").read_bytes()
    if sha256(manifest).hexdigest() != MANIFEST_SHA:
        raise ValueError("Unexpected v1 manifest")
    dataset = check_det_dataset(root / "data.yaml", autodownload=False)
    names = ["person", "helmet", "vest", "no_helmet", "no_vest"]
    if dataset["names"] != dict(enumerate(names)):
        raise ValueError("Unexpected class order")

    counts = Counter()
    files = set()
    groups = {}
    for line in manifest.splitlines():
        row = json.loads(line)
        split, group = row["split"], row["group"]
        if groups.setdefault(group, split) != split:
            raise ValueError("Scene group spans splits")
        image = root / "images" / split / row["file"]
        label = root / "labels" / split / (image.stem + ".txt")
        if Path(dataset[split]) != image.parent:
            raise ValueError("Incorrect split directory")
        files.update((image, label))
        for path, key in [(image, "image_sha256"), (label, "label_sha256")]:
            if sha256(path.read_bytes()).hexdigest() != row[key]:
                raise ValueError(f"File changed at manifest row {row['row_id']}")

        args = (str(image), str(label), "", False, len(names), 0, 0, False)
        _, boxes, _, _, _, missing, found, empty, corrupt, message = verify_image_label(args)
        if missing or not found or corrupt or message:
            raise ValueError(f"YOLO rejected manifest row {row['row_id']}")
        if Counter(names[int(box[0])] for box in boxes) != row["counts"]:
            raise ValueError("Unexpected YOLO labels")
        counts[split] += 1
        counts["boxes"] += len(boxes)
        counts["backgrounds"] += empty

    actual = {
        p for folder in ("images", "labels") for p in (root / folder).rglob("*") if p.is_file()
    }
    if files != actual:
        raise ValueError("Unlisted files in image or label directories")
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    verify(parser.parse_args().root.resolve())
