"""Rank possible repeated viewpoints for local review. Never reassign a split."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from prepare_ppe import NAMES


# Compare low-frequency image structure, independently of repeated local details.
def global_candidates(thumbnails):
    coefficients = np.array([cv2.dct(x)[:8, :8].ravel()[1:] for x in thumbnails])
    bits = coefficients > np.median(coefficients, axis=1, keepdims=True)
    signs = bits.astype(np.int16) * 2 - 1
    distances = (63 - signs @ signs.T) // 2
    return {
        (int(i), int(j)): int(distances[i, j])
        for i, j in zip(*np.where(np.triu(distances <= 12, 1)), strict=True)
    }


def local_candidates(features):
    # Count close local feature matches to other frames, not matches within one image.
    owners = np.repeat(np.arange(len(features)), [len(f) for f in features])
    data = np.concatenate(features)
    index = cv2.flann_Index(data, dict(algorithm=1, trees=4))
    votes = Counter()
    for start in range(0, len(data), 2000):
        neighbors, distances = index.knnSearch(
            data[start : start + 2000], 4, params=dict(checks=60)
        )
        for offset, matches in enumerate(neighbors):
            first = int(owners[start + offset])
            for k, match in enumerate(matches):
                second = int(owners[match])
                if first != second:
                    if distances[offset, k] < 0.15:
                        votes[tuple(sorted((first, second)))] += 1
                    break
    return {pair: n for pair, n in votes.items() if n >= 8}


def review(root):
    manifest = (root / "manifest.jsonl").read_bytes()
    if (
        sha256(manifest).hexdigest()
        != json.loads((root / "audit.json").read_bytes())["manifest_sha256"]
    ):
        raise ValueError("Manifest changed")
    rows = list(map(json.loads, manifest.splitlines()))
    cv2.setNumThreads(2)
    cv2.setRNGSeed(42)
    detector = cv2.SIFT_create(nfeatures=160)
    thumbnails, features = [], []
    tiny = Counter()
    for row in rows:
        path = root / "images" / row["split"] / row["file"]
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("Unexpected file location")
        with Image.open(path) as image:
            image.draft("L", (256, 256))
            thumbnails.append(np.array(image.convert("L").resize((32, 32)), dtype=np.float32))
        with Image.open(path) as image:
            image.draft("L", (350, 350))
            image.thumbnail((512, 512))
            _, desc = detector.detectAndCompute(np.array(image.convert("L")), None)
        if desc is None:
            desc = np.empty((0, 128), dtype=np.float32)
        features.append(np.sqrt(desc / (desc.sum(axis=1, keepdims=True) + 1e-6)))
        labels = root / "labels" / row["split"] / (path.stem + ".txt")
        scale = 640 / max(row["width"], row["height"])
        for line in labels.read_text().splitlines():
            c, _, _, w, h = line.split()
            if min(float(w) * row["width"], float(h) * row["height"]) * scale < 8:
                tiny[NAMES[int(c)]] += 1

    global_hits = global_candidates(thumbnails)
    local_hits = local_candidates(features)
    pairs = []
    for i, j in sorted(global_hits.keys() | local_hits.keys()):
        pairs.append(
            dict(
                rows=[i, j],
                distance=global_hits.get((i, j)),
                votes=local_hits.get((i, j)),
                original_cross=rows[i]["original_split"] != rows[j]["original_split"],
                prepared_cross=rows[i]["split"] != rows[j]["split"],
            )
        )
    return dict(short_side_under_8_at_640=tiny, candidates=pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(review(parser.parse_args().root), indent=2))
