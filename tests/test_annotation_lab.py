import json
from hashlib import sha256

import pytest
from PIL import Image, ImageDraw

from scripts import annotation_lab as lab


def test_example_yolo_and_id_mapping():
    box = lab.from_corners(1, (80, 30, 160, 70), (400, 250))
    assert lab.encode([box]) == "1 0.300000000 0.200000000 0.200000000 0.160000000\n"
    assert lab.encode([]) == ""


@pytest.mark.parametrize(
    "edges", [(-1, 0, 10, 10), (10, 0, 10, 1), (1, 0, 2, 251), (1, 0, float("nan"), 4)]
)
def test_bad_corners(edges):
    with pytest.raises(ValueError):
        lab.from_corners(1, edges, (400, 250))


def test_unknown_visibility_is_not_absence():
    p = dict(person=[20, 0, 50, 160], head=None, torso=[2, 20, 5, 50, 80])
    assert [b.category for b in lab.manual_boxes([p], (400, 250))] == [0, 2]
    with pytest.raises(ValueError, match="region"):
        lab.manual_boxes([p | {"head": p["torso"]}], (400, 250))


def test_agreement_requires_correct_class_and_unique_match():
    box = lab.from_corners(1, (0, 0, 20, 10), (100, 100))
    half = lab.from_corners(1, (0, 0, 10, 10), (100, 100))
    wrong = lab.from_corners(3, (0, 0, 20, 10), (100, 100))
    assert lab.iou(box, half) == pytest.approx(0.5)
    result = lab.compare([box, half], [box, wrong])
    assert result["manual_only"] == [1] and result["reference_only"] == [1]
    assert lab.compare([box], [half])["pairs"][0]["iou"] == 0.5


@pytest.mark.parametrize(
    "mirror,brightness,scale", [(True, 1, 1), (False, 0.85, 1), (False, 1, 0.9), (True, 1.15, 0.85)]
)
def test_box_tracks_actual_pixels_on_odd_sizes(mirror, brightness, scale):
    image = Image.new("RGB", (401, 251))
    ImageDraw.Draw(image).rectangle((80, 30, 159, 69), fill="white")
    box = lab.from_corners(1, (80, 30, 160, 70), image.size)
    result, boxes = lab.Transform(mirror, brightness, scale).apply(image, [box])
    mask = result.convert("L").point(lambda p: 255 if p > 150 else 0)
    b = boxes[0]
    predicted = (
        (b.x - b.w / 2) * 401,
        (b.y - b.h / 2) * 251,
        (b.x + b.w / 2) * 401,
        (b.y + b.h / 2) * 251,
    )
    assert mask.getbbox() == pytest.approx(predicted, abs=1)
    assert image.getbbox() == (80, 30, 160, 70)
    assert b.category == 1
    if scale == 1 and not mirror:
        assert b == box and image.tobytes() != result.tobytes()


def test_training_policy_repeats_only_with_same_seed_and_epoch():
    assert lab.training_transform(42, 1, 443) == lab.training_transform(42, 1, 443)
    assert lab.training_transform(42, 2, 443) != lab.training_transform(42, 1, 443)
    with pytest.raises(ValueError, match="limits"):
        lab.Transform(scale=1.1).apply(Image.new("RGB", (40, 40)), [])


@pytest.mark.parametrize("split", ["val", "test"])
def test_only_training_files_may_be_opened(split, tmp_path):
    with pytest.raises(ValueError, match="Training only"):
        lab.read_pair(tmp_path, {"split": split})


def test_end_to_end_preserves_sources_and_rejects_overwrite(tmp_path, monkeypatch):
    root = tmp_path / "frozen"
    image = root / "images/train/example.jpg"
    label = root / "labels/train/example.txt"
    image.parent.mkdir(parents=True)
    label.parent.mkdir(parents=True)
    Image.new("RGB", (40, 25)).save(image)
    label.write_bytes(b"0 0.5 0.5 1 1\n")
    row = dict(
        file=image.name,
        split="train",
        row_id=42,
        image_sha256=sha256(image.read_bytes()).hexdigest(),
        label_sha256=sha256(label.read_bytes()).hexdigest(),
    )
    content = json.dumps(row).encode()
    (root / "manifest.jsonl").write_bytes(content)
    monkeypatch.setattr(lab, "MANIFEST_SHA", sha256(content).hexdigest())
    manual = tmp_path / "manual.json"
    out = tmp_path / "result"
    person = dict(person=[0, 0, 40, 25], head=None, torso=None)
    sample = dict(row_id=42, people=[person])
    manual.write_text(json.dumps(dict(canvas=[40, 25], images=[sample])))
    summary = lab.exercise(root, manual, out, 42)
    assert summary["by_class"]["person"] == {"manual": 1, "reference": 1, "matched": 1}
    assert label.read_bytes() == b"0 0.5 0.5 1 1\n"
    assert (out / "42.txt").read_text().startswith("0 ")
    for destination in (out, root / "results"):
        with pytest.raises(ValueError, match="outside"):
            lab.exercise(root, manual, destination, 42)
    label.write_bytes(b"")
    with pytest.raises(ValueError, match="changed"):
        lab.exercise(root, manual, tmp_path / "next", 42)
