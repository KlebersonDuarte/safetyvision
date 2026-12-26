from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile

import pytest
from PIL import Image

from scripts import prepare_ppe as ppe


@pytest.mark.parametrize(
    "line",
    [
        "5 0.5 0.5 1",
        "5 0.5 0.5 1 1 0",
        "12 0.5 0.5 1 1",
        "-1 0.5 0.5 1 1",
        "2 nan 0.5 1 1",
        "6 0.5 0.5 inf 1",
        "11 0.5 0.5 0 1",
        "5 0.5 0.5 1 -1",
        "0 0.49999 0.5 1 1",
    ],
)
def test_reject_invalid_box(line):
    with pytest.raises(ValueError):
        ppe.parse_box(line)


def test_five_class_order_and_background():
    boxes, clipped = ppe.parse_labels(
        "\n".join(f"{c} 0.5 0.5 1 1" for c in (5, 0, 2, 6, 11, 10)), 6
    )
    assert [b.yolo().split()[0] for b in boxes if b.category in ppe.CLASS_MAP] == list("01234")
    assert not clipped
    assert ppe.parse_labels("", 0) == ([], 0)


def test_rounding_tolerance():
    box, clipped = ppe.parse_box("5 0.499995 0.5 1 1")
    assert clipped
    assert box.x - box.w / 2 == pytest.approx(0)
    assert box.x + box.w / 2 == pytest.approx(0.999995)


def test_duplicate_and_missing_labels():
    line = "5 0.5 0.5 1 1"
    with pytest.raises(ValueError, match="Duplicate"):
        ppe.parse_labels(f"{line}\n{line}", 2)
    with pytest.raises(ValueError, match="count"):
        ppe.parse_labels(line, 2)


def test_validate_decoded_dimensions_and_hash():
    data = BytesIO()
    Image.new("RGB", (32, 16)).save(data, "JPEG")
    raw = data.getvalue()
    row = {"sha256": sha256(raw).hexdigest(), "height": 16}
    assert ppe.check_image(raw, row)[0] == (32, 16)
    with pytest.raises(ValueError, match="checksum"):
        ppe.check_image(raw[:-2], row)
    with pytest.raises(ValueError, match="size"):
        ppe.check_image(raw, row | {"width": 33})


def test_related_scenes_never_cross_splits():
    rows = [{"split": "train"} for _ in range(1000)]
    for i in (190, 215, 314, 339):
        rows[i]["split"] = "val"
    plan = ppe.split_plan(rows)
    assert plan[63] == plan[190] == plan[280] == ("test", "site_entrances")
    assert plan[215] == plan[230] == ("val", "concrete_facade")
    assert plan[314] == plan[339]
    assert all(len({plan[i] for i in ids}) == 1 for ids in ppe.SCENES.values())
    assert all(new[0] != "train" for r, new in zip(rows, plan, strict=True) if r["split"] == "val")


def test_no_unverified_archive_or_overwrite(tmp_path):
    archive = tmp_path / "source.zip"
    archive.write_bytes(b"untrusted")
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="SHA-256"):
        ppe.prepare(archive, out)
    assert not out.exists()
    out.mkdir()
    with pytest.raises(FileExistsError):
        ppe.prepare(archive, out)


def test_failed_conversion_leaves_no_partial_files(tmp_path, monkeypatch):
    archive = tmp_path / "source.zip"
    with ZipFile(archive, "w") as z:
        z.writestr("construction-ppe/manifest.jsonl", "")
    monkeypatch.setattr(ppe, "ARCHIVE_SHA", sha256(archive.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="split"):
        ppe.prepare(archive, tmp_path / "out")
    assert list(tmp_path.iterdir()) == [archive]
