import hashlib
import json

import pytest

from scripts import validation_predictions
from scripts.error_review import analyze, detection, match, read_frames
from scripts.prepare_ppe import Box

HEAD = Box(3, 0.5, 0.5, 0.2, 0.2)
HELMET = Box(1, 0.5, 0.5, 0.2, 0.2)
ROW = {"row_id": 22, "file": "source-a.jpg", "width": 640, "height": 480}


def test_class_swap_is_one_event_but_two_errors():
    review = analyze([(ROW, [HEAD], [HELMET], [0.75])], 0.25)
    assert review["matrix"][3][1] == 1
    assert review["counts"] == {"tp": 0, "fp": 1, "fn": 1}
    assert len(review["events"]) == 1


def test_same_class_precedes_better_overlapping_wrong_class():
    offset = Box(3, 0.52, 0.5, 0.2, 0.2)
    result = match([HEAD], [HELMET, offset])
    assert result[0][:2] == (0, 1)
    assert result[1] == (None, 0, None)


def test_duplicate_box_and_low_confidence_candidate_are_not_double_counted():
    distant = Box(1, 0.15, 0.5, 0.2, 0.2)
    frames = [(ROW, [HEAD, distant], [HEAD, HEAD, distant], [0.25, 0.8, 0.24])]
    result = analyze(frames, 0.25)
    assert result["counts"] == {"tp": 1, "fp": 1, "fn": 1}
    assert result["matrix"][5][3] == result["matrix"][1][5] == 1
    assert result["events"][1][-1] == [2, 1.0]
    assert analyze(frames, 0.1)["counts"] == {"tp": 2, "fp": 1, "fn": 0}


def test_empty_and_small_regions():
    tiny = Box(0, 0.25, 0.25, 0.01, 0.1)
    frames = [(ROW, [tiny], [], []), (ROW, [], [HELMET], [0.8]), (ROW, [], [], [])]
    review = analyze(frames, 0.25)
    assert review["matrix"][5][5] == 0
    assert review["counts"] == {"tp": 0, "fn": 1, "fp": 1}
    assert review["size"]["small"]["total"] == 1
    assert review["family"]["source"]["matched"] == 0


def test_low_iou_leaves_both_unmatched():
    other = Box(3, 0.6, 0.5, 0.2, 0.2)
    assert match([HEAD], [other]) == [(0, None, None), (None, 0, None)]


def test_half_overlap_is_accepted():
    ref = Box(0, 0.5, 0.5, 0.5, 0.5)
    pred = Box(0, 0.5, 0.5, 0.25, 0.5)
    assert match([ref], [pred]) == [(0, 0, 0.5)]


@pytest.mark.parametrize(
    "raw",
    [
        [0, 0.9, 0, 0, 0, 10],
        [5, 0.8, 0, 0, 1, 1],
        [1, float("nan"), 1, 1, 4, 4],
        [1, 0.8, 0, 0, 11, 10],
    ],
)
def test_invalid_prediction(raw):
    with pytest.raises(ValueError):
        detection(raw, 10, 10)


def test_stage_never_opens_train_or_test(tmp_path, monkeypatch):
    digest = hashlib.sha256(b"data").hexdigest()
    rows = [
        {
            "file": "sample.jpg",
            "row_id": 1,
            "split": split,
            "image_sha256": digest,
            "label_sha256": digest,
        }
        for split in ("test", "val", "train")
    ]
    index = "\n".join(map(json.dumps, rows)).encode()
    monkeypatch.setattr(validation_predictions, "MANIFEST_SHA", hashlib.sha256(index).hexdigest())
    (tmp_path / "manifest.jsonl").write_bytes(index)
    for part, name in [("images", "sample.jpg"), ("labels", "sample.txt")]:
        target = tmp_path / part / "val" / name
        target.parent.mkdir(parents=True)
        target.write_bytes(b"data")
    output = tmp_path / "staged"
    assert validation_predictions.stage_validation(tmp_path, output) == {"sample.jpg": 1}
    assert [p.name for p in (output / "images").iterdir()] == ["val"]


def test_wrong_checkpoint_rejected_before_reading_dataset(tmp_path):
    with pytest.raises(ValueError, match="Mismatched"):
        read_frames(tmp_path, {"weights": "other"})
