import numpy as np
import pytest
from PIL import Image

from safetyvision.association import ITEMS, Detection, review_frame


def scene():
    return Image.fromarray(np.random.default_rng(11).integers(0, 256, (420, 640), dtype=np.uint8))


def person(x=20, y=20):
    return Detection("person", 0.9, (x, y, x + 100, y + 300))


def head(x=20, label="helmet"):
    return Detection(label, 0.25, (x + 25, 25, x + 75, 80))


def torso(x=20, label="vest"):
    return Detection(label, 0.95, (x + 10, 104, x + 90, 190))


def test_worked_example_and_frame_local_counts():
    items = [
        person(),
        head(),
        torso(label="no_vest"),
        person(180),
        head(180, "no_helmet"),
        torso(180, "no_vest"),
        person(380, 0),
    ]
    output = review_frame(scene(), items)
    assert review_frame(scene(), items) == output
    counts = output["counts"]
    assert (output["people_count"], counts["flagged_people"], counts["possible_missing_items"]) == (
        3,
        2,
        3,
    )
    assert all(sum(v.values()) == 3 for v in counts["by_equipment"].values())
    a, b, c = output["reviews"]
    assert a["helmet"]["evidence_ids"] == [1]
    assert b["helmet"]["reason_code"] == "visible_uncovered_head"
    assert c["helmet"]["reason_code"] == "region_cropped"
    assert c["high_visibility_clothing"]["state"] == "not_detected"


def test_empty_frame_and_people_only():
    assert review_frame(scene(), [])["counts"]["flagged_people"] == 0
    missing = review_frame(scene(), [head()])
    assert missing["reviews"] == [] and missing["unassigned_ids"] == [0]
    baseline = review_frame(scene(), [person()], capability="people_only")
    assert baseline["people_count"] == 1
    assert baseline["counts"] is baseline["reviews"] is None


@pytest.mark.parametrize("cue", [head(), torso()])
def test_close_owners_and_conflict_do_not_promote_a_cue(cue):
    item = next(k for k, v in ITEMS.items() if cue.label in v)
    disputed = review_frame(scene(), [person(), person(25), cue])
    for review in disputed["reviews"]:
        assert review[item]["reason_code"] == "ambiguous_owner"
        assert review[item]["evidence_ids"] == []
        assert review[item]["withheld_ids"] == [2]
    opposite = Detection("no_" + cue.label, 0.99, cue.box)
    conflict = review_frame(scene(), [person(), cue, opposite])
    assert conflict["reviews"][0][item]["reason_code"] == "conflicting_evidence"
    assert conflict["counts"]["flagged_people"] == 0


def test_cropped_head_does_not_block_torso():
    review = review_frame(scene(), [person(y=0), head(), torso()])["reviews"][0]
    assert review["helmet"]["state"] == "inconclusive"
    assert review["high_visibility_clothing"]["state"] == "detected"


def test_off_body_items_and_low_scores():
    carried = Detection("helmet", 0.99, (60, 235, 100, 278))
    shelf = Detection("helmet", 0.85, (435, 40, 490, 83))
    low = Detection("no_helmet", 0.24999, head().box)
    result = review_frame(scene(), [person(), carried, shelf, low])
    assert result["reviews"][0]["helmet"]["state"] == "not_detected"
    assert result["unassigned_ids"] == [1, 2]


def test_weak_position_and_crowding():
    weak = Detection("helmet", 0.81, (5, 2, 130, 222))
    assert (
        review_frame(scene(), [person(), weak])["reviews"][0]["helmet"]["reason_code"]
        == "uncertain_position"
    )
    result = review_frame(scene(), [person(), person(68), head()])
    assert result["reviews"][0]["helmet"]["signal"] == "crowding"
    assert result["counts"]["flagged_people"] == 0


@pytest.mark.parametrize(
    "source,box,signal",
    [
        (Image.new("L", (640, 420), 160), head(), "low_contrast"),
        (scene(), Detection("no_helmet", 0.9, (70, 30, 79, 46)), "scale"),
        (Image.fromarray(np.tile(np.arange(640, dtype=np.uint8), (420, 1))), head(), "low_detail"),
    ],
)
def test_insufficient_pixels(source, box, signal):
    check = review_frame(source, [person(), box])["reviews"][0]["helmet"]
    assert (check["signal"], check["state"]) == (signal, "inconclusive")


@pytest.mark.parametrize(
    "invalid",
    [
        Detection("unknown", 0.9, head().box),
        Detection("person", float("nan"), head().box),
        Detection("helmet", 0.4, (20, 30, 19, 40)),
        Detection("person", 0.2, (1, 1, 641, 41)),
    ],
)
def test_invalid_frame_fails(invalid):
    with pytest.raises(ValueError):
        review_frame(scene(), [invalid])


@pytest.mark.parametrize("cutoff", [-0.01, 1.01, float("nan")])
def test_invalid_cutoff(cutoff):
    with pytest.raises(ValueError):
        review_frame(scene(), [], cutoff=cutoff)
