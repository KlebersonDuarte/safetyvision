import numpy as np
import pytest
from PIL import Image, ImageDraw

from safetyvision.association import Detection, review_frame
from safetyvision.selective import crossing, intersection, plan
from scripts.segmentation_report import changes

PERSON = Detection("person", 0.95, (80, 40, 280, 380))
HEAD = Detection("no_helmet", 0.8, (125, 60, 205, 140))
VEST = Detection("vest", 0.6, (105, 160, 235, 260))


def scene():
    return Image.fromarray(np.random.default_rng(57).integers(90, 220, (420, 420), dtype=np.uint8))


def test_no_mask_on_isolated_person_or_low_confidence_neighbor():
    assert plan(scene(), []) == dict(reasons=[], lines={})
    assert not plan(scene(), [PERSON, VEST, Detection("person", 0.249, PERSON.box)])["reasons"]


def test_overlap_is_relative_to_smaller_box_and_not_an_identity():
    assert plan(scene(), [PERSON, Detection("person", 0.25, (250, 60, 320, 140))])["reasons"] == [
        "overlap"
    ]
    assert not plan(scene(), [PERSON, Detection("person", 0.8, (275, 60, 345, 140))])["reasons"]


def test_multiple_cues_only_in_same_region():
    helmet = Detection("helmet", 0.8, HEAD.box)
    assert plan(scene(), [PERSON, HEAD, helmet])["reasons"] == ["multiple_cues"]
    assert not plan(
        scene(), [PERSON, helmet, VEST, Detection("helmet", 0.8, (150, 290, 205, 345))]
    )["reasons"]


@pytest.mark.parametrize("bar", [(157, 0, 172, 420), (0, 90, 420, 110)])
def test_crossing_obstacle_withholds_absence_only(bar):
    image = scene()
    items = [PERSON, HEAD, VEST]
    ImageDraw.Draw(image).rectangle(bar, fill=0)
    route = plan(image, items)
    assert route["reasons"] == ["possible_obstruction"]
    assert review_frame(image, items)["counts"]["flagged_people"] == 1
    frame = review_frame(image, items, obstructions=route["lines"])
    check = frame["reviews"][0]
    assert check["helmet"]["state"] == "inconclusive"
    assert check["helmet"]["reason_code"] == "possible_obstruction"
    assert check["helmet"]["visibility"] == "unknown"
    assert check["helmet"]["withheld_ids"] == frame["unassigned_ids"] == [1]
    assert check["high_visibility_clothing"]["evidence_ids"] == [2]
    assert frame["counts"]["possible_missing_items"] == frame["counts"]["flagged_people"] == 0


def test_edge_cannot_replace_a_conflict_or_block_a_positive():
    helmet = Detection("helmet", 0.8, HEAD.box)
    for items, state in (([PERSON, helmet], "detected"), ([PERSON, helmet, HEAD], "inconclusive")):
        result = review_frame(scene(), items, obstructions={1: [], 2: []})
        check = result["reviews"][0]["helmet"]
        assert check["state"] == state and check["reason_code"] != "possible_obstruction"


@pytest.mark.parametrize("bar", [(120, 0, 131, 420), (160, 65, 180, 125), (0, 300, 419, 312)])
def test_peripheral_background_or_short_stripe_does_not_suppress_head(bar):
    image = scene()
    ImageDraw.Draw(image).rectangle(bar, fill=0)
    assert not plan(image, [PERSON, HEAD])["lines"]


def test_cross_region_continuation_and_crop():
    image = scene()
    ImageDraw.Draw(image).rectangle((119, 0, 131, 419), fill=0)
    torso = Detection("no_vest", 0.9, (125, 125, 210, 230))
    assert plan(image, [PERSON, HEAD, torso])["lines"].keys() == {1, 2}
    assert crossing(image, (1, 1, 50, 50)) is None
    assert crossing(image, (40, 40, 50, 60)) is None
    assert intersection([10, 0, 10, 50], HEAD.box) is None
    with pytest.raises(ValueError):
        plan(image, [Detection("no_vest", 1, (0, 0, 999, 999))])


def test_report_separates_skipped_frames_from_vetoes():
    image = scene()
    items = [PERSON, HEAD]
    output = {}
    for idx in (0, 1):
        if idx:
            ImageDraw.Draw(image).rectangle((157, 0, 172, 420), fill=0)
        route = plan(image, items)
        candidate = review_frame(
            image, items, instances=[] if idx else None, obstructions=route["lines"]
        )
        candidate["routing"] = route
        output[idx] = dict(geometry=review_frame(image, items), selective=candidate)
    entries, counts = changes(output, "selective")
    assert len(entries) == counts["routed"] == counts["state_changes"] == counts["vetoes"] == 1
    assert entries[0]["row"] == 1 and counts["people"] == 2
