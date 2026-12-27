import numpy as np
import pytest
from PIL import Image

from safetyvision.association import ITEMS, Detection, combined_coverage, review_frame


def test_union_clips_both_axes_and_counts_intersections_once():
    target = (0, 0, 10, 10)
    left = (-2, -4, 4, 6)
    right = (2, 4, 12, 12)
    assert combined_coverage(target, [left, left, right, (10, 0, 12, 4)]) == pytest.approx(0.68)
    assert combined_coverage(target, []) == 0


def test_two_partial_blockers_and_no_double_counting():
    items = [person(120), head(120, "no_helmet"), person(45), person(195)]
    assert review_frame(scene(), items)["counts"]["flagged_people"] == 1
    frame = review_frame(scene(), items, guarded=True)
    check = frame["reviews"][0]["helmet"]
    assert (check["state"], check["signal"]) == ("inconclusive", "crowding")
    assert frame["counts"]["flagged_people"] == 0
    assert frame["unassigned_ids"] == [1]
    items[3] = items[2]
    assert review_frame(scene(), items, guarded=True)["counts"]["flagged_people"] == 1


def test_competing_candidate_outside_tie_margin():
    items = [person(), person(83), Detection("helmet", 0.99, (70, 30, 120, 70)), torso()]
    assert review_frame(scene(), items)["reviews"][0]["helmet"]["state"] == "detected"
    frame = review_frame(scene(), items, guarded=True)
    for review in frame["reviews"]:
        assert review["helmet"]["reason_code"] == "ambiguous_owner"
        assert review["helmet"]["withheld_ids"] == [2]
    assert frame["reviews"][0]["high_visibility_clothing"]["evidence_ids"] == [3]


def test_separate_same_class_cues_are_not_confirmation():
    items = [person(), head(), Detection("helmet", 0.95, (96, 20, 118, 60))]
    result = review_frame(scene(), items, guarded=True)
    assert result["reviews"][0]["helmet"]["reason_code"] == "ambiguous_owner"
    assert result["unassigned_ids"] == [1, 2]


@pytest.mark.parametrize("shift, expected", [(10, "detected"), (30, "inconclusive")])
def test_overlapping_helmets_require_duplicate_support(shift, expected):
    items = [person(), head(), head(20 + shift)]
    assert review_frame(scene(), items, guarded=True)["reviews"][0]["helmet"]["state"] == expected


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


def test_missing_person_counts_as_a_missed_absence():
    from scripts.association_report import score

    record = dict(
        row=10,
        person=0,
        item="helmet",
        cue=1,
        expected="potentially_missing",
        visibility="sufficient",
    )
    scores = score([record], {10: dict(links={}, reviews=[], mode="whole")})
    assert scores["missed_absences"] == scores["missed_person_items"] == 1
    assert scores["abstentions"] == 0


def test_owner_is_separate_from_equipment_class():
    from scripts.association_report import align, evaluate
    from scripts.prepare_ppe import Box

    ref = Box(1, 0.5, 0.25, 0.1, 0.1)
    assert align([ref], [Box(3, 0.5, 0.25, 0.1, 0.1)]) == {0: 0}
    case = dict(person=0, item="helmet", cue=1)
    frame = review_frame(scene(), [person(), person(260), head(260)])
    frame["links"] = {0: 0, 1: 2}
    assert evaluate(case, frame)["ownership"] == "wrong_owner"


def test_reject_duplicate_reference_owner(tmp_path):
    from scripts.association_report import ledger
    from scripts.prepare_ppe import Box

    path = tmp_path / "controls.csv"
    path.write_text(
        "row,person,item,cue,state,visibility\n"
        "2,0,helmet,2,detected,sufficient\n2,1,helmet,2,detected,sufficient\n"
    )
    refs = [Box(i, 0.5, 0.5, 0.1, 0.1) for i in [0, 0, 1]]
    with pytest.raises(ValueError, match="ownership"):
        ledger(path, {2: refs})
