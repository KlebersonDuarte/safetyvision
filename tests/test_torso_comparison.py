from copy import deepcopy

import pytest

from safetyvision.association import Detection
from scripts.selection import SMALL_SHA
from scripts.torso_comparison import (
    CLOTHING,
    center_guard,
    conflict_iou,
    shared_guard,
    verify,
)
from scripts.torso_training import ARMS, RECIPE
from scripts.verify_ppe import MANIFEST_SHA


def review(state="detected", ids=(0, 1), region=(0, 0, 100, 100)):
    return {
        "helmet": {"state": "detected"},
        CLOTHING: dict(state=state, region=region, evidence_ids=list(ids), withheld_ids=[]),
    }


def test_only_class_weight_exponent_changes_and_mismatched_runs_are_rejected():
    for arm in ARMS:
        record = dict(
            status="complete",
            source=SMALL_SHA,
            manifest=MANIFEST_SHA,
            arm=arm,
            recipe=dict(RECIPE, cls_pw=ARMS[arm]),
            history=[{}] * 4,
            class_weights=[1.0] * 4 + [1.0 if arm == "uniform" else 1.4],
        )
        verify(record, arm)
        for invalid in (
            dict(status="starting"),
            dict(source="different"),
            dict(manifest="other"),
            dict(history=[]),
            dict(recipe=dict(record["recipe"], seed=11)),
            dict(class_weights=[1.0] * 4 + [0.5]),
        ):
            with pytest.raises(ValueError):
                verify(dict(record, **invalid), arm)


def test_original_must_be_pinned():
    record = dict(
        status="complete",
        source=SMALL_SHA,
        manifest=MANIFEST_SHA,
        arm="original",
        recipe={},
        selected=SMALL_SHA,
    )
    verify(record, "original")
    with pytest.raises(ValueError):
        verify(dict(record, selected="another checkpoint"), "original")


def test_center_keeps_single_aligned_positive_despite_lower_score():
    detections = [
        Detection("vest", 0.95, (10, 2, 55, 30)),
        Detection("vest", 0.3, (25, 32, 80, 85)),
    ]
    original = review()
    before = deepcopy(original)
    result = center_guard([original], detections)[0]
    assert center_guard([original], detections, positive_only=True) == [result]
    assert original == before
    assert result["helmet"] == before["helmet"]
    assert result[CLOTHING]["evidence_ids"] == [1]
    assert result[CLOTHING]["withheld_ids"] == [0]
    assert result[CLOTHING]["state"] == "detected"


@pytest.mark.parametrize(
    ("state", "first", "second"),
    [
        ("potentially_missing", (0, 0, 35, 30), (25, 35, 80, 85)),
        ("detected", (0, 0, 35, 30), (65, 40, 95, 90)),
        ("detected", (5, 5, 55, 55), (45, 45, 95, 95)),
    ],
)
def test_center_abstains_on_separated_negative_or_nonunique_positive(state, first, second):
    label = "vest" if state == "detected" else "no_vest"
    detections = [Detection(label, 0.8, box) for box in (first, second)]
    result = center_guard([review(state)], detections)[0][CLOTHING]
    assert result["state"] == "inconclusive"
    assert result["reason_code"] == "ambiguous_owner"
    assert result["evidence_ids"] == []
    assert result["withheld_ids"] == [0, 1]


def test_positive_only_does_not_change_existing_negative_evidence():
    boxes = [Detection("no_vest", 0.8, b) for b in [(5, 5, 55, 55), (45, 45, 95, 95)]]
    source = review("potentially_missing")
    assert center_guard([source], boxes, positive_only=True) == [source]
    assert center_guard([source], boxes)[0][CLOTHING]["state"] == "inconclusive"


def test_overlapping_duplicates_at_boundary_are_preserved():
    boxes = [Detection("vest", 0.7, b) for b in [(0, 0, 100, 100), (0, 0, 50, 100)]]
    assert center_guard([review()], boxes) == [review()]


def test_shared_guard_withholds_at_coverage_boundary_without_reassignment():
    cue = Detection("no_vest", 0.9, (0, 0, 100, 100))
    source = review("potentially_missing", (0,))
    other = review("not_detected", (), (40, 0, 140, 100))
    first, second = shared_guard([source, other], [cue])
    assert first[CLOTHING]["state"] == "inconclusive"
    assert first[CLOTHING]["withheld_ids"] == [0]
    assert second == other
    other[CLOTHING]["region"] = (41, 0, 141, 100)
    assert shared_guard([source, other], [cue]) == [source, other]


def test_opposite_cues_stay_inconclusive_for_both_guards():
    boxes = [Detection("vest", 0.26, (5, 5, 95, 95)), Detection("no_vest", 0.99, (5, 5, 95, 95))]
    conflict = review("inconclusive", ())
    conflict[CLOTHING].update(reason_code="conflicting_evidence", withheld_ids=[0, 1])
    assert conflict_iou(conflict[CLOTHING], boxes) == 1
    for rule in (shared_guard, center_guard):
        assert rule([conflict], boxes) == [conflict]
