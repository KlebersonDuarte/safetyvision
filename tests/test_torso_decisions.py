import pytest
from PIL import Image

from scripts.torso_crops import ABSENT, CLOTHING, predict, targets
from scripts.torso_decisions import (
    POLICIES,
    decide,
    head_risk,
    inspect_crop,
    project,
    review,
    score,
)


def frame(state="not_detected", signal="no_cue"):
    item = dict(state=state, signal=signal, region=[10, 15, 70, 75])
    return dict(
        boxes=[[0, 0.8, 10, 5, 70, 95]],
        reviews=[{"person_detection_id": 0, CLOTHING: item}],
    )


def test_selects_only_missing_cues_and_possible_absences_with_usable_regions():
    assert targets(frame(), 100, 100) == {"0": [0, 3, 82, 87]}
    assert targets(frame(ABSENT, "screen_passed"), 80, 80) == {"0": [0, 3, 80, 80]}
    assert not targets(frame("detected", "screen_passed"), 100, 100)
    assert not targets(frame("inconclusive"), 100, 100)
    assert not targets(frame(signal="crowding"), 100, 100)
    assert predict(None, {}, None) == {}
    with pytest.raises(ValueError):
        targets(frame(), 40, 40)


def test_crop_coordinates_and_input_validation():
    box = [2, 3, 40, 42, 0.25, 2]
    crop = dict(rect=[10, 20, 60, 70], boxes=[box])
    assert list(project(crop)) == [(2, (12, 23, 50, 62))]
    for k, value in enumerate([-1, 43, 51, 3, float("nan"), 1]):
        bad = box.copy()
        bad[k] = value
        with pytest.raises(ValueError):
            list(project(dict(crop, boxes=[bad])))


def test_ambiguous_crop_cannot_identify_clothing_or_confirm_absence():
    data = frame()
    data["boxes"].append([0, 0.9, 12, 7, 72, 97])
    data["reviews"].append(dict(data["reviews"][0], person_detection_id=1))
    crop = dict(rect=[0, 3, 82, 87], boxes=[[20, 20, 60, 55, 0.81, 2]])
    assert inspect_crop(None, data, 0, crop) == {"uncertain"}
    with pytest.raises(ValueError):
        review(Image.new("RGB", (100, 100)), data, {})


def test_low_detail_crop_and_unrelated_person_are_not_positive_evidence():
    image = Image.new("RGB", (100, 100))
    crop = dict(rect=[0, 3, 82, 87], boxes=[[20, 20, 60, 55, 0.81, 2]])
    assert inspect_crop(image, frame(), 0, crop) == {"uncertain"}
    crop["boxes"] = [[70, 10, 81, 30, 0.9, 2]]
    assert not inspect_crop(image, frame(), 0, crop)


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("cues", [None, set(), {"no_vest"}, {"vest"}, {"vest", "no_vest"}])
def test_no_policy_can_issue_a_new_absence_or_resolve_an_uncertain_owner(policy, cues):
    for state in ("inconclusive", "detected"):
        assert decide(state, cues, policy) == state
    assert decide("not_detected", cues, policy) != ABSENT
    if policy == "baseline":
        assert decide(ABSENT, cues, policy) == ABSENT


def test_confirmation_reduces_coverage_and_preserves_conflicts_as_unknown():
    assert decide(ABSENT, set(), "recover") == ABSENT
    assert decide(ABSENT, set(), "confirm") == "inconclusive"
    assert decide(ABSENT, {"no_vest"}, "confirm") == ABSENT
    assert decide(ABSENT, {"uncertain", "no_vest"}, "confirm") == "inconclusive"
    for policy in ("confirm", "recover"):
        assert decide(ABSENT, {"vest"}, policy) == "inconclusive"
        assert decide("not_detected", {"vest"}, policy) == "detected"
        assert decide("not_detected", {"vest", "no_vest"}, policy) == "not_detected"
    with pytest.raises(ValueError):
        decide(ABSENT, set(), "invalid")


def test_metrics_keep_unmatched_uncertain_and_wrong_presence_separate():
    entries = [
        dict(expected=state, baseline=result)
        for state, result in [
            ("detected", ABSENT),
            (ABSENT, ABSENT),
            (ABSENT, "missed_person"),
            ("inconclusive", ABSENT),
            (ABSENT, "detected"),
            ("detected", "detected"),
        ]
    ]
    result = score(entries, "baseline", 3)
    assert result["flags"] == result["false_flags"] == result["flagged_unclear"] == 1
    assert result["recognized"] == result["false_presence"] == 1
    assert result["flagged_unmatched"] == 3
    assert result["precision"] == 0.5
    assert result["recall"] == 1 / 3
    assert score([], "baseline", 0)["precision"] is None


@pytest.mark.parametrize(
    ("box", "risk"),
    [([5, 0, 80, 80], True), ([5, 5, 80, 20], True), ([5, 20, 80, 80], False)],
)
def test_advisory_checks_crop_top_and_head_center_without_changing_flags(box, risk):
    crop = dict(rect=[10, 10, 100, 100], boxes=[[*box, 0.7, 2]])
    assert head_risk((10, 0, 100, 110), crop) is risk
    expected = "not_detected" if risk else "detected"
    assert decide("not_detected", {"vest"}, "advisory", risk=risk) == expected
    assert decide(ABSENT, {"vest"}, "advisory", risk=risk) == ABSENT


def test_positive_crop_requires_detail_and_unique_ownership():
    image = Image.new("L", (100, 100))
    image.putdata([255 * (i % 2) for i in range(10000)])
    crops = {"0": dict(rect=[0, 3, 82, 87], boxes=[[20, 30, 60, 70, 0.81, 2]])}
    result = review(image, frame(), crops)[0]
    assert result["cues"] == ["vest"]
    assert result["baseline"] == "not_detected"
    assert result["advisory"] == "detected"
    crops["0"]["boxes"].append([20, 30, 60, 70, 0.91, 4])
    result = review(image, frame(), crops)[0]
    assert result["advisory"] == "not_detected"
    assert result["recover"] == "not_detected"
