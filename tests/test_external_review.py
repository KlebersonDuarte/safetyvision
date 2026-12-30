import pytest

from scripts.external_review import PROFILE, assess, missed_reason, references, replay, score_person
from scripts.external_sample import boxes, similar
from scripts.torso_comparison import CLOTHING


def test_similarity_includes_mirror_and_boundary():
    assert similar((2**13 - 1, 2**12 - 1), [0])
    assert not similar((2**13 - 1, 2**14 - 1), [0])


def test_missing_vest_annotation_does_not_imply_absence():
    xml = """<annotation><size><width>640</width><height>640</height></size>
    <object><name>person</name><bndbox><xmin>4</xmin><ymin>0</ymin>
    <xmax>90</xmax><ymax>117</ymax></bndbox></object></annotation>"""
    row = boxes(xml)
    assert references(row, "?", [None])[0]["expected"] == "inconclusive"
    assert references(row, "P", [None])[0]["cue"] is None
    assert boxes(xml.replace(">90<", ">641<")) is None


@pytest.mark.parametrize(
    ("reading", "links"),
    [
        ("PP", [0, 0]),
        ("NP", [0, None]),
        ("P?", [1, None]),
        ("PX", [None, None]),
        ("P", [None]),
        ("PP", [False, None]),
    ],
)
def test_reject_inconsistent_reference(reading, links):
    with pytest.raises(ValueError):
        references({"person": [1, 2], "vest": [3]}, reading, links)


def decision(expected, actual):
    return dict(expected=expected, actual=actual, reason="test", ownership="no_reference")


def test_missed_people_and_unknowns_stay_separate():
    alert = "potentially_missing"
    cases = (
        [decision(alert, alert)] * 4
        + [decision(alert, "missed_person")]
        + [decision("detected", "detected")] * 9
        + [decision("detected", alert)]
        + [decision("inconclusive", alert)]
    )
    result = assess(cases, 2)
    assert result["recall"] == result["precision"] == 0.8
    assert result["flags_on_unclear"] == 1 and result["flags_on_unmatched"] == 2
    assert result["correct_decisive"] == 13
    assert result["gates"] == dict(recall="pass", precision="pass", false_per_100="fail")
    assert set(assess(cases[1:], 0)["gates"].values()) == {"blocked"}


def test_zero_flags_cannot_pass_precision():
    rows = [decision("potentially_missing", "not_detected")] * 5 + [
        decision("detected", "detected")
    ] * 10
    assert assess(rows, 0)["gates"] == dict(
        recall="fail", precision="blocked", false_per_100="pass"
    )


def test_distinguish_unmatched_owner_from_another_matched_person():
    entry = dict(person=0, item=CLOTHING, cue=1)
    review = dict(person_detection_id=3)
    review[CLOTHING] = dict(evidence_ids=[4])
    frame = dict(links={1: 4}, reviews=[review])
    assert score_person(entry, frame)["ownership"] == "unmatched_recipient"
    frame["links"][2] = 3
    assert score_person(entry, frame)["ownership"] == "wrong_owner"


def test_missing_or_changed_capture_rejected_before_scoring():
    with pytest.raises(ValueError):
        replay(None, [({"row_id": 1}, [])], dict(profile=PROFILE, frames={}))
    with pytest.raises(ValueError):
        replay(None, [], dict(profile=dict(PROFILE, cutoff=0.5), frames={}))


def test_unmatched_diagnostic_distinguishes_missing_predictions_and_overlap():
    reference = (0, 0, 100, 100)
    assert missed_reason(reference, []) == "no_person_in_frame"
    assert missed_reason(reference, [(120, 0, 140, 50)]) == "no_overlap"
    assert missed_reason(reference, [(0, 0, 49, 100)]) == "below_iou"
    assert missed_reason(reference, [(0, 0, 50, 100)]) == "competing_match"
