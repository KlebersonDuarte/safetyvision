import pytest

from scripts.clothing_sample import COUNT_NEW, USED, suffix
from scripts.clothing_score import measure, promising, summarize
from scripts.torso_crops import ABSENT, CLOTHING

ROW = dict(row_id=1, person=[[10, 10, 110, 110], [300, 300, 500, 500]], vest=[])


def frame(state):
    return dict(
        boxes=[[0, 0.9, 10, 10, 110, 110], [0, 0.6, 120, 120, 200, 200]],
        reviews=[
            {"person_detection_id": i, CLOTHING: dict(state=s, reason_code="example")}
            for i, s in enumerate((state, ABSENT))
        ],
    )


def test_previous_cohorts_must_match_exactly():
    rows = [dict(sha=str(i)) for i in range(USED + COUNT_NEW)]
    first = rows[:USED]
    assert suffix(rows, first) == rows[USED:]
    for wrong in (rows[1:], rows[:-1] + [rows[0]], rows[::-1]):
        with pytest.raises(ValueError):
            suffix(wrong, first)


def test_advisory_cannot_change_flags_or_people():
    data = frame(ABSENT)
    with pytest.raises(ValueError):
        measure(ROW, "PN", data, {})
    with pytest.raises(ValueError):
        measure(ROW, "PN", data, {0: dict(advisory=ABSENT), 1: dict(advisory="detected")})


def test_a_suggestion_does_not_mutate_control_or_hide_a_missed_reference():
    data = frame("not_detected")
    suggestions = {0: dict(advisory="detected"), 1: dict(advisory=ABSENT)}
    entries, extras, new = measure(ROW, "PN", data, suggestions)
    stats = summarize(entries, extras)
    assert promising(new)
    assert data["reviews"][0][CLOTHING]["state"] == "not_detected"
    assert stats["recognized"] == stats["missed_absences"] == 1
    assert stats["person_tp"] == stats["person_fp"] == stats["missed_people"] == 1
    assert stats["flags_on_unmatched"] == 1 and stats["false_flags"] == 0
    assert stats["precision"] is None and set(stats["gates"].values()) == {"blocked"}


@pytest.mark.parametrize("code", ["?", "N"])
def test_unsupported_suggestion_blocks_the_descriptive_check(code):
    data = frame("not_detected")
    _, _, new = measure(
        ROW, code + "P", data, {0: dict(advisory="detected"), 1: dict(advisory=ABSENT)}
    )
    assert not promising(new)
    assert not promising([])
    assert not promising([dict(expected="detected"), dict(expected="unmatched")])


def test_gate_boundary_and_flags_on_unclear_people():
    def item(expected, actual):
        return dict(expected=expected, actual=actual, reason="example", ownership="no_reference")

    decisions = (
        [item("detected", "detected")] * 19
        + [item("detected", ABSENT)]
        + [item(ABSENT, ABSENT)] * 7
        + [item(ABSENT, "missed_person")] * 3
        + [item("inconclusive", ABSENT)]
    )
    result = summarize(decisions, [ABSENT])
    assert result["flags_on_unclear"] == result["flags_on_unmatched"] == 1
    assert result["recall"] == 0.70 and result["precision"] == 7 / 8
    assert set(result["gates"].values()) == {"pass"}
    assert summarize(decisions + [item(ABSENT, "missed_person")], [])["gates"]["recall"] == "fail"
