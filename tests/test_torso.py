import pytest

from scripts.torso_audit import assess, read_audit
from scripts.torso_roi import merge, targets

LIMITS = [0.25] * 5
PERSON = [0, 0.95, 100, 100, 150, 200]
REGIONS = [(PERSON, 45, 70, 160)]
CUE = [62, 50, 101, 86, 0.25, 4]


@pytest.mark.parametrize(
    ("visibility", "cues", "flags", "expected"),
    [
        ("sufficient", set(), {}, "not_detected"),
        ("unknown", set(), {}, "not_detected"),
        ("insufficient", set(), {}, "inconclusive"),
        ("sufficient", {"vest"}, {}, "detected"),
        ("sufficient", {"no_vest"}, {}, "potentially_missing"),
        ("unknown", {"no_vest"}, {}, "inconclusive"),
        ("insufficient", {"vest"}, {}, "inconclusive"),
        ("sufficient", {"vest", "no_vest"}, {}, "inconclusive"),
        ("sufficient", {"vest"}, {"disputed": True}, "inconclusive"),
        ("sufficient", {"no_vest"}, {"uncertain_position": True}, "inconclusive"),
        ("sufficient", set(), {"cropped": True}, "inconclusive"),
    ],
)
def test_torso_decision(visibility, cues, flags, expected):
    assert assess(visibility, cues, **flags)[0] == expected


def test_invalid_cue():
    with pytest.raises(ValueError):
        assess("sufficient", {"helmet"})


def test_incomplete_or_misaligned_audit(tmp_path):
    path = tmp_path / "audit.csv"
    header = "row,reference,visibility,obstruction,reason\n"
    cases = [({"row_id": 10}, 2, None)]
    for line in ("", "10,3,sufficient,visible,consistent", "10,2,sufficient,visible,crop"):
        path.write_text(header + line)
        with pytest.raises(ValueError):
            read_audit(path, cases)
    path.write_text(header + "10,2,insufficient,visible,occlusion")
    assert read_audit(path, cases)[10, 2]["reason"] == "occlusion"


def test_target_gates_and_budget():
    assert targets([PERSON], 960, 640) == REGIONS
    assert not targets([PERSON, [2, 0.8, 100, 120, 150, 164]], 960, 640)
    assert not targets([[0, 0.8, 0, 0, 10, 23], [0, 0.8, 10, 5, 90, 206]], 960, 640)
    people = [[0, i / 10, 900, 510, 960, 640] for i in range(3, 9)]
    selected = targets(people, 960, 640)
    assert [p for p, *_ in selected] == people[::-1][:4]
    assert selected[0][1:] == (765, 445, 195)


def test_projection_and_inclusive_cutoff():
    assert merge([PERSON], REGIONS, [[CUE]], LIMITS) == [PERSON, [4, 0.25, 107, 120, 146, 156]]
    assert merge([PERSON], REGIONS, [[CUE, [*CUE[:4], 0.8, 4]]], LIMITS)[-1][1] == 0.8


@pytest.mark.parametrize(
    "boxes",
    [
        [],
        [[*CUE[:4], 0.2499, 4]],
        [[*CUE[:5], 1]],
        [CUE, [*CUE[:5], 2]],
        [[65, 108, 93, 124, 0.9, 4]],
    ],
)
def test_abstain_on_empty_invalid_or_conflicting_crops(boxes):
    assert merge([PERSON], REGIONS, [boxes], LIMITS) == [PERSON]


def test_duplicate_owners_and_preservation():
    for other in ([0, 0.8, 100, 100, 160, 211], [2, 0.73, 110, 120, 140, 157]):
        whole = [PERSON, other]
        assert merge(whole, REGIONS, [[CUE]], LIMITS) == [PERSON, other]
    with pytest.raises(ValueError):
        merge([PERSON], REGIONS, [], LIMITS)
    with pytest.raises(ValueError):
        merge([PERSON], REGIONS, [[[-1, 0, 100, 120, 0.9, 4]]], LIMITS)


def test_roi_replay_is_bound_to_original_boxes_and_crop():
    from scripts.torso_report import verify_pair
    from scripts.torso_roi import POLICY

    cue = [4, 0.7, 107, 120, 146, 156]
    record = dict(limits=LIMITS, roi=POLICY, replay={"1": [PERSON, cue]})
    args = ({"1": [PERSON]}, {1: REGIONS})
    _, windows = verify_pair("roi", record, *args)
    assert windows == {"1/1": (45, 70, 160)}
    for altered in [[cue], [PERSON, cue, cue], [PERSON, [4, 0.7, 1, 2, 3, 4]]]:
        record["replay"]["1"] = altered
        with pytest.raises(ValueError):
            verify_pair("roi", record, *args)
