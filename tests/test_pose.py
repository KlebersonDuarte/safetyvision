from copy import deepcopy

import numpy as np
import pytest
from PIL import Image

from safetyvision.association import Detection, review_frame
from safetyvision.pose import match_poses, pose_region

BOX = (50, 50, 350, 350)
SIZE = (400, 400)


def skeleton():
    points = [[0, 0, 0] for _ in range(17)]
    for i, x, y in [
        (0, 100, 167),
        (1, 110, 161),
        (5, 160, 160),
        (6, 195, 170),
        (11, 220, 250),
        (12, 270, 260),
    ]:
        points[i] = [x, y, 0.5]
    return dict(box=BOX, score=0.95, points=points)


def test_mutual_match_and_both_kinds_of_tie():
    p = skeleton()
    assert match_poses({1: BOX}, [p], SIZE) == {1: 0}
    assert match_poses({1: BOX, 3: (51, 50, 349, 350)}, [p], SIZE) == {}
    assert match_poses({1: BOX}, [p, p], SIZE) == {}
    assert match_poses({1: (10, 10, 60, 60)}, [p], SIZE) == {}
    assert match_poses({}, [p], SIZE) == {}
    assert match_poses({1: BOX}, [p | {"score": 0.249}], SIZE) == {}


def test_separate_fallback_and_clipping():
    points = skeleton()["points"]
    assert pose_region(BOX, "helmet", points) == pytest.approx((58, 113, 152, 200))
    points[0][2] = 0.499
    assert pose_region(BOX, "helmet", points) is None
    assert pose_region(BOX, "high_visibility_clothing", points) == (115, 136, 315, 284)
    points[11][0] = 500
    assert pose_region(BOX, "high_visibility_clothing", points) is None


@pytest.mark.parametrize(
    "change",
    [
        {"box": (1, 0, 0, 6)},
        {"points": []},
        {"score": float("nan")},
        {"points": [[float("inf"), 0, 1]] * 17},
        {"points": [[0, 0, 1.1]] * 17},
    ],
)
def test_invalid_pose_fails_closed(change):
    with pytest.raises(ValueError):
        match_poses({0: BOX}, [skeleton() | change], SIZE)


def test_bent_head_and_cue_not_manufactured():
    image = Image.fromarray(np.random.default_rng(11).integers(0, 256, SIZE, dtype=np.uint8))
    det = [Detection("person", 0.9, BOX), Detection("helmet", 0.8, (80, 145, 120, 185))]
    guarded = review_frame(image, det, poses=[skeleton()], guarded=True)
    assert guarded["reviews"][0]["helmet"]["reason_code"] == "uncertain_position"
    assert guarded["unassigned_ids"] == [1]
    prior = deepcopy(det)
    fixed = review_frame(image, det)
    refined = review_frame(image, det, poses=[skeleton()])
    assert fixed["reviews"][0]["helmet"]["state"] == "not_detected"
    assert refined["reviews"][0]["helmet"]["evidence_ids"] == [1]
    assert refined["reviews"][0]["high_visibility_clothing"]["state"] == "not_detected"
    assert review_frame(image, [], poses=[skeleton()])["people_count"] == 0
    assert det == prior


def test_missing_landmarks_keep_existing_assessment():
    people = [Detection("person", 0.9, BOX)]
    image = Image.new("RGB", SIZE)
    p = skeleton()
    p["points"][11][2] = 0.15
    result = review_frame(image, people, poses=[p])["reviews"][0]
    assert result["helmet"]["region_source"] == "pose"
    assert result["high_visibility_clothing"]["region_source"] == "geometry"
    assert review_frame(image, people, poses=[])["counts"] == review_frame(image, people)["counts"]


def test_pose_cannot_restore_cropped_head():
    people = [Detection("person", 0.9, (50, 0, 350, 350))]
    frame = review_frame(Image.new("RGB", SIZE), people, poses=[skeleton()])
    assert frame["reviews"][0]["helmet"]["reason_code"] == "region_cropped"


def test_new_cohort_must_exclude_prior_groups():
    from scripts.pose_report import validate_cohorts

    cohorts = {"controls": [dict(row=1)], "focus": [dict(row=2)], "challenge": [dict(row=3)]}
    validate_cohorts(cohorts, {1: "a", 2: "a", 3: "b"})
    with pytest.raises(ValueError, match="Overlapping"):
        validate_cohorts(cohorts, {1: "a", 2: "a", 3: "a"})


def test_review_rejects_different_detections():
    import json

    from safetyvision.association import POLICY
    from scripts.pose_report import check_capture

    record = dict(
        limits=[0.25] * 5,
        association=json.loads(json.dumps(POLICY)),
        pose_policy=None,
        pose_weights=None,
        replay={"1": dict(boxes=[], poses=None)},
    )
    check_capture(record, "geometry", {"1": []})
    with pytest.raises(ValueError, match="Different detections"):
        check_capture(record, "geometry", {"1": [[0, 0.7, 10, 10, 30, 40]]})


def test_change_review_requires_exact_ids(tmp_path):
    from scripts.pose_report import changed_cases

    def decision(state):
        return dict(
            reviews=[
                dict(
                    person_detection_id=2,
                    helmet=dict(state=state),
                    high_visibility_clothing=dict(state="not_detected"),
                )
            ]
        )

    frames = {1: dict(geometry=decision("inconclusive"), pose=decision("detected"))}
    file = tmp_path / "changes.csv"
    assert changed_cases(frames, file)[0]["expected"] is None
    file.write_text("row,detection,item,expected\n1,3,helmet,detected\n")
    with pytest.raises(ValueError, match="Invalid change"):
        changed_cases(frames, file)
