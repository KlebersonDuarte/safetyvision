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
