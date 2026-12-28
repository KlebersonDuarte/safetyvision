import pytest

from safetyvision.duplicates import nested_people
from safetyvision.temporal import ShotTracker
from scripts.track_compare import mot_data, references, step

FULL = [10, 10, 110, 310]
TORSO = [22, 12, 98, 130]


def test_nested_boxes_keep_the_body_even_at_lower_confidence():
    row = dict(us=0, people=[TORSO + [0.83, 0], FULL + [0.33, 0], [300, 20, 350, 260, 0.20, 0]])
    assert nested_people({4: FULL, 2: TORSO}) == {2: 4}
    removed, ids, outputs = step(ShotTracker(), "local", row, None, True)
    assert removed == {0: 1} and ids == {1: 1} and outputs == {1: FULL}
    assert len(row["people"]) == 3 and row["people"][0][:4] == TORSO
    assert len(step(ShotTracker(), "local", row, None, False)[1]) == 2


@pytest.mark.parametrize(
    "other",
    [
        [50, 12, 130, 140],
        [20, 80, 99, 200],
        [44, 12, 75, 140],
        [20, 10, 100, 280],
        [190, 10, 260, 150],
    ],
)
def test_different_people_or_shapes_survive(other):
    assert nested_people({0: FULL, 1: other}) == {}


def test_group_ambiguity_and_empty_scene():
    assert not nested_people({0: FULL, 1: TORSO, 2: [12, 12, 108, 312]})
    assert step(ShotTracker(), "local", dict(us=0, people=[]), None, True) == ({}, {}, {})


def test_reference_interpolation_and_bounds():
    assert references([[1, [0, 1, 10, 20]], [3, [2, 3, 12, 22]]], 4)[2] == [[4, 8, 44, 84]]
    assert references([[0], [1]], 2) == {0: [], 1: []}
    for keys in ([[0], [0]], [[0], [4]], [[0, TORSO], [1]], [[0, [-1, 2, 3, 4]], [1, TORSO]]):
        with pytest.raises(ValueError):
            references(keys, 4)


def test_disjoint_track_ids_and_empty_similarity_shapes():
    data = mot_data(
        [
            ("a", [FULL], {1: FULL}),
            ("a", [FULL], {}),
            ("b", [], {1: FULL}),
            ("b", [FULL], {1: FULL}),
            ("b", [], {}),
        ]
    )
    assert data["num_gt_ids"] == data["num_tracker_ids"] == 2
    assert data["num_gt_dets"] == data["num_tracker_dets"] == 3
    assert data["similarity_scores"][0].item() == 1.0
    assert [m.shape for m in data["similarity_scores"]] == [(1, 1), (1, 0), (0, 1), (1, 1), (0, 0)]
