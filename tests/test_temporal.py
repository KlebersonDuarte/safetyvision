from copy import deepcopy

import pytest

from safetyvision.association import Detection
from safetyvision.temporal import ShotTracker

MISSING = "potentially_missing"


def sample(tracker, us, positions=(0,), helmet=MISSING, clothing="detected"):
    detections = [Detection("person", 0.9, (x, 0, x + 100, 200)) for x in positions]
    reviews = [
        dict(
            person_detection_id=i,
            helmet=dict(state=helmet),
            high_visibility_clothing=dict(state=clothing),
        )
        for i in range(len(detections))
    ]
    frame = dict(reviews=reviews, people_count=len(reviews), capability="ppe")
    original = deepcopy(frame)
    results = tracker.update(us, detections, frame)
    assert frame == original
    return results


def test_continuous_evidence_uses_time_and_distinct_items():
    tracker = ShotTracker()
    for us in [0, 150_000, 200_000, 399_999, 400_000, 450_000]:
        row = sample(tracker, us, (us // 20000,), clothing=MISSING if us else "detected")[0]
        assert row["track"] == 1
        assert row["signals"]["helmet"]["persistent"] is (us >= 400_000)
        assert not row["signals"]["high_visibility_clothing"]["persistent"]


@pytest.mark.parametrize("state", ["not_detected", "detected", "inconclusive"])
def test_uncertainty_or_positive_cue_clears_history(state):
    tracker = ShotTracker()
    for us in (0, 200_000, 400_000):
        sample(tracker, us, clothing=MISSING)
    cleared = sample(tracker, 440_000, helmet=state, clothing=MISSING)[0]["signals"]
    assert cleared["helmet"] == dict(samples=0, elapsed_us=0, persistent=False)
    assert cleared["high_visibility_clothing"]["persistent"]
    assert sample(tracker, 500_000)[0]["signals"]["helmet"]["samples"] == 1


def test_reordered_people_crossing_and_separation():
    tracker = ShotTracker()
    sample(tracker, 0, (0, 70))
    rows = sample(tracker, 150_000, (55, 15))
    assert [r["track"] for r in rows] == [2, 1]
    rows = sample(tracker, 300_000, (34, 36))
    assert [r["track"] for r in rows] == [3, 4]
    rows = sample(tracker, 450_000, (15, 55))
    assert all(r["signals"]["helmet"]["samples"] == 1 for r in rows)


def test_no_carried_alert_after_gap_miss_or_new_shot():
    tracker = ShotTracker()
    sample(tracker, 0)
    sample(tracker, 250_000)
    assert sample(tracker, 500_000)[0]["signals"]["helmet"]["persistent"]
    assert sample(tracker, 750_001)[0]["track"] == 2
    assert sample(tracker, 800_000, ()) == []
    assert sample(tracker, 900_000)[0]["track"] == 3
    assert sample(ShotTracker(), 900_000)[0]["signals"]["helmet"]["samples"] == 1


@pytest.mark.parametrize("value", [-1, 0, 10, 12.5, True])
def test_invalid_pts(value):
    tracker = ShotTracker()
    sample(tracker, 10)
    with pytest.raises(ValueError):
        sample(tracker, value)


def test_invalid_review_fails_closed():
    tracker = ShotTracker()
    for frame in [
        dict(capability="people_only"),
        dict(capability="ppe", reviews=[], people_count=1),
        dict(capability="ppe", reviews=[dict(person_detection_id=0)], people_count=1),
    ]:
        with pytest.raises(ValueError):
            tracker.update(0, [], frame)
    with pytest.raises(ValueError):
        sample(tracker, 0, helmet="unverified")
