from copy import deepcopy

import pytest

from safetyvision.association import ITEMS
from scripts.holdout import sample, verify_rows
from scripts.holdout_report import flags, gates, person_review, timing, validate
from scripts.prepare_ppe import NAMES


def release():
    return [
        dict(
            row_id=i,
            file=f"{i}.jpg",
            image_sha256=str(i),
            group=str(i) if i < 895 else f"test-{i % 5}",
            split="train" if i < 691 else "val" if i < 895 else "test",
            counts={"person": 1},
        )
        for i in range(1000)
    ]


def test_sample_covers_groups_once_before_fill_and_ignores_file_order():
    rows = verify_rows(release())
    chosen = sample(rows)
    assert chosen == sample(reversed(rows))
    assert len({r["row_id"] for r in chosen}) == 40
    assert len({r["group"] for r in chosen[:5]}) == 5
    for r in chosen:
        r["counts"]["person"] = 0
    assert not any(r in sample(rows) for r in chosen)


@pytest.mark.parametrize("key", ["image_sha256", "row_id", "file", "group"])
def test_split_leakage_blocks_scoring(key):
    rows = release()
    rows[-1][key] = rows[0][key]
    with pytest.raises(ValueError):
        verify_rows(rows)


def test_absence_includes_people_the_detector_missed():
    absent = "potentially_missing"
    cases = [
        (absent, absent),
        (absent, "missed_person"),
        ("detected", absent),
        ("inconclusive", absent),
    ]
    decisions = [dict(expected=x, actual=y, reason="", ownership="no_reference") for x, y in cases]
    r = flags(decisions, 2)
    assert r["precision"] == r["recall"] == 0.5
    assert r["missed_absences"] == r["missed_people"] == 1
    assert r["false_per_100"] == 100 and r["flags_on_unclear"] == 1 and r["flags_on_unmatched"] == 2
    assert flags([], 0)["precision"] is None


def test_unmatched_flag_and_wrong_owner_are_not_successes():
    def review(person, state, ids):
        return dict(
            person_detection_id=person,
            **{
                k: dict(
                    state=state, evidence_ids=ids, reason_code="fixture", visibility="sufficient"
                )
                for k in ITEMS
            },
        )

    frame = dict(
        links={0: 0, 1: 1, 2: 4, 3: 5},
        reviews=[
            review(0, "not_detected", []),
            review(1, "detected", [4]),
            review(7, "potentially_missing", [5]),
        ],
    )
    entry = dict(row=1, person=0, item="helmet", expected="potentially_missing", cue=2)
    result, _ = person_review({1: frame}, [entry, dict(entry, person=1, cue=3)])
    h = result["items"]["helmet"]
    assert h["links"] == {"wrong_owner": 1, "unmatched_recipient": 1}
    assert h["flags_on_unmatched"] == 1 and h["recall"] == 0 and h["precision"] is None
    assert result["unresolved_rate"] == pytest.approx(2 / 6)


def test_gates_include_boundaries_without_rounding_and_failure_precedes_block():
    common = dict(visible_absences=5, equipped=10, precision=0.8, recall=0.70, false_per_100=5)
    summary = dict(
        map50_95=0.50,
        precision=0.85,
        recall=0.75,
        classes={k: dict(recall=1) for k in NAMES},
        review=dict(unresolved_rate=0.35, items={k: deepcopy(common) for k in ITEMS}),
        application=dict(p95_ms=125, fps=10),
    )
    assert len(gates(summary)["checks"]) == 17
    assert gates(summary)["verdict"] == "Pass"
    summary["review"]["items"]["helmet"]["visible_absences"] = 4
    assert gates(summary)["verdict"] == "Blocked"
    summary["review"]["items"]["high_visibility_clothing"]["recall"] = 0.699999
    assert gates(summary)["verdict"] == "Fail"


def test_invalid_timing_and_wrong_split():
    data = dict(ms=[50.0] * 105, p50_ms=50, p95_ms=50, fps=20, rss_mib=100, allocated_mib=10)
    assert timing(data)["fps"] == 20
    for bad in (dict(fps=21), dict(ms=[50] * 104), dict(rss_mib=float("nan"))):
        with pytest.raises(ValueError):
            timing(data | bad)
    with pytest.raises(ValueError):
        validate({"manifest": "other"}, "yolo26s-ppe", [])
