import pytest
from PIL import Image

from safetyvision.association import Detection
from scripts.people_benchmark import MODES, combine, infer, rotating_order, timing_rows
from scripts.people_report import (
    compare_hits,
    comparison,
    evaluate,
    paired_timing,
    timing,
    verify_pair,
)
from scripts.people_sample import COUNT, DEVELOPMENT_COUNT, extension
from scripts.prepare_ppe import Box

PERSON = Detection("person", 0.75, (0, 0, 100, 100))
VEST = Detection("vest", 0.81, (15, 25, 85, 75))
NEIGHBOR = Detection("person", 0.9, (90, 0, 190, 100))


def test_comparison_replaces_only_people_and_keeps_gear_even_without_owner():
    tuned = [VEST, PERSON]
    assert combine("split", tuned, [NEIGHBOR]) == [NEIGHBOR, VEST]
    assert combine("split", tuned, []) == [VEST]
    assert combine("general", tuned, [NEIGHBOR]) == [NEIGHBOR]
    assert combine("tuned", tuned, [NEIGHBOR]) == tuned
    with pytest.raises(ValueError):
        combine("unknown", tuned, [])


@pytest.mark.parametrize("box", [(0, 0, 160, 100), (10, 20, 35, 90), (80, 0, 105, 100)])
def test_supplement_preserves_tuned_box_on_overlap_or_containment(box):
    candidate = Detection("person", 0.99, box)
    tuned = [PERSON, VEST]
    assert combine("supplement", tuned, [candidate]) == tuned


def test_supplement_adds_one_new_person_and_leaves_original_evidence_intact():
    weak = Detection("person", 0.6, NEIGHBOR.box)
    tuned = [PERSON, VEST]
    assert combine("supplement", tuned, [weak, NEIGHBOR]) == [PERSON, VEST, NEIGHBOR]
    assert tuned == [PERSON, VEST]


def test_previous_sample_is_skipped_and_repeats_are_rejected():
    rows = [dict(sha=str(i)) for i in range(COUNT + DEVELOPMENT_COUNT)]
    assert extension(dict(rows=rows), rows[:COUNT]) == rows[COUNT:]
    with pytest.raises(ValueError):
        extension(dict(rows=rows), rows[1 : COUNT + 1])
    rows[-1] = rows[0]
    with pytest.raises(ValueError):
        extension(dict(rows=rows), rows[:COUNT])


def test_paired_hits_are_per_reference_and_include_regressions():
    assert compare_hits({(1, 0), (1, 1)}, {(1, 1), (2, 0)}) == dict(
        gained=[(2, 0)], lost=[(1, 0)], common=1
    )


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf")])
def test_invalid_latency_cannot_generate_throughput(bad):
    with pytest.raises(ValueError):
        timing([10, bad])


def test_timing_uses_total_elapsed_time():
    assert timing([10, 30]) == dict(fps=50, p50=20, p95=29)


def test_replay_checks_predictions_across_arms():
    person = [0, 0.8, 1, 1, 21, 32]
    vest = [2, 0.6, 2, 5, 17, 25]
    arms = {
        "tuned": [vest],
        "general": [person],
        "split": [person, vest],
        "supplement": [vest, person],
    }
    data = {k: dict(records={"1": dict(boxes=v)}) for k, v in arms.items()}
    verify_pair(data)
    arms["split"].pop()
    with pytest.raises(ValueError):
        verify_pair(data)


def test_generalist_uses_one_to_one_matches_and_never_implies_clothing_status():
    refs = {7: [Box(0, 0.5, 0.5, 1, 1), Box(0, 0.1, 0.1, 0.1, 0.1)]}
    box = [0, 0.87, 0, 0, 640, 640]
    records = {"7": dict(boxes=[box, box], detector_ms=8, reviews=None)}
    arm = dict(records=records, timing=dict(ms=[10], allocated_mib=100))
    summary, hits, evidence = evaluate([dict(row_id=7)], refs, [], arm, "general")
    assert hits == {(7, 0)}
    assert summary["person"]["precision"] == summary["person"]["recall"] == 0.5
    assert summary["misses"] == {"below_iou": 1}
    assert not evidence and "alerts" not in summary
    with pytest.raises(ValueError):
        evaluate([], refs, [], arm, "general")


def test_every_mode_runs_once_in_each_position_per_block():
    orders = [rotating_order(i) for i in range(len(MODES))]
    for sequence in orders + list(zip(*orders, strict=True)):
        assert sorted(sequence) == sorted(MODES)


@pytest.mark.parametrize("mode", MODES)
def test_timed_inference_only_runs_required_models(mode):
    calls = []

    def tuned(image):
        calls.append("tuned")
        return [VEST]

    def general(image):
        calls.append("general")
        return [PERSON]

    assert infer(None, mode, tuned, general) == combine(mode, [VEST], [PERSON])
    assert calls == [name for name in ("general", "tuned") if mode in (name, "split", "supplement")]


def test_interleaved_measurements_require_identical_predictions_and_frames():
    rows = [dict(row_id=i) for i in range(96)]
    selected = timing_rows(rows)
    assert len(selected) == 24 and selected[0] == rows[0] and selected[-1] == rows[-1]
    capture = dict(records={str(r["row_id"]): dict(boxes=[]) for r in rows})
    samples = [dict(row=r["row_id"], boxes=[], ms=50) for r in selected]
    assert paired_timing(rows, samples, capture)["fps"] == 20
    for invalid in [samples[:-1], samples[::-1], [dict(samples[0], boxes=[[1]]), *samples[1:]]]:
        with pytest.raises(ValueError):
            paired_timing(rows, invalid, capture)


@pytest.mark.parametrize(
    ("key", "name"), [("paired", "paired.png"), ("pipeline", "comparison.png")]
)
def test_charts_use_requested_timing_series(tmp_path, key, name):
    row = dict(person=dict(precision=0.8, recall=0.5), peak_mib=200)
    row[key] = dict(fps=20, p50=49, p95=56)
    arms = dict.fromkeys(MODES, row)
    comparison(tmp_path, dict(construction=arms, chvg=arms), key)
    with Image.open(tmp_path / name) as image:
        image.verify()
