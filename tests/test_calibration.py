import json

import pytest

from scripts.calibration import assign, by_class, choose, fit, metrics, predictions
from scripts.calibration_report import verify_timing
from scripts.error_review import analyze
from scripts.prepare_ppe import NAMES, Box
from scripts.selection import GRID, select


def test_groups_never_split_and_order_is_irrelevant():
    groups = ["large"] * 5 + list("abcdefghi")
    result = assign(groups)
    assert result == assign(reversed(groups))
    assert set(result.values()) == set(range(5))
    assert len(result) == 10
    with pytest.raises(ValueError):
        assign(["one"] * 20)


def test_objective_and_ties():
    assert metrics(5, 5, 0, 0.5)["objective"] < metrics(5, 5, 0, 1)["objective"]
    assert metrics(0, 0, 1, 1)["precision"] is None
    assert metrics(0, 0, 0, 1)["recall"] is None
    assert choose({t: metrics(4, 2, 1, 1) for t in GRID}) == 0.25
    assert choose({t: metrics(0, 1, 2, 1) for t in GRID}) == 0.25


def test_held_fold_cannot_tune_its_own_limits():
    def sweep(best):
        return {t: {n: metrics(int(t == best), 0, 1, 1) for n in NAMES} for t in GRID}

    train = sweep(0.35)
    held = sweep(0.45)
    selected, _ = fit([held, train], exclude=0)
    assert set(selected.values()) == {0.35}
    assert fit([sweep(0.15), train], exclude=0)[0] == selected
    assert set(fit([held, train], exclude=1)[0].values()) == {0.45}


def test_class_limits_inclusive_before_rounding_and_supplement():
    person = [0, 0.35, 0, 0, 100, 200]
    weak = [4, 0.399999, 10, 10, 15, 17]
    added = [4, 0.4, 10, 10, 15, 17]
    limits = [0.35, 0.45, 0.35, 0.45, 0.4]
    assert select([person, weak], limits, [added], 640) == [person, added]
    assert select([person, weak], limits) == [person]
    with pytest.raises(ValueError):
        select([person], limits[:-1])
    with pytest.raises(ValueError):
        select([], limits[:-1] + [float("nan")])


def test_wrong_class_and_below_threshold_remain_explainable():
    row = dict(row_id=17, width=640, height=640, file="sample")
    ref = Box(4, 0.5, 0.5, 0.3, 0.3)
    other = Box(2, 0.5, 0.5, 0.3, 0.3)
    frames = [(row, [ref], [ref, other], [0.3, 0.42])]
    limits = {17: [0.25, 0.25, 0.4, 0.4, 0.35]}
    report = analyze(frames, 0.25, limits=limits)
    assert report["counts"] == dict(tp=0, fp=1, fn=1)
    assert report["matrix"][4][2] == 1
    assert by_class(report["matrix"])["vest"]["fp"] == 1
    limits[17][2] = 0.45
    assert analyze(frames, 0.25, limits=limits)["events"][0][-1] == [0, 1.0]


def test_fold_policy_keeps_whole_and_sliced_thresholds_identical():
    high = dict.fromkeys(NAMES, 0.55)
    low = dict.fromkeys(NAMES, 0.25)
    policy = dict(limits=low, folds=[dict(limits=high)], assignments={"g": 0})
    box = [3, 0.45, 0, 0, 6, 7]
    rec = dict(images={"4": dict(whole=[], sliced=[box])})
    frames = [(dict(row_id=4, width=640, height=480, group="g"),)]
    assert predictions(rec, frames, policy, selective=True) == {"4": []}
    assert predictions(rec, frames, policy, selective=True, mode="refit") == {"4": [box]}
    with pytest.raises(ValueError):
        predictions(rec, frames, policy, mode="invalid")


def test_runtime_replay_must_reproduce_selected_boxes(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.calibration_report.timings", lambda *args, **kwargs: {"fps": 1})
    rec = dict(limits=[0.25] * 5, replay={"3": []})
    (tmp_path / "whole.json").write_text(json.dumps(rec))
    policy = dict(limits=dict.fromkeys(NAMES, 0.25))
    assert verify_timing(tmp_path, "whole", {}, rec["replay"], policy) == {"fps": 1}
    with pytest.raises(ValueError, match="Timed predictions"):
        verify_timing(tmp_path, "whole", {}, {"4": []}, policy)
