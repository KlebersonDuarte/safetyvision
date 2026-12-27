import json

import pytest

from scripts.resolution_benchmark import ROUNDS, WARMUP
from scripts.selection import conflict, supplement
from scripts.sliced_inference import BATCH, FULL, MERGE, OVERLAP, TILE
from scripts.sliced_report import at_seam, timings, validate_windows
from scripts.validation_predictions import PILOT_SHA
from scripts.verify_ppe import MANIFEST_SHA


def test_supplement_keeps_original_priority_and_strongest_small_candidate():
    helmet = [1, 0.33, 0, 0, 20, 20]
    whole = [helmet]
    conflicting = [3, 0.98, 5, 4, 10, 10]
    torso = [2, 0.82, 5, 4, 10, 10]
    weaker = [4, 0.27, 6, 4, 10, 10]
    boundary = [0, 0.90, 0, 0, 16, 160]
    assert supplement(whole, [weaker, conflicting, torso, boundary], 1280) == [helmet, torso]
    assert whole == [helmet]
    assert supplement([], [boundary], 1920) == [boundary]


def test_conflict_uses_smaller_area_and_region():
    person = [0, 0.9, 0, 0, 20, 80]
    assert conflict(person, [0, 0.7, 15, 20, 25, 40])
    assert not conflict(person, [0, 0.7, 16, 20, 26, 40])
    assert not conflict(person, [1, 0.6, 0, 0, 15, 15])


def test_seams_exclude_outer_borders_and_unrelated_extensions():
    windows = [[0, 0, 640, 640]]
    validate_windows(windows, 1280, 900)
    assert at_seam([2, 0.8, 630, 32, 642, 52], windows, 1280, 900)
    assert at_seam([2, 0.8, 22, 580, 55, 639], windows, 1280, 900)
    assert not at_seam([2, 0.8, 630, 700, 640, 820], windows, 1280, 900)
    assert not at_seam([2, 0.8, 0, 0, 15, 20], windows, 1280, 900)


@pytest.mark.parametrize(
    "windows", [[], [[1, 0, 641, 640]], [[0, 0, 600, 640]], [["0", 0, 640, 640]]]
)
def test_reject_malformed_viewer_tiles(windows):
    with pytest.raises(ValueError):
        validate_windows(windows, 640, 640)


def timing_record():
    return dict(
        mode="sliced",
        weights=PILOT_SHA,
        manifest=MANIFEST_SHA,
        tile=TILE,
        full=FULL,
        batch=BATCH,
        overlap=OVERLAP,
        merge=MERGE,
        confidence=0.25,
        gpu="test",
        cuda="test",
        torch="test",
        sahi="test",
        ultralytics="test",
        samples_ms=[5.0] * 204 * ROUNDS,
        rounds=ROUNDS,
        warmup=WARMUP,
        peak_allocated=2**20,
        peak_reserved=2**21,
        process_peak_rss=2**24,
    )


@pytest.mark.parametrize(
    "change",
    [
        {"mode": "quality"},
        {"overlap": 0},
        {"gpu": "other"},
        {"weights": "unknown"},
        {"samples_ms": [1.0]},
        {"peak_reserved": 0},
        {"confidence": 0.001},
    ],
)
def test_reject_incompatible_measurements(tmp_path, change):
    record = timing_record()
    (tmp_path / "sliced.json").write_text(json.dumps(record | change))
    with pytest.raises(ValueError):
        timings(tmp_path, "sliced", record)


def test_latency_uses_source_images(tmp_path):
    record = timing_record()
    (tmp_path / "sliced.json").write_text(json.dumps(record))
    result = timings(tmp_path, "sliced", record)
    assert result["fps"] == 200 and result["allocated"] == 1
