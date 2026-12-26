import hashlib
import json

import pytest

from scripts.error_review import build as build_review
from scripts.prepare_ppe import Box
from scripts.resolution_benchmark import ROUNDS, WARMUP, summarize
from scripts.resolution_report import load_timing, paired_cases, validation
from scripts.validation_predictions import PILOT_SHA
from scripts.verify_ppe import MANIFEST_SHA


def timing():
    return dict(
        mode="forward",
        resolution=640,
        manifest=MANIFEST_SHA,
        weights=PILOT_SHA,
        batch=1,
        precision="FP32",
        warmup=WARMUP,
        rounds=ROUNDS,
        samples_ms=[10.0] * (204 * ROUNDS),
        peak_allocated=2**20,
        peak_reserved=2**21,
        process_peak_rss=2**22,
    )


def test_timing_recomputes_distributions_and_throughput():
    record = timing()
    record["fps"] = 999
    result = load_timing(record, "forward", 640)
    assert result["allocated_mib"] == 1
    assert result["fps"] == 100
    assert len(result["rounds"]) == 3
    sample = summarize([1, 1, 4])
    assert sample["fps"] == 500 and sample["p50_ms"] == 1 and sample["p95_ms"] > 3


@pytest.mark.parametrize(
    "change",
    [
        {"mode": "pipeline"},
        {"resolution": 960},
        {"weights": "other"},
        {"manifest": "other"},
        {"precision": "FP16"},
        {"batch": 8},
        {"samples_ms": [1.0]},
        {"peak_reserved": 1},
        {"process_peak_rss": -1},
        {"peak_allocated": float("nan")},
    ],
)
def test_rejects_incompatible_or_incomplete_evidence(change):
    with pytest.raises(ValueError):
        load_timing(timing() | change, "forward", 640)


@pytest.mark.parametrize("samples", [[], [0], [-1], [float("nan")], [float("inf")], [[1, 2]]])
def test_rejects_invalid_durations(samples):
    with pytest.raises(ValueError):
        summarize(samples)


def test_contrast_or_wrong_size_cannot_replace_original(tmp_path):
    for record in [{"resolution": 640, "contrast": "clahe"}, {"resolution": 960}]:
        (tmp_path / "predictions.json").write_text(json.dumps(record))
        with pytest.raises(ValueError, match="original review"):
            build_review(tmp_path, tmp_path)
        with pytest.raises(ValueError, match="configuration"):
            validation(tmp_path, record, 640)


def test_reference_identity_and_small_group_stay_fixed(tmp_path):
    image = tmp_path / "images/val/sample.jpg"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"sample")
    row = dict(
        row_id=9,
        file=image.name,
        width=1280,
        height=720,
        image_sha256=hashlib.sha256(b"sample").hexdigest(),
    )
    refs = [Box(i, 0.2 * i + 0.1, 0.5, 0.01, 0.05) for i in range(4)]

    def setting(hit_ids):
        mapping = {
            (9, i): (i if i in hit_ids else None, i in hit_ids, 1 if i in hit_ids else None)
            for i in range(4)
        }
        return {}, [(row, refs, refs, [0.8] * 4)], mapping

    pair = [setting({0, 1}), setting({0, 2})]
    result = paired_cases(tmp_path, tmp_path, pair)
    assert [c["outcome"] for c in result["cases"]] == ["both", "lost", "gained", "neither"]
    assert all(c["short"] == pytest.approx(6.4) for c in result["cases"])
    assert result["cases"][2]["matches"][0]["box"] is None
    assert result["cases"][2]["matches"][1]["box"][-1] == 0.8
    image.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        paired_cases(tmp_path, tmp_path, pair)
    pair[1][1].clear()
    with pytest.raises(ValueError):
        paired_cases(tmp_path, tmp_path, pair)
