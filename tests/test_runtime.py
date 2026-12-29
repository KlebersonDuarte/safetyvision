"""Synthetic checks for the ONNX comparison, independent of optional GPU wheels."""

import hashlib
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from safetyvision import inference
from safetyvision.association import Detection
from safetyvision.images import Problem
from safetyvision.inference import Engine, settings
from safetyvision.onnx_detector import OnnxDetector, decode
from scripts.runtime_lab import frame_record
from scripts.runtime_report import capacity, parity


def frame(score=0.92, x=0, reverse=False):
    boxes = [
        Detection("person", score, (10 + x, 10, 90 + x, 190)),
        Detection("helmet", 0.85, (32, 15, 68, 40)),
    ]
    return {"42": frame_record(Image.new("RGB", (120, 200)), boxes[::-1] if reverse else boxes)}


def test_match_follows_person_after_reordering():
    result = parity(frame(), frame(0.921, reverse=True))
    assert result["passed"] and result["matched"] == 2
    assert result["people"] == 1 and result["max_score_delta"] == pytest.approx(0.001)


@pytest.mark.parametrize(
    "change,key",
    [
        (dict(score=0.8), "score_errors"),
        (dict(x=5), "torch_only"),
        (dict(score=0.24999), "threshold_crossings"),
    ],
)
def test_parity_rejects_discrepancies(change, key):
    result = parity(frame(), frame(**change))
    assert not result["passed"] and result[key] == 1
    assert result["rows_to_review"] == ["42"]


def test_changed_state_or_missing_scene():
    other = frame()
    other["42"]["states"]["0"][0] = "changed"
    assert parity(frame(), other)["changed_states"] == 1
    with pytest.raises(ValueError):
        parity(frame(), {})


def test_missing_export_is_not_selectable():
    ready = Engine().ready(False)
    with pytest.raises(Problem) as exc:
        settings({"runtime": "onnx"}, ready)
    assert exc.value.code == "invalid_settings"


def test_reject_alternate_nms_free_head():
    with pytest.raises(ValueError, match="raw predictions"):
        decode(np.zeros((1, 1000, 6)), (960, 960), [None], [{}])


def test_live_comparison_requires_matching_artifacts_and_loads(tmp_path):
    (tmp_path / "export.json").write_text(json.dumps({"sha256": "local"}))
    for name in ("pytorch", "onnx"):
        log = dict(
            runtime=name,
            gpu="test",
            sha256="local",
            rows=[dict(sources=n, batch=4, target=5, seconds=12) for n in (1, 2, 4, 8)],
        )
        (tmp_path / f"{name}-live.json").write_text(json.dumps(log))
        six = dict(log, rows=[dict(sources=6, batch=4, target=5, seconds=30)])
        (tmp_path / f"{name}-six.json").write_text(json.dumps(six))
    assert len(capacity(tmp_path)) == 2
    assert capacity(tmp_path)[1]["rows"][3]["sources"] == 6
    log["rows"][0]["target"] = 3
    (tmp_path / "onnx-live.json").write_text(json.dumps(log))
    with pytest.raises(ValueError, match="matrix"):
        capacity(tmp_path)
    (tmp_path / "export.json").write_text(json.dumps({"sha256": "another"}))
    with pytest.raises(ValueError, match="artifacts"):
        capacity(tmp_path)


def test_runtime_device_and_digest_are_paired(tmp_path, monkeypatch):
    engine = Engine(tmp_path)
    engine.devices = ["cuda", "cpu"]
    engine.onnx_devices = ["cpu"]
    monkeypatch.setattr(engine, "valid", lambda key: True)
    path = tmp_path / inference.ONNX_PATH
    path.parent.mkdir(parents=True)
    path.write_bytes(b"test export")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(inference, "ONNX_DIGEST", digest)
    ready = engine.ready(False)
    assert ready["defaults"]["runtime"] == "pytorch"
    opts = {"runtime": "onnx", "device": "cpu"}
    model, cfg = settings(opts, ready)
    assert model["artifact_digest"] == digest and inference.provider(cfg) == "CPUExecutionProvider"
    assert ready["models"][0]["artifact_digest"] != digest
    for override, code in [({"device": "cuda"}, 503), ({"model_id": "yolo26n-ppe"}, 422)]:
        with pytest.raises(Problem) as error:
            settings(opts | override, ready)
        assert error.value.status == code
    path.write_bytes(b"changed")
    assert engine.ready(False)["models"][0]["supported_runtimes"] == ["pytorch"]
    with pytest.raises(Problem):
        engine.predict(None, cfg)
    assert engine.ready(False)["models"][0]["failed_runtime"] == "onnx"


def test_switch_runtime_on_same_device_and_fail_closed(monkeypatch):
    engine = Engine()
    engine.devices = engine.onnx_devices = ["cpu"]
    monkeypatch.setattr(engine, "valid", lambda key: True)
    monkeypatch.setattr(engine, "_verified", lambda *_: True)
    calls = []

    def load(device):
        calls.append(device)
        return SimpleNamespace(predict_many=lambda images, configs: [[] for _ in images])

    monkeypatch.setattr(engine, "load_onnx", load)
    _, cfg = settings({"runtime": "onnx"}, engine.ready(False))
    engine.loaded = (cfg["model_id"], "cpu", "pytorch")
    engine.model = object()
    assert engine.predict(None, cfg) == engine.predict(None, cfg) == []
    assert calls == ["cpu"]
    assert engine.ready(False)["models"][0]["loaded_runtime"] == "onnx"
    with pytest.raises(Problem):
        engine.predict_many([None, None], [cfg, dict(cfg, runtime="pytorch")])
    assert engine.loaded is None and engine.model is None

    def unavailable(device):
        raise RuntimeError("internal provider failure")

    monkeypatch.setattr(engine, "load_onnx", unavailable)
    with pytest.raises(Problem) as failure:
        engine.predict(None, cfg)
    assert failure.value.code == "inference_failed"
    assert "internal" not in failure.value.message


def test_refuse_silent_ort_fallback(monkeypatch):
    session = SimpleNamespace(
        disable_fallback=lambda: None, get_providers=lambda: ["CPUExecutionProvider"]
    )
    fake = SimpleNamespace(
        get_available_providers=lambda: ["CPUExecutionProvider", "CUDAExecutionProvider"],
        InferenceSession=lambda *args, **kwargs: session,
        SessionOptions=SimpleNamespace,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    with pytest.raises(RuntimeError, match="fallback"):
        OnnxDetector(b"fixture", "cuda")
