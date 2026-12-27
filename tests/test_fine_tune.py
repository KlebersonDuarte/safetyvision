import hashlib
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from scripts import fine_tune as ft
from scripts import tuning_report as report
from scripts.pilot import SCORES, save
from scripts.pilot_charts import curves
from scripts.prepare_ppe import NAMES
from scripts.verify_ppe import MANIFEST_SHA


@pytest.mark.parametrize("body", ["", "2,0.5", "1,nan", "1,-0.1", "1,1.1", "1,0.2\n1,0.3"])
def test_invalid_history(tmp_path, body):
    file = tmp_path / "results.csv"
    file.write_text("epoch,metrics/mAP50-95(B)\n" + body)
    with pytest.raises(ValueError):
        ft.history(file)


def test_initial_and_full_curves(tmp_path):
    keys = [
        "metrics/mAP50-95(B)",
        "metrics/mAP50(B)",
        "metrics/precision(B)",
        "metrics/recall(B)",
        "train/box_loss",
        "val/box_loss",
        "train/cls_loss",
        "val/cls_loss",
    ]
    file = tmp_path / "results.csv"
    file.write_text(
        "epoch,"
        + ",".join(keys)
        + "\n"
        + "".join(f"{i}" + ",0.4" * len(keys) + "\n" for i in range(1, ft.TRAIN["epochs"] + 1))
    )
    rows = ft.history(file)
    for subset in (rows[:1], rows):
        curves(tmp_path / "plot.png", subset, "YOLO26s")
        with Image.open(tmp_path / "plot.png") as chart:
            chart.verify()


def test_failure_preserved_and_no_overwrite(tmp_path, monkeypatch):
    def fail(*args):
        raise RuntimeError("CUDA unavailable")

    monkeypatch.setattr(ft, "train", fail)
    out = tmp_path / "out"
    with pytest.raises(RuntimeError):
        ft.run(None, None, out)
    assert json.loads((out / "run.json").read_text())["status"] == "incomplete"
    with pytest.raises(FileExistsError):
        ft.run(None, None, out)


def test_pair_checks_inputs_and_serializes_jobs(tmp_path, monkeypatch):
    digest = hashlib.sha256(b"ok").hexdigest()
    monkeypatch.setattr(ft, "CHECKPOINTS", dict.fromkeys(ft.CHECKPOINTS, digest))
    for name in ft.CHECKPOINTS:
        (tmp_path / name).write_bytes(b"ok")
    calls = []
    monitor = SimpleNamespace(
        terminate=lambda: calls.append("stop"), wait=lambda: calls.append("wait")
    )
    monkeypatch.setattr(ft.subprocess, "Popen", lambda *a, **k: monitor)

    def run(args, check):
        assert check and args[-1] == "--single"
        calls.append(args[-2])

    monkeypatch.setattr(ft.subprocess, "run", run)
    out = tmp_path / "out"
    ft.pair(tmp_path, tmp_path, out)
    assert calls == [str(out / "yolo26s"), str(out / "yolo26n"), "stop", "wait"]
    (tmp_path / "yolo26n.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        ft.pair(tmp_path, tmp_path, tmp_path / "other")
    assert not (tmp_path / "other").exists()


def completed(folder, name):
    path = folder / name / "fit/weights"
    path.mkdir(parents=True)
    (path / "best.pt").write_bytes(b"selected")
    metrics = dict.fromkeys(SCORES, 0.5)
    person = dict(mean=metrics, classes={"person": metrics})
    record = dict(
        status="complete",
        model=name,
        manifest=MANIFEST_SHA,
        training=ft.TRAIN,
        evaluation=ft.EVAL,
        base_weights=ft.CHECKPOINTS[name + ".pt"],
        selected_weights=hashlib.sha256(b"selected").hexdigest(),
        settings=dict(imgsz=960, seed=42),
        history=[{"metrics/mAP50-95(B)": 0.5}],
        best_epoch=1,
        baseline=person,
        tuned_person=person,
        tuned_all=dict(mean=metrics, classes=dict.fromkeys(NAMES, metrics)),
    )
    save(folder / name, record)
    return record


def test_report_transitions_and_integrity(tmp_path):
    (tmp_path / "gpu.csv").write_text("header\ntime,65.2,90,6800,125.5\npartial")
    assert report.build(tmp_path, True)
    assert "queued" in (tmp_path / "index.html").read_text(encoding="utf-8")
    completed(tmp_path, "yolo26s")
    assert report.build(tmp_path, True)
    assert not (tmp_path / "scores.png").exists()
    completed(tmp_path, "yolo26n")
    assert not report.build(tmp_path, True)
    page = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "refresh" not in page and "65 °C" in page
    for name in ("scores", "classes"):
        with Image.open(tmp_path / f"{name}.png") as chart:
            chart.verify()
    (tmp_path / "yolo26s/fit/weights/best.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        report.build(tmp_path)


@pytest.mark.parametrize(
    "change",
    [
        {"best_epoch": 0},
        {"manifest": "other"},
        {"training": {}},
        {"settings": {"imgsz": 640, "seed": 42}},
    ],
)
def test_report_rejects_different_runs(tmp_path, change):
    record = completed(tmp_path, "yolo26s")
    save(tmp_path / "yolo26s", record | change)
    with pytest.raises(ValueError):
        report.read_run(tmp_path, "yolo26s")


def interrupted(tmp_path):
    old = tmp_path / "yolo26s"
    data = completed(tmp_path, "yolo26s")
    csv_file = old / "fit/results.csv"
    csv_file.write_text("epoch,time,metrics/mAP50-95(B)\n1,5,0.5\n2,12,0.4\n")
    data.update(
        torch="test",
        ultralytics="test",
        status="training",
        history=ft.history(csv_file),
        peak_reserved=3,
        peak_allocated=2,
    )
    save(old, data)
    return old, data


def test_restore_trims_discarded_epochs_and_preserves_source(tmp_path):
    old, data = interrupted(tmp_path)
    new = tmp_path / "restored"
    csv_file = old / "fit/results.csv"
    original = csv_file.read_bytes()
    record = data.copy()
    checkpoint = ft.restore(old, data["selected_weights"], new, record)
    assert checkpoint.read_bytes() == b"selected"
    assert csv_file.read_bytes() == original
    assert ft.history(new / "fit/results.csv") == data["history"][:1]
    assert record["prior_seconds"] == 5 and record["resumed_epoch"] == 1
    with pytest.raises(FileExistsError):
        ft.restore(old, data["selected_weights"], new, data)


@pytest.mark.parametrize(
    "change",
    [
        {"status": "complete"},
        {"best_epoch": 5},
        {"history": []},
        {"torch": "changed"},
        {"best_epoch": 0},
    ],
)
def test_reject_unsafe_restore(tmp_path, change):
    old, record = interrupted(tmp_path)
    save(old, record | change)
    out = tmp_path / "restored"
    with pytest.raises(ValueError):
        ft.restore(old, record["selected_weights"], out, record)
    assert not out.exists()


def test_reject_truncated_checkpoint(tmp_path):
    old, record = interrupted(tmp_path)
    (old / "fit/weights/best.pt").write_bytes(b"")
    with pytest.raises(ValueError, match="digest"):
        ft.restore(old, record["selected_weights"], tmp_path / "new", record)


def test_repeated_resume_corrects_elapsed_time(tmp_path):
    old, record = interrupted(tmp_path)
    record.update(resumed_epoch=1, prior_seconds=5, best_epoch=2)
    record["history"][1]["time"] += 5
    save(old, record)
    out = tmp_path / "restored"
    ft.restore(old, record["selected_weights"], out, record)
    assert ft.history(out / "fit/results.csv")[-1]["time"] == 17


def test_watch_stops_on_stale_gpu_samples(tmp_path, monkeypatch):
    csv_file = tmp_path / "gpu.csv"
    csv_file.write_text("header\n")
    monkeypatch.setattr(report.time, "time", lambda: csv_file.stat().st_mtime + 180)
    assert not report.build(tmp_path, True)
    assert "Telemetry stopped" in (tmp_path / "index.html").read_text(encoding="utf-8")


def test_replay_requires_the_selected_checkpoint_and_matching_metrics(tmp_path):
    from scripts.resolution_benchmark import ROUNDS, WARMUP
    from scripts.tuned_validation import verify_replay

    run = completed(tmp_path, "yolo26s")
    env = dict(torch="test", ultralytics="test", gpu="test", cuda="test")
    run.update(env)
    quality = dict(mean=run["tuned_all"]["mean"], **env)
    timing = dict(
        mode="pipeline",
        resolution=960,
        manifest=MANIFEST_SHA,
        weights=run["selected_weights"],
        batch=1,
        precision="FP32",
        warmup=WARMUP,
        rounds=ROUNDS,
        samples_ms=[20] * 204 * ROUNDS,
        peak_allocated=1,
        peak_reserved=2,
        process_peak_rss=3,
        **env,
    )
    assert verify_replay(run, quality, timing)["fps"] == 50
    for change in ({"gpu": "other"}, {"weights": "other"}, {"resolution": 640}):
        with pytest.raises(ValueError):
            verify_replay(run, quality, timing | change)
    with pytest.raises(ValueError, match="reproduce"):
        verify_replay(run, quality | {"mean": dict.fromkeys(SCORES, 0.51)}, timing)
    with pytest.raises(ValueError, match="Incompatible"):
        verify_replay(run | {"status": "training"}, quality, timing)


def test_tuned_review_rejects_incomplete_model_before_loading_weights(tmp_path):
    from scripts.tuned_validation import measure

    with pytest.raises(ValueError, match="Complete training"):
        measure(tmp_path, tmp_path, tmp_path, "yolo26s", "quality")
