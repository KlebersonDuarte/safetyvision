import hashlib
import json
from types import SimpleNamespace

import pytest

from scripts import pilot


def test_stage_copies_only_verified_non_test_pairs(tmp_path, monkeypatch):
    rows = []
    digest = hashlib.sha256(b"sample").hexdigest()
    for split in ("train", "val", "test"):
        rows.append(
            {
                "split": split,
                "file": "a.jpg",
                "counts": {"person": 2},
                "image_sha256": digest,
                "label_sha256": digest,
            }
        )
        if split != "test":
            for folder, name in (("images", "a.jpg"), ("labels", "a.txt")):
                target = tmp_path / folder / split / name
                target.parent.mkdir(parents=True)
                target.write_bytes(b"sample")
    data = "\n".join(map(json.dumps, rows)).encode()
    (tmp_path / "manifest.jsonl").write_bytes(data)
    monkeypatch.setattr(pilot, "MANIFEST_SHA", hashlib.sha256(data).hexdigest())
    staged = tmp_path / "copy"
    _, counts = pilot.stage(tmp_path, staged)
    assert counts == {"person": 2}
    assert (staged / "images/train/a.jpg").read_bytes() == b"sample"
    assert not (staged / "images/test").exists()
    assert "test" not in json.loads((staged / "data.yaml").read_text())
    (tmp_path / "labels/train/a.txt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        pilot.stage(tmp_path, tmp_path / "retry")


@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_metrics(value):
    with pytest.raises(ValueError):
        pilot.scores([value, 0.2, 0.1, 0.1])


def test_person_scores_require_correct_class_and_support():
    values = [0.5, 0.4, 0.3, 0.2]
    box = SimpleNamespace(
        ap_class_index=[0], class_result=lambda i: values, mean_results=lambda: values
    )
    metrics = SimpleNamespace(box=box, nt_per_class=[748])
    report = pilot.summarize(metrics, {"person": 748}, True)
    assert list(report["classes"]) == ["person"]
    assert report["classes"]["person"]["ap50_95"] == 0.2
    with pytest.raises(ValueError, match="classes"):
        pilot.summarize(metrics, {"person": 748}, False)
    with pytest.raises(ValueError, match="support"):
        pilot.summarize(metrics, {"person": 700}, True)


def test_incomplete_run_is_preserved(tmp_path, monkeypatch):
    def fail(*args):
        raise RuntimeError("GPU unavailable")

    output = tmp_path / "pilot"
    monkeypatch.setattr(pilot, "experiment", fail)
    monkeypatch.setattr("sys.argv", ["pilot", "data", "weights", str(output)])
    with pytest.raises(RuntimeError, match="GPU"):
        pilot.main()
    assert json.loads((output / "run.json").read_text()) == {"status": "incomplete"}
    with pytest.raises(FileExistsError):
        pilot.main()


def test_final_charts_use_only_metrics(tmp_path):
    from PIL import Image

    from scripts.pilot_charts import render

    pilot.save(tmp_path, {"status": "incomplete"})
    with pytest.raises(ValueError, match="complete pilot"):
        render(tmp_path)
    metrics = dict.fromkeys(pilot.SCORES, 0.6)
    epoch = {
        "metrics/precision(B)": 0.8,
        "metrics/recall(B)": 0.5,
        "metrics/mAP50(B)": 0.6,
        "metrics/mAP50-95(B)": 0.4,
        "train/box_loss": 1.1,
        "train/cls_loss": 1.5,
        "val/box_loss": 1.3,
        "val/cls_loss": 1.7,
    }
    pilot.save(
        tmp_path,
        {
            "status": "complete",
            "baseline": {"mean": metrics},
            "pilot_person": {"mean": metrics},
            "pilot_all": {"classes": {k: {"boxes": 10, **metrics} for k in pilot.NAMES}},
            "history": [{"epoch": i, **epoch} for i in range(1, 6)],
        },
    )
    render(tmp_path)
    for name in ("people", "classes", "learning"):
        with Image.open(tmp_path / f"{name}.png") as chart:
            chart.verify()
