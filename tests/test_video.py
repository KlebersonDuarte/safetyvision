import av
import numpy as np
import pytest

from scripts.segmentation_benchmark import reviewer
from scripts.video_clips import decode, extract
from scripts.video_experiment import observe, trackers
from scripts.video_report import summarize


def test_roundtrip_and_truncation(tmp_path):
    source = tmp_path / "source.mp4"
    output = tmp_path / "tiny.mp4"
    with av.open(str(source), mode="w", format="mp4") as dst:
        stream = dst.add_stream("libx264", rate=24)
        stream.cctx.width, stream.cctx.height = 160, 90
        for value in (0, 60, 120, 180):
            frame = av.VideoFrame.from_ndarray(
                np.full((90, 160, 3), value, dtype=np.uint8), format="rgb24"
            )
            dst.mux(stream.encode(frame))
        dst.mux(stream.encode())
    extract(source, 0, 4, output)
    frames = list(decode(output, 4))
    assert [t for t, _ in frames] == [0, 41667, 83333, 125000]
    assert [frame.to_ndarray(format="rgb24").mean() for _, frame in frames] == pytest.approx(
        [0, 60, 120, 180], abs=5
    )
    for length in (3, 5):
        with pytest.raises(ValueError):
            list(decode(output, length))
    with pytest.raises(ValueError, match="format"):
        list(decode(source, 4))


def test_reject_empty(tmp_path):
    empty = tmp_path / "empty.mp4"
    empty.touch()
    with pytest.raises(ValueError, match="size"):
        list(decode(empty, 4))


def test_frame_pipeline_without_gpu():
    class Boxes:
        def predict(self, image, **kwargs):
            self.boxes = self.data = self
            return [self]

        def cpu(self):
            return self

        def tolist(self):
            return [
                [20, 10, 100, 150, 0.99, 0],
                [34, 12, 80, 48, 0.72, 3],
                [130, 10, 150, 145, 0.24, 0],
            ]

    image = av.VideoFrame.from_ndarray(
        np.random.default_rng(42).integers(0, 255, (160, 160, 3), dtype=np.uint8), format="rgb24"
    )
    review, _, _ = reviewer("geometry", None)

    def stub(rgb, boxes):
        result = review(rgb, boxes)
        result["frame"]["routing"] = {"reasons": []}
        return result

    pair = trackers()
    trace = []
    for us in (0, 200_000, 400_000):
        row = observe(Boxes(), stub, image, pair, us)
        trace.append(row)
        assert len(row["people"]) == row["counts"]["possible_missing_items"] == 1
        assert row["people"][0]["signals"]["helmet"]["persistent"] is (us == 400_000)
    trace.append(dict(people=[], reasons=[]))
    result = summarize(trace * 2)
    assert result["raw"] == 6
    assert result["starts_400"] == result["streaks"] == 2
    assert result["hits_800"] == 0
    trace[2]["people"][0]["signals"]["helmet"]["persistent"] = False
    with pytest.raises(ValueError, match="persistence"):
        summarize(trace)
