"""Check the local H.264 stack with an in-memory, irregularly timed clip."""

from fractions import Fraction
from io import BytesIO

import av
import numpy as np
import pytest


def test_silent_h264_preserves_order_and_presentation_times():
    buffer = BytesIO()
    timestamps_ms = [0, 40, 100, 140]
    levels = [20, 70, 130, 210]
    with av.open(buffer, mode="w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=25)
        stream.cctx.width, stream.cctx.height = 96, 64
        stream.cctx.pix_fmt = "yuv420p"
        stream.codec_context.time_base = Fraction(1, 1000)
        for timestamp, level in zip(timestamps_ms, levels, strict=True):
            pixels = np.full((64, 96, 3), level, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts = timestamp
            frame.time_base = Fraction(1, 1000)
            container.mux(stream.encode(frame))
        container.mux(stream.encode())

    buffer.seek(0)
    with av.open(buffer) as container:
        assert not container.streams.audio
        assert container.streams.video[0].codec_context.name == "h264"
        frames = list(container.decode(video=0))
        assert [frame.pts * frame.time_base * 1000 for frame in frames] == timestamps_ms
        brightness = [frame.to_ndarray(format="rgb24").mean() for frame in frames]
        assert brightness == pytest.approx(levels, abs=5)


def test_corrupt_video_fails_to_decode():
    with pytest.raises(av.error.InvalidDataError):
        av.open(BytesIO(b"invalid video"), format="mp4")
