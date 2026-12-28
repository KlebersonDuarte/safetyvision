"""Prepare five silent, single-shot MP4 fixtures from two pinned research sources."""

import argparse
import hashlib
from fractions import Fraction
from pathlib import Path

import av

SOURCES = {
    "source.webm": "017422936ccbab19830136730acec895fb788a06b6e1b195a3cb300530d2728a",
    "scaffold.ogv": "9f2fa8cd23231c6200316fb7f0b19d721756a96efc05b690f502b3a1aac2ce66",
}
# Source start in milliseconds, then number of consecutive frames.
SHOTS = {
    "control": ("source.webm", 48000, 48),
    "close": ("source.webm", 9000, 120),
    "pan": ("source.webm", 87500, 60),
    "pair": ("scaffold.ogv", 0, 96),
    "rails": ("scaffold.ogv", 44000, 336),
}


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def decode(path, expected):
    """Strictly read the local lab fixtures. No arbitrary uploads or network sources."""
    if not 0 < path.stat().st_size <= 100 * 1024**2:
        raise ValueError("Invalid fixture size")
    with path.open("rb") as file, av.open(file, format="mp4") as source:
        if len(source.streams) != 1 or len(source.streams.video) != 1:
            raise ValueError("Expected one silent video stream")
        stream = source.streams.video[0]
        codec = stream.cctx
        if codec.name != "h264" or (codec.width, codec.height) != (1280, 720):
            raise ValueError("Unexpected fixture format")
        count = 0
        last = None
        for frame in source.decode(stream):
            if frame.pts is None or frame.is_corrupt or (frame.width, frame.height) != (1280, 720):
                raise ValueError("Invalid frame")
            us = round(frame.pts * frame.time_base * 1_000_000)
            if (last is None and us != 0) or (last is not None and not 33333 <= us - last <= 50000):
                raise ValueError("Unexpected fixture timing")
            if count >= expected or us >= 60_000_000:
                raise ValueError("Unexpected clip length")
            last = us
            count += 1
            yield us, frame
        if count != expected:
            raise ValueError("Incomplete clip")


def extract(path, start_ms, count, output):
    times = []
    with av.open(str(path)) as source, av.open(str(output), mode="w", format="mp4") as target:
        stream = source.streams.video[0]
        encoded = target.add_stream("libx264", rate=stream.average_rate)
        encoded.cctx.width, encoded.cctx.height = 1280, 720
        encoded.cctx.pix_fmt = "yuv420p"
        encoded.cctx.time_base = Fraction(1, 1_000_000)
        encoded.cctx.options = {"crf": "18", "preset": "veryfast"}
        if start_ms:
            source.seek(start_ms * 1000, backward=True)
        for frame in source.decode(stream):
            stamp = frame.pts * frame.time_base
            if stamp * 1000 < start_ms:
                continue
            if not times:
                if stamp * 1000 >= start_ms + 50:
                    raise ValueError("Seek skipped the first frame")
                origin = stamp
            times.append(round((stamp - origin) * 1_000_000))
            scaled = frame.reformat(width=1280, height=720, format="yuv420p")
            scaled.pts = times[-1]
            scaled.time_base = encoded.cctx.time_base
            target.mux(encoded.encode(scaled))
            if len(times) == count:
                break
        target.mux(encoded.encode())
    if [us for us, _ in decode(output, count)] != times:
        raise ValueError("Timestamp mismatch after encoding")


def prepare(root, output):
    for filename, sha in SOURCES.items():
        if digest(root / filename) != sha:
            raise ValueError("Unexpected source digest")
    output.mkdir()
    for name, (source, start, count) in SHOTS.items():
        extract(root / source, start, count, output / f"{name}.mp4")
        print(name, count)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    prepare(args.root, args.output)
