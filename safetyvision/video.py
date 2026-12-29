"""Bounded local H.264 decoding, timed annotation and independent output verification."""

import time
from contextlib import contextmanager
from fractions import Fraction

import av
from PIL import Image, ImageDraw, ImageFont

from safetyvision.duplicates import nested_people
from safetyvision.images import Problem
from safetyvision.inference import review
from safetyvision.temporal import ShotTracker

MAX_BYTES = 100 * 1024**2
MAX_FRAMES = 1800
MAX_SECONDS = 60
CLOCK = Fraction(1, 1_000_000)
COLORS = {
    "person": "#6944ed",
    "helmet": "#1672dd",
    "vest": "#008661",
    "no_helmet": "#ca4a09",
    "no_vest": "#ca4a09",
}


def invalid():
    return Problem(422, "invalid_media", "Choose a complete, decodable MP4 video.")


def timing():
    return Problem(422, "invalid_timing", "The video has missing or inconsistent frame timing.")


def limit():
    return Problem(422, "video_limit", "Use up to 60 seconds, 30 FPS and 1920 × 1080 or portrait.")


def deny_nested(*args):
    raise OSError("Nested resources are disabled")


@contextmanager
def source(file):
    file.seek(0)
    with av.open(
        file,
        format="mp4",
        io_open=deny_nested,
        options={"enable_drefs": "0", "use_absolute_path": "0", "protocol_whitelist": "none"},
    ) as container:
        if len(container.streams.video) != 1:
            raise invalid()
        stream = container.streams.video[0]
        stream.cctx.thread_count = 2
        stream.cctx.options = {"err_detect": "explode"}
        yield container, stream


def probe(file, mime):
    file.seek(0)
    header = file.read(12)
    if (
        mime not in (None, "application/octet-stream", "video/mp4")
        or header[4:8] != b"ftyp"
        or header[8:12]
        not in (
            b"isom",
            b"iso2",
            b"iso4",
            b"iso5",
            b"iso6",
            b"mp41",
            b"mp42",
            b"avc1",
            b"M4V ",
            b"MSNV",
            b"dash",
        )
    ):
        raise Problem(415, "unsupported_format", "Choose an MP4 file with H.264 video.")
    try:
        with source(file) as (_, stream):
            codec = stream.cctx
            if codec.name != "h264":
                raise Problem(415, "unsupported_codec", "Use H.264 video inside MP4.")
            w, h = codec.width, codec.height
            if min(w, h) <= 0:
                raise invalid()
            if max(w, h) > 1920 or min(w, h) > 1080 or stream.frames > MAX_FRAMES:
                raise limit()
            if not stream.time_base or not stream.duration or stream.duration <= 0:
                raise timing()
            duration = stream.duration * stream.time_base
            rate = stream.average_rate
            if duration > MAX_SECONDS or (rate and rate > 30) or stream.frames > 30 * duration:
                raise limit()
            return dict(
                width=w,
                height=h,
                expected_frames=stream.frames or None,
                duration_us=round(duration / CLOCK),
                time_base=str(stream.time_base),
                average_rate=str(rate) if rate else None,
            )
    except (av.FFmpegError, ValueError, OverflowError, EOFError) as exc:
        raise invalid() from exc


def flag_overlaps(frame):
    """Point to the full-body alternative without suppressing either review."""
    tracks = {t["person_detection_id"]: t for t in frame["tracks"]}
    boxes = {i: frame["detections"][i]["box"] for i in tracks}
    for inner, outer in nested_people(boxes).items():
        tracks[inner]["possible_duplicate_of"] = tracks[outer]["track"]


def annotate(image, frame):
    width, height = image.size
    unit = max(1, round(min(width, height) / 310))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=max(9, round(min(width, height) * 0.026)))
    for item in frame["detections"]:
        draw.rectangle(item["box"], outline=COLORS[item["label"]], width=unit)
    for track in frame["tracks"]:
        person = frame["detections"][track["person_detection_id"]]
        left, top, _, _ = person["box"]
        caption = f"#{track['track']}   {person['score']:.0%}"
        if "possible_duplicate_of" in track:
            caption += f"   Check vs #{track['possible_duplicate_of']}"
        _, _, w, h = draw.textbbox((0, 0), caption, font=font)
        x = max(0, min(int(left), width - w - 8))
        y = max(0, int(top) - h - 7)
        draw.rectangle((x, y, x + w + 8, y + h + 6), fill=COLORS["person"])
        draw.text((x + 4, y + 2), caption, font=font)
    notice = "SafetyVision  /  Human review only"
    if width < 310:
        notice = "Review only"
    _, _, w, h = draw.textbbox((0, 0), notice, font=font)
    draw.rectangle((0, height - h - 9, w + 12, height), fill="#161d34")
    draw.text((5, height - h - 6), notice, font=font)
    if width % 2 or height % 2:
        padded = Image.new("RGB", (width + width % 2, height + height % 2))
        padded.paste(image)
        image = padded
    return image


def encode(job, engine):
    tracker = ShotTracker(resume=True)
    info = job.info
    with (
        source(job.original) as (container, stream),
        av.open(job.annotated, "w", format="mp4") as output,
    ):
        target = output.add_stream("libx264", rate=30)
        codec = target.cctx
        codec.pix_fmt = "yuv420p"
        codec.time_base = CLOCK
        codec.max_b_frames = 0
        codec.options = {"preset": "veryfast", "crf": "21", "tune": "zerolatency"}
        stamps = []
        last_end = None
        pending = None
        decoding = time.perf_counter()
        for i, raw in enumerate(container.decode(stream)):
            job.check()
            start = time.perf_counter()
            if i >= MAX_FRAMES:
                raise limit()
            if raw.is_corrupt or (raw.width, raw.height) != (info["width"], info["height"]):
                raise invalid()
            if raw.pts is None or not raw.time_base or raw.rotation % 90:
                raise timing()
            pts = raw.pts * raw.time_base
            if not i:
                origin = pts
                rotation = raw.rotation
            if raw.rotation != rotation:
                raise invalid()
            stamp = round((pts - origin) / CLOCK)
            if stamps and stamp <= stamps[-1]:
                raise timing()
            if stamp >= MAX_SECONDS * 1_000_000:
                raise limit()
            stamps.append(stamp)
            last_end = (
                round((pts - origin + raw.duration * raw.time_base) / CLOCK)
                if raw.duration
                else None
            )
            image = raw.to_image()
            if rotation:
                image = image.rotate(rotation, expand=True)
            if not i:
                codec.width = image.width + image.width % 2
                codec.height = image.height + image.height % 2
            frame = review(
                engine, image, job.model, job.config, job.run_id, start, i, stamp, tracker
            )
            flag_overlaps(frame)
            job.check()
            drawing = time.perf_counter()
            annotated = av.VideoFrame.from_image(annotate(image, frame))
            encoding = time.perf_counter()
            annotated.pts = stamp
            annotated.time_base = CLOCK
            packets = target.encode(annotated)
            if len(packets) != 1:
                raise Problem(
                    500, "encoding_failed", "The video encoder could not preserve timing."
                )
            if pending is not None:
                pending.duration = stamp - stamps[-2]
                output.mux(pending)
            pending = packets[0]
            frame["timings"].update(
                decode_ms=(start - decoding) * 1000,
                overlay_ms=(encoding - drawing) * 1000,
                encode_ms=(time.perf_counter() - encoding) * 1000,
            )
            job.append(frame, raw.pts)
            decoding = time.perf_counter()
        if not stamps or (info["expected_frames"] and len(stamps) != info["expected_frames"]):
            raise invalid()
        if (
            last_end is None
            or abs(last_end - info["duration_us"]) > 1
            or stamps[-1] >= info["duration_us"]
        ):
            raise timing()
        if len(stamps) * 1_000_000 > 30 * info["duration_us"] + 15:
            raise limit()
        pending.duration = info["duration_us"] - stamps[-1]
        output.mux(pending)
        output.mux(target.encode())
    return stamps


def render(job, engine):
    try:
        stamps = encode(job, engine)
    except (av.FFmpegError, ValueError, OverflowError, EOFError) as exc:
        raise invalid() from exc
    job.finalizing()
    with source(job.annotated) as (container, stream):
        if container.streams.audio or stream.cctx.name != "h264":
            raise ValueError("Invalid encoded tracks")
        if abs(round(stream.duration * stream.time_base / CLOCK) - job.info["duration_us"]) > 1:
            raise ValueError("Invalid encoded duration")
        for stamp, frame in zip(stamps, container.decode(stream), strict=True):
            job.check()
            if frame.is_corrupt or abs(round(frame.pts * frame.time_base / CLOCK) - stamp) > 1:
                raise ValueError("Invalid encoded presentation time")
