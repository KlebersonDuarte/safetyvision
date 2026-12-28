"""Replay the paired video traces as aggregate timelines and a person-free schematic."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

import av

from safetyvision.temporal import POLICY
from scripts.pilot_charts import BLUE, GRAY, NAVY, ORANGE, TEAL, canvas, text
from scripts.video_clips import SHOTS

LABELS = dict(
    control="Roof control",
    close="Close view",
    pan="Camera pan",
    pair="Scaffold pair",
    rails="Behind rails",
)


def signals(row):
    return [signal for p in row["people"] for signal in p["signals"].values()]


def summarize(rows):
    """A streak counts once at its first frame above each duration threshold."""
    people = [p for r in rows for p in r["people"]]
    assessments = [s for r in rows for s in signals(r)]
    result = dict(
        frames=len(rows),
        with_person=sum(bool(r["people"]) for r in rows),
        masks=sum(bool(r["reasons"]) for r in rows),
        person_boxes=len(people),
        adjacent=len({p["adjacent"] for p in people}),
        resumed=len({p["track"] for p in people}),
        recoveries=sum(p["resumed"] for p in people),
        raw=sum(s["samples"] > 0 for s in assessments),
        streaks=sum(s["samples"] == 1 for s in assessments),
        persistent=sum(s["persistent"] for s in assessments),
    )
    for ms in (200, 400, 800):
        active = set()
        starts = hits = 0
        for row in rows:
            now = {
                (person["track"], item)
                for person in row["people"]
                for item, s in person["signals"].items()
                if s["samples"] >= POLICY["min_samples"] and s["elapsed_us"] >= ms * 1000
            }
            starts += len(now - active)
            hits += len(now)
            active = now
        result[f"starts_{ms}"] = starts
        result[f"hits_{ms}"] = hits
    if result["hits_400"] != result["persistent"]:
        raise ValueError("Unexpected persistence trace")
    return result


def timeline(draw, rows, x, y, width):
    for i, row in enumerate(rows):
        flags = (
            bool(row["people"]),
            row["counts"]["possible_missing_items"] > 0,
            any(s["persistent"] for s in signals(row)),
        )
        for j, (flag, color) in enumerate(zip(flags, (BLUE, ORANGE, TEAL), strict=True)):
            left = x + width * i // len(rows)
            right = x + width * (i + 1) // len(rows) - 1
            top = y + j * 16
            draw.rectangle((left, top, right, top + 11), fill=color if flag else "#dce6e9")


def chart(traces, totals):
    image, draw = canvas(
        785,
        "SafetyVision    /    What survives 400 ms?",
        "Each strip spans one shot. A colored mark means at least one match in that frame.",
    )
    for x, color, label in [
        (32, BLUE, "Person detected"),
        (318, ORANGE, "Possible absence"),
        (645, TEAL, "Persistent evidence"),
    ]:
        draw.rectangle((x, 138, x + 23, 152), fill=color)
        text(draw, x + 35, 144, label, 20, bold=True)
    text(draw, 886, 194, "Track starts", 17, GRAY, True)
    text(draw, 1045, 194, "Streaks", 17, GRAY, True)
    for i, (name, rows) in enumerate(traces.items()):
        y = 220 + i * 89
        a = summarize(rows)
        text(draw, 32, y + 9, LABELS[name], 20, bold=True)
        text(draw, 32, y + 36, f"{len(rows)} frames", 16, GRAY)
        timeline(draw, rows, 223, y, 632)
        for x, before, after in [(895, "adjacent", "resumed"), (1045, "streaks", "starts_400")]:
            text(draw, x, y + 21, f"{a[before]} to {a[after]}", 22, NAVY, True)
    draw.rectangle((0, 666, 1180, 785), fill=NAVY)
    text(
        draw,
        32,
        696,
        f"Track starts   {totals['adjacent']} to {totals['resumed']}     /     "
        f"Possible absence streaks   {totals['streaks']}     /     "
        f"Reaching 400 ms   {totals['starts_400']}",
        23,
        "white",
        True,
    )
    text(
        draw,
        32,
        744,
        "Track starts compare adjacent matching with short recovery. "
        "Streaks count consecutive item signals.",
        18,
        "#c5e0df",
    )
    return image


def schematic(name, rows, row):
    image, draw = canvas(
        664,
        "SafetyVision    /    " + LABELS[name],
        "Schematic replay    /    Temporary boxes only    /    Human review required",
    )
    draw.rectangle((32, 136, 736, 532), fill="#e1e9ec")
    for p in row["people"]:
        x, y, r, b = [v * 0.55 for v in p["box"]]
        color = (
            TEAL
            if any(s["persistent"] for s in p["signals"].values())
            else (ORANGE if any(s["samples"] for s in p["signals"].values()) else BLUE)
        )
        draw.rectangle((32 + x, 136 + y, 32 + r, 136 + b), outline=color, width=4)
        text(draw, 34 + x, max(122, 120 + y), f"T{p['track']}", 17, color, True)
    if not row["people"]:
        text(draw, 384, 334, "No person detected", 23, GRAY, True, "mm")
    text(draw, 775, 161, f"Frame {row['index']}    /    {row['us'] / 1e6:.3f} s", 22, NAVY, True)
    for j, (label, n, color) in enumerate(
        [
            ("Person boxes", len(row["people"]), BLUE),
            ("Possible absences", row["counts"]["possible_missing_items"], ORANGE),
            ("Persistent items", sum(s["persistent"] for s in signals(row)), TEAL),
        ]
    ):
        text(draw, 775, 229 + 58 * j, label, 21, color, True)
        text(draw, 1120, 229 + 58 * j, str(n), 28, color, True, "rm")
    text(draw, 775, 418, "Gap recovery restores a number.", 19, GRAY)
    text(draw, 775, 451, "Evidence restarts after a miss.", 19, GRAY)
    text(draw, 775, 494, "Boxes can overlap or duplicate.", 19, NAVY, True)
    timeline(draw, rows, 32, 559, 1116)
    left = 32 + 1116 * row["index"] // len(rows)
    draw.line((left, 551, left, 611), fill=NAVY, width=3)
    text(
        draw,
        32,
        634,
        "Person boxes   /   Possible absence   /   Persistent evidence"
        "       •       Time runs from left to right",
        18,
        GRAY,
    )
    return image


def render(traces, output):
    times = []
    origin = 0
    with av.open(str(output / "replay.mp4"), mode="w", format="mp4") as dst:
        stream = dst.add_stream("libx264", rate=24)
        stream.cctx.width, stream.cctx.height = 1180, 664
        stream.cctx.pix_fmt = "yuv420p"
        stream.cctx.time_base = Fraction(1, 1_000_000)
        for name, rows in traces.items():
            for row in rows:
                image = schematic(name, rows, row)
                if (name, row["index"]) in {("pair", 60), ("rails", 159), ("control", 40)}:
                    image.save(output / f"{name}.png")
                frame = av.VideoFrame.from_image(image)
                frame.pts = origin + row["us"]
                times.append(frame.pts)
                frame.time_base = stream.cctx.time_base
                dst.mux(stream.encode(frame))
            origin = times[-1] + rows[-1]["us"] - rows[-2]["us"]
        dst.mux(stream.encode())
    with av.open(str(output / "replay.mp4")) as check:
        if (
            check.streams.audio
            or [round(f.pts * f.time_base * 1_000_000) for f in check.decode(video=0)] != times
        ):
            raise ValueError("Replay verification failed")


def build(root, output):
    timing = json.loads((root / "timing.json").read_text())
    if timing["temporal"] != POLICY:
        raise ValueError("Mismatched temporal policy")
    traces = {}
    summaries = {}
    for name, (_, _, count) in SHOTS.items():
        rows = [json.loads(line) for line in (root / f"{name}.jsonl").read_text().splitlines()]
        if len(rows) != count or any(
            r["index"] != i or (i and r["us"] <= rows[i - 1]["us"]) for i, r in enumerate(rows)
        ):
            raise ValueError("Incomplete or unordered trace")
        traces[name] = rows
        summaries[name] = summarize(rows)
    total = {k: sum(s[k] for s in summaries.values()) for k in summaries["control"]}
    output.mkdir()
    chart(traces, total).save(output / "timeline.png")
    render(traces, output)
    (output / "summary.json").write_text(
        json.dumps(dict(total=total, shots=summaries, timing=timing), indent=2, allow_nan=False)
    )
    print(total)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trace", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    build(args.trace, args.output)
