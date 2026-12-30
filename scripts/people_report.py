"""Replay pinned detector captures, retaining matched IDs for paired error analysis."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from safetyvision.association import Detection
from safetyvision.images import decode
from safetyvision.inference import LABELS
from safetyvision.pose import overlap
from scripts.association_report import align, ledger
from scripts.calibration import metrics
from scripts.error_review import detection, match
from scripts.external_review import missed_reason, references
from scripts.holdout import ROOT
from scripts.holdout_report import person_review
from scripts.people_benchmark import (
    BLIND_SHA,
    MODES,
    PROFILE,
    combine,
    datasets,
    pixels,
    timing_rows,
)
from scripts.people_sample import REVIEW_COUNT
from scripts.pilot import checked
from scripts.pilot_charts import BLUE, NAVY, TEAL, canvas, text
from scripts.prepare_ppe import Box, parse_labels
from scripts.torso_comparison import CLOTHING, LEDGER_SHA

CAPTURES = {
    "tuned": "cc4296a7e057b211baf738f68803a63393090561276cebc703aeda74d6878d1f",
    "general": "479e7cf70d83a8ff8e5ffb3bf445758bfd9a9fe45823afb6c23f5f5bceea812d",
    "split": "cb6185609c8f8da94b63b70a34db7e303ffed6cf969b779c032ea25e786e2ab5",
    "supplement": "44f4b74ab2c60b907095c95c486fbf92ae23b0dbcad8d6ddfe1f39581ab65b00",
    "paired": "016e92b8da71134f94b9979322ae6c29270479c4a7a406c2d256a5b3cfee9958",
}


def reference_data(folder, key, rows):
    refs = {}
    if key == "chvg":
        readings = json.loads(checked(folder / "blind.json", BLIND_SHA))
        entries = []
        for r in rows:
            refs[r["row_id"]] = [
                Box(0, (x + u) / 1280, (y + v) / 1280, (u - x) / 640, (v - y) / 640)
                for x, y, u, v in r["person"]
            ]
        for row, states in zip(rows[:REVIEW_COUNT], readings, strict=True):
            for e in references(row, states, [None] * len(states)):
                entries.append(dict(row=row["row_id"], **e))
    else:
        for row in rows:
            path = ROOT / "labels/val" / Path(row["file"]).with_suffix(".txt")
            labels = checked(path, row["label_sha256"])
            refs[row["row_id"]], _ = parse_labels(labels.decode(), sum(row["counts"].values()))
        path = Path("runs/ownership-01/ledger.csv")
        checked(path, LEDGER_SHA)
        entries = ledger(path, refs, allow_unlinked=True)
    return refs, entries


def timing(values):
    a = np.asarray(values, dtype=float)
    if not np.isfinite(a).all() or min(a) <= 0:
        raise ValueError("Invalid timing")
    return dict(
        fps=1000 / float(a.mean()), p50=float(np.median(a)), p95=float(np.percentile(a, 95))
    )


def strata(person, height):
    yield "all"
    if person.h * height < 100:
        yield "short"
    if (
        min(
            person.x - person.w / 2,
            person.y - person.h / 2,
            1 - person.x - person.w / 2,
            1 - person.y - person.h / 2,
        )
        <= 0.002
    ):
        yield "edge"


def compare_hits(current, alternative):
    return dict(
        gained=sorted(alternative - current),
        lost=sorted(current - alternative),
        common=len(current & alternative),
    )


def rectangle(ref, w, h):
    left, top = ref.x - ref.w / 2, ref.y - ref.h / 2
    return (left * w, top * h, (left + ref.w) * w, (top + ref.h) * h)


def evaluate(rows, refs, entries, capture, mode):
    records = capture["records"]
    if set(records) != {str(r["row_id"]) for r in rows} or len(capture["timing"]["ms"]) != len(
        rows
    ):
        raise ValueError("Incomplete capture")
    hits = set()
    totals = Counter()
    found = Counter()
    counts = Counter()
    frames = {}
    misses = Counter()
    for row in rows:
        idx = row["row_id"]
        h, w = row.get("height", 640), row.get("width", 640)
        data = records[str(idx)]
        preds = [detection(b, w, h) for b in data["boxes"]]
        labels = refs[idx]
        mapping = align(labels, preds)
        people = [b[2:] for b in data["boxes"] if b[0] == 0]
        for j, ref in enumerate(labels):
            if ref.category:
                continue
            tags = list(strata(ref, h))
            totals.update(tags)
            if j in mapping:
                hits.add((idx, j))
                found.update(tags)
            else:
                misses[missed_reason(rectangle(ref, w, h), people)] += 1
        counts["people"] += sum(p.category == 0 for p in preds)
        if mode != "general" and "member" not in row:
            for i, j, _ in match(labels, preds):
                a = labels[i].category if i is not None else None
                b = preds[j].category if j is not None else None
                if a and a == b:
                    counts["tp"] += 1
                else:
                    counts["fp"] += int(bool(b))
                    counts["fn"] += int(bool(a))
        frames[idx] = dict(links=mapping, reviews=data["reviews"])
    tp = len(hits)
    summary = dict(
        person=metrics(tp, counts["people"] - tp, totals["all"] - tp, 1),
        misses=misses,
        subsets={k: [found[k], v] for k, v in totals.items()},
        detector=timing([v["detector_ms"] for v in records.values()]),
        pipeline=timing(capture["timing"]["ms"]),
        peak_mib=capture["timing"]["allocated_mib"],
    )
    evidence = []
    if mode != "general":
        if counts["tp"] + counts["fn"]:
            summary["ppe"] = metrics(counts["tp"], counts["fp"], counts["fn"], 1)
        review, evidence = person_review(frames, entries)
        summary["alerts"] = review["items"]
        if "member" in rows[0]:
            summary["alerts"] = {CLOTHING: review["items"][CLOTHING]}
        for item, stats in summary["alerts"].items():
            stats["correct_decisive"] = sum(
                d["item"] == item
                and d["actual"] == d["expected"]
                and d["actual"] in ("detected", "potentially_missing")
                for d in evidence
            )
    return summary, hits, evidence


def verify_pair(captures):
    def detections(mode, idx):
        return [
            Detection(LABELS[k], s, tuple(box))
            for k, s, *box in captures[mode]["records"][idx]["boxes"]
        ]

    for idx in captures["tuned"]["records"]:
        tuned = detections("tuned", idx)
        general = detections("general", idx)
        if any(b.label != "person" for b in general):
            raise ValueError("Unexpected generalist output")
        for mode in ("split", "supplement"):
            if detections(mode, idx) != combine(mode, tuned, general):
                raise ValueError(f"Different component predictions in {mode}, row {idx}")


def paired_timing(rows, samples, capture):
    for row, sample in zip(timing_rows(rows), samples, strict=True):
        idx = row["row_id"]
        if idx != sample["row"] or sample["boxes"] != capture["records"][str(idx)]["boxes"]:
            raise ValueError("Paired frame or predictions differ")
    return timing([s["ms"] for s in samples])


def comparison(folder, results, timing_key="pipeline"):
    rotating = timing_key == "paired"
    page, draw = canvas(
        856,
        "SafetyVision    /    " + ("Rotating order" if rotating else "Separate runs"),
        "YOLO26s   |   960 px   |   Score ≥ 0.25   |   IoU ≥ 0.50   |   CUDA   |   Batch 1",
    )
    columns = [
        (30, "System"),
        (254, "Precision"),
        (430, "Recall"),
        (595, "FPS"),
        (706, "p50 ms"),
        (849, "p95 ms"),
        (998, "Peak MiB"),
    ]
    for index, (key, title) in enumerate(
        [
            ("construction", "Construction-PPE   /   204 validation images"),
            ("chvg", "CHVG   /   96 development images"),
        ]
    ):
        y = 134 + index * 323
        text(draw, 30, y, title, 23, NAVY, True)
        for x, name in columns:
            text(draw, x, y + 46, name, 20, NAVY, True)
        for j, (mode, label) in enumerate(
            zip(MODES, ["Fine-tuned", "General only", "Split", "Supplement"], strict=True)
        ):
            row = results[key][mode]
            center = y + 99 + 54 * j
            draw.rounded_rectangle((16, center - 24, 1163, center + 24), 6, fill="white")
            text(draw, 30, center, label, 21, NAVY, True)
            for x, metric, color in [(254, "precision", BLUE), (430, "recall", TEAL)]:
                val = row["person"][metric]
                text(draw, x, center - 3, f"{val:.2%}", 20, color, True)
                draw.rectangle((x, center + 14, x + 125, center + 17), fill="#d6e5ed")
                draw.rectangle((x, center + 14, x + 125 * val, center + 17), fill=color)
            speed = row[timing_key]
            for (x, _), val in zip(
                columns[3:],
                (speed["fps"], speed["p50"], speed["p95"], row["peak_mib"]),
                strict=True,
            ):
                text(draw, x, center, f"{val:.2f}", 20, NAVY)
    text(
        draw,
        30,
        791,
        (
            "24 frames per set for timing. Full sets for quality and memory."
            if rotating
            else "Pipeline includes decoding and review. General only does not evaluate PPE."
        ),
        19,
    )
    text(
        draw,
        30,
        825,
        "PyTorch peak allocation. Excludes file reads, network and display.",
        19,
    )
    page.save(folder / ("paired.png" if rotating else "comparison.png"))


def example_gallery(folder, key, rows, captures, refs, details):
    """Show both gains and regressions using matched references, with no web assets."""
    differences = details["general"]["changes"]
    by_id = {r["row_id"]: r for r in rows}
    for label in ("gained", "lost"):
        seen = set()
        samples = []
        for idx, j in differences[label]:
            if idx not in seen:
                seen.add(idx)
                samples.append((idx, j))
        if not samples:
            continue
        cases = samples[:3]
        page, draw = canvas(
            162 + len(cases) * 327,
            f"{key.upper()}    /    {label.title()} person matches",
            "Orange = reference   |   Cyan = person prediction   |   Same crop per row",
        )
        for x, title in [(24, "Fine-tuned"), (414, "General / split"), (804, "Supplement")]:
            text(draw, x, 136, title, 20, NAVY, True)
        for i, (idx, j) in enumerate(cases):
            row = by_id[idx]
            frame = decode(pixels(folder, row), "image/jpeg")[0]
            ref = refs[idx][j]
            w, h = frame.size
            target = rectangle(ref, w, h)
            side = round(max(240, 3 * max(ref.w * w, ref.h * h)))
            cw, ch = min(w, side), min(h, side)
            dx = max(0, min(w - cw, round(ref.x * w - cw / 2)))
            dy = max(0, min(h - ch, round(ref.y * h - ch / 2)))
            size = min(365 / cw, 291 / ch)
            crop = frame.crop((dx, dy, dx + cw, dy + ch))
            base = crop.resize((round(cw * size), round(ch * size)), Image.Resampling.LANCZOS)
            offset = (dx, dy, dx, dy)

            def scaled(box, origin=offset, scale=size):
                return tuple((p - start) * scale for p, start in zip(box, origin, strict=True))

            for x, mode in [(20, "tuned"), (410, "general"), (800, "supplement")]:
                y = 160 + i * 327
                tile = base.copy()
                painter = ImageDraw.Draw(tile)
                boxes = [v[2:] for v in captures[mode]["records"][str(idx)]["boxes"] if v[0] == 0]
                for box in boxes:
                    painter.rectangle(scaled(box), outline="#00e4ff", width=2)
                painter.rectangle(scaled(target), outline="#ff7700", width=3)
                page.paste(tile, (x, y))
                best = max((overlap(box, target) for box in boxes), default=0.0)
                text(draw, x, y + 305, f"Row {idx}    /    Best IoU {best:.3f}", 17)
        page.save(folder / f"{key}-{label}.jpg", quality=94)


def report(folder):
    raw = {}
    for mode in (*MODES, "paired"):
        arm = json.loads(checked(folder / f"{mode}.json", CAPTURES[mode]))
        if arm["mode"] != mode or arm["profile"] != PROFILE:
            raise ValueError("Unexpected capture")
        raw[mode] = arm
    if len({(a["gpu"], a["torch"], a["ultralytics"]) for a in raw.values()}) != 1:
        raise ValueError("Different runtime")
    paired = raw.pop("paired")
    results = {}
    details = {}
    for key, rows in datasets(folder).items():
        refs, entries = reference_data(folder, key, rows)
        captures = {mode: a["groups"][key] for mode, a in raw.items()}
        verify_pair(captures)
        results[key] = {}
        details[key] = {}
        hits = {}
        for mode, cap in captures.items():
            stats, matched, decisions = evaluate(rows, refs, entries, cap, mode)
            stats["paired"] = paired_timing(rows, paired["groups"][key][mode], cap)
            hits[mode] = matched
            results[key][mode] = stats
            details[key][mode] = dict(
                changes=compare_hits(hits["tuned"], matched), decisions=decisions
            )
            print(
                key,
                mode,
                stats["person"]["tp"],
                stats["person"]["fp"],
                round(stats["pipeline"]["fps"], 1),
            )
        example_gallery(folder, key, rows, captures, refs, details[key])
    comparison(folder, results)
    comparison(folder, results, "paired")
    for name, values in (("summary", results), ("details", details)):
        (folder / f"{name}.json").write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    report(args.folder)
