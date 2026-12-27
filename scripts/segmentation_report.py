"""Verify a paired segmentation benchmark and render a local mask viewer."""

import argparse
import csv
import io
import json
import os
from collections import Counter
from hashlib import sha256
from pathlib import Path
from urllib.parse import quote

import numpy as np
from PIL import Image

from safetyvision import association, segmentation, selective
from scripts.association_report import CAPTURE_SHA, align, ledger
from scripts.calibration import dataset, load, predictions
from scripts.error_review import CUTOFF
from scripts.ownership_report import coords, difficulty, measure
from scripts.pilot import checked
from scripts.pilot_charts import BLUE, ORANGE, TEAL, canvas, text
from scripts.pose_report import write_viewer
from scripts.prepare_ppe import NAMES
from scripts.resolution_benchmark import summarize
from scripts.segmentation_benchmark import SEG_SHA
from scripts.selection import SMALL_SHA
from scripts.sliced_report import runtime_chart, timings

MODES = ("geometry", "guarded", "segment")
COLORS = (BLUE, ORANGE, TEAL)
LABELS = ("Original", "Guarded", "Masks")
ROUTED = ("geometry", "segment", "selective")


def reviewed(entries, path):
    """Overlay only explicit item judgments. Preserve the original ownership denominator."""
    updated = {(e["row"], e["person"], e["item"]): dict(e) for e in entries}
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            key = int(r["row"]), int(r["person"]), r["item"]
            state = r["expected"]
            if key not in updated or key in seen or state not in association.STATES:
                raise ValueError("Invalid joint review")
            seen.add(key)
            entry = updated[key]
            if state in {"detected", "potentially_missing"}:
                entry["visibility"] = "sufficient"
            elif entry["expected"] != state:
                entry["visibility"] = "unknown"
            entry["expected"] = state
    if not seen:
        raise ValueError("Missing joint review")
    return list(updated.values()), [updated[k] for k in updated if k in seen]


def load_masks(path, boxes, size):
    w, h = size
    packed = np.load(path, allow_pickle=False)
    if packed.dtype != np.uint8 or packed.shape != (len(boxes), h, (w + 7) // 8):
        raise ValueError("Invalid mask dimensions")
    pixels = np.unpackbits(packed, count=w, axis=2).view(bool)
    return list(zip(boxes, pixels, strict=True))


def captures(folder, quality, base, modes=MODES):
    records = {}
    costs = {}
    for mode in modes:
        costs[mode] = timings(folder, mode, quality, expected_sha=SMALL_SHA, floor=0.05)
        record = json.loads((folder / f"{mode}.json").read_bytes())
        masks = mode in {"segment", "selective"}
        if (
            record["limits"] != [CUTOFF] * len(NAMES)
            or record["seg_weights"] != (SEG_SHA if masks else None)
            or record["association"] != json.loads(json.dumps(association.POLICY))
            or record["mask_policy"] != (segmentation.POLICY if masks else None)
            or record.get("routing_policy") != (selective.POLICY if mode == "selective" else None)
            or record["replay"].keys() != base.keys()
            or any(record["replay"][key]["boxes"] != boxes for key, boxes in base.items())
        ):
            raise ValueError("Different capture or detector outputs")
        records[mode] = record["replay"]
        if mode == "selective":
            routed = [bool(e["frame"]["routing"]["reasons"]) for e in records[mode].values()]
            for flag, key in ((True, "with_masks"), (False, "skipped")):
                samples = [
                    ms
                    for ms, used in zip(
                        record["samples_ms"], routed * record["rounds"], strict=True
                    )
                    if used == flag
                ]
                if samples:
                    costs[mode][key] = dict(samples=len(samples), **summarize(samples))
    return records, costs


def replay(root, folder, frames, base, records):
    output = {}
    for row, refs, preds, _ in frames:
        idx = row["row_id"]
        boxes = base[str(idx)]
        path = root / "images/val" / row["file"]
        detections = [association.Detection(NAMES[c], s, tuple(xy)) for c, s, *xy in boxes]
        links = align(refs, preds)
        frame = dict(
            image=quote(Path(os.path.relpath(path, folder)).as_posix()),
            width=row["width"],
            height=row["height"],
            boxes=boxes,
            refs=[[b.x, b.y, b.w, b.h] for b in refs],
        )
        with Image.open(io.BytesIO(checked(path, row["image_sha256"]))) as image:
            for mode in records:
                saved = records[mode][str(idx)]["frame"]
                instances = None
                route = selective.plan(image, detections, CUTOFF) if mode == "selective" else None
                if mode == "segment" or (route and route["reasons"]):
                    directory = f"{mode}-masks" if "selective" in records else "masks"
                    instances = load_masks(
                        folder / directory / f"{idx}.npy", saved["masks"]["boxes"], image.size
                    )
                result = association.review_frame(
                    image,
                    detections,
                    guarded=mode == "guarded",
                    instances=instances,
                    obstructions=route["lines"] if route else None,
                )
                if route is not None:
                    result.update(routing=route, policy_version=selective.POLICY["version"])
                    if route["reasons"] and (
                        result["masks"] != frame["segment"]["masks"]
                        or (folder / "selective-masks" / f"{idx}.npy").read_bytes()
                        != (folder / "segment-masks" / f"{idx}.npy").read_bytes()
                    ):
                        raise ValueError("Different masks on a selected image")
                    control = frame["segment" if route["reasons"] else "geometry"]
                    frame["without_veto"] = dict(control, mode="without_veto")
                if json.loads(json.dumps(result)) != saved:
                    raise ValueError(f"Replay mismatch for {mode} on {idx}")
                frame[mode] = dict(result, mode=mode, links=links)
        output[idx] = frame
    return output


def changes(output, mode="segment"):
    changed = []
    counts = Counter()
    for idx, frame in output.items():
        candidate = frame[mode]
        masks = candidate.get("masks", {"matches": {}, "boxes": []})
        if "routing" in candidate:
            reasons = candidate["routing"]["reasons"]
            counts.update(reasons)
            counts["routed"] += int(bool(reasons))
        counts.update(
            people=frame["geometry"]["people_count"],
            paired=len(masks["matches"]),
            instances=len(masks["boxes"]),
        )
        for a, b in zip(frame["geometry"]["reviews"], candidate["reviews"], strict=True):
            pid = a["person_detection_id"]
            if b["person_detection_id"] != pid:
                raise ValueError("Person changed")
            for item in association.ITEMS:
                left, right = a[item], b[item]
                if not set(right["evidence_ids"]) <= set(left["evidence_ids"]) or (
                    left["state"] != right["state"] and right["state"] != "inconclusive"
                ):
                    raise ValueError("Mask promoted evidence")
                if right.get("mask_rejections") or right["reason_code"] == "possible_obstruction":
                    counts.update(right.get("mask_rejections", {}).values())
                    if right["reason_code"] == "possible_obstruction":
                        counts["vetoes"] += 1
                    counts["state_changes"] += int(left["state"] != right["state"])
                    changed.append(dict(row=idx, detection=pid, item=item, expected=None))
    return changed, counts


def overlays(folder, cohorts, output, directory="masks"):
    required = {}
    for group in cohorts.values():
        for entry in group:
            idx = entry["row"]
            pid = entry["detection"]
            frame = output[idx]
            match = frame["segment"]["masks"]["matches"].get(pid)
            if match is not None:
                required.setdefault(idx, set()).add(match)
    target = folder / "overlays"
    target.mkdir(exist_ok=True)
    for idx, indices in required.items():
        frame = output[idx]
        instances = load_masks(
            folder / directory / f"{idx}.npy",
            frame["segment"]["masks"]["boxes"],
            (frame["width"], frame["height"]),
        )
        for i in indices:
            overlay = Image.fromarray(instances[i][1].astype(np.uint8))
            overlay.putpalette([0, 0, 0, 0, 255, 207])
            overlay.save(target / f"{idx}-{i}.png", transparency=0, bits=1)


def chart(folder, summary, modes=MODES, labels=LABELS):
    control = summary["geometry"]["all"]
    page, draw = canvas(
        570,
        "PPE links   /   Same detections, three policies",
        f"{control['matched_cues']} matched cues   |   "
        f"{control['assessments']} item assessments   |   Compare within each row",
    )
    for j, label in enumerate(labels):
        text(draw, 414 + j * 246, 151, label, 22, COLORS[j], True)
    for i, (name, key) in enumerate(
        [
            ("Linked to another person", "other_person"),
            ("Unmatched recipient", "unmatched_box"),
            ("Aligned cue links", "aligned"),
            ("Correct decisive states", "useful"),
            ("Inconclusive outputs", "abstentions"),
            ("Missed possible absences", "missed_absences"),
        ]
    ):
        y = 201 + i * 61
        text(draw, 28, y, name, 21, bold=True)
        values = [summary[m]["all"][key] for m in modes]
        for j, n in enumerate(values):
            x = 414 + j * 246
            draw.rectangle((x, y - 10, x + 145, y + 10), fill="#dee9ee")
            if n:
                draw.rectangle((x, y - 10, x + 145 * n / max(values), y + 10), fill=COLORS[j])
            text(draw, x + 156, y, str(n), 21, COLORS[j], True)
    page.save(folder / "links.png")


def build(root, prior, ownership, folder, routed=False):
    checked(prior / "quality.json", CAPTURE_SHA)
    quality, original = load(root, prior)
    base = predictions(quality, original, None, mode="fixed")
    modes = ROUTED if routed else MODES
    labels = ("Original", "Full masks", "Selective") if routed else LABELS
    records, costs = captures(folder, quality, base, modes)
    refs = {row["row_id"]: labels for row, labels, *_ in original}
    path = ownership / "ledger.csv"
    previous = json.loads((ownership / "summary.json").read_bytes())
    checked(path, previous["ledger_sha256"])
    entries = ledger(path, refs, allow_unlinked=True)
    reviewed_entries, focus = reviewed(entries, folder / "review.csv")
    rows = {row["row_id"]: row for row, *_ in original}
    overlap = []
    for entry in reviewed_entries:
        idx, pid = entry["row"], entry["person"]
        others = [coords(b) for j, b in enumerate(refs[idx]) if b.category == 0 and j != pid]
        if difficulty(rows[idx], refs[idx][pid], others) == "overlap":
            overlap.append(entry)
    output = replay(root, folder, dataset(root, quality, base), base, records)
    changed, counts = changes(output, modes[-1])
    summary = dict(
        runtime=costs,
        coverage=counts,
        policy=segmentation.POLICY,
        seg_weights=SEG_SHA,
        ledger_sha256=previous["ledger_sha256"],
        review_sha256=sha256((folder / "review.csv").read_bytes()).hexdigest(),
    )
    if routed:
        summary["routing_policy"] = selective.POLICY
    for mode in (*modes, "without_veto") if routed else modes:
        summary[mode] = {
            "original": measure(entries, output, mode),
            "all": measure(reviewed_entries, output, mode),
            "focus": measure(focus, output, mode),
            "overlap": measure(overlap, output, mode),
        }
        if routed:
            scores = summary[mode]["all"]
            assigned = scores["aligned"] + scores["wrong_owner"]
            summary[mode]["link_precision"] = scores["aligned"] / assigned if assigned else None
    for mode, prior_mode in [("geometry", "geometry"), ("guarded", "guarded_geometry")]:
        if mode in modes and summary[mode]["original"] != previous[prior_mode]["all"]:
            raise ValueError("Prior ownership results changed")
    disputes = [
        dict(e, detection=e["results"]["geometry"]["assigned_to"], reference=e["person"])
        for e in reviewed_entries
        if e["results"]["geometry"]["ownership"] == "wrong_owner"
    ]
    cohorts = dict(disputes=disputes, focus=focus, changes=changed, all=reviewed_entries)
    if routed:
        cohorts["obstructions"] = [
            e
            for e in changed
            if any(
                r["person_detection_id"] == e["detection"]
                and r[e["item"]]["reason_code"] == "possible_obstruction"
                for r in output[e["row"]]["selective"]["reviews"]
            )
        ]
    overlays(folder, cohorts, output, "segment-masks" if routed else "masks")
    chart(folder, summary, modes, labels)
    runtime_chart(
        folder,
        quality["gpu"],
        "Mask screening",
        [
            (label, costs[mode], color)
            for label, mode, color in zip(labels, modes, COLORS, strict=True)
        ],
    )
    write_viewer(Path(__file__), folder, summary, cohorts, output)
    print(counts, len(changed))
    for mode in modes:
        print(mode, costs[mode], summary[mode]["all"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "ownership", "folder"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--routed", action="store_true")
    build(**vars(parser.parse_args()))
