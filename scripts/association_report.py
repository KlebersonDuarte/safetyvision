"""Replay the frozen validation captures and score separate person-level review ledgers."""

import argparse
import csv
import io
import json
import os
from collections import Counter
from dataclasses import replace
from pathlib import Path
from urllib.parse import quote

from PIL import Image

from safetyvision.association import ITEMS, POLICY, STATES, Detection, review_frame
from scripts.annotation_lab import compare
from scripts.calibration import dataset, load, predictions
from scripts.pilot import checked
from scripts.pilot_charts import BLUE, NAVY, ORANGE, TEAL, canvas, text
from scripts.prepare_ppe import NAMES
from scripts.selection import SMALL_SHA
from scripts.verify_ppe import MANIFEST_SHA

CAPTURE_SHA = "1c2236426a4941cf68f128af8d83316db8c7cc4c3460c8f22c66fefb2f37a090"
ROI_SHA = "eecef48657aa5f215a6df470c1cc39b143dad138112f3f7ceafe01729925d6ad"
MODES = ("whole", "roi")


def ledger(path, references, *, allow_unlinked=False):
    records = []
    keys = set()
    owners = set()
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            idx, person = int(row["row"]), int(row["person"])
            item, state = row["item"], row["state"]
            visibility = row["visibility"]
            refs = references.get(idx, [])
            key = idx, person, item
            if (
                item not in ITEMS
                or state not in STATES
                or visibility not in {"sufficient", "insufficient", "unknown"}
                or (state in {"detected", "potentially_missing"} and visibility != "sufficient")
                or key in keys
                or not 0 <= person < len(refs)
                or refs[person].category != 0
            ):
                raise ValueError("Invalid person review")
            keys.add(key)
            cue = int(row["cue"]) if row["cue"] else None
            if cue is not None:
                if (
                    not 0 <= cue < len(refs)
                    or NAMES[refs[cue].category] not in ITEMS[item]
                    or (idx, cue) in owners
                ):
                    raise ValueError("Invalid reference ownership")
                owners.add((idx, cue))
            elif state in {"detected", "potentially_missing"} and not allow_unlinked:
                raise ValueError("Missing reference evidence")
            records.append(
                dict(
                    row=idx,
                    person=person,
                    item=item,
                    cue=cue,
                    expected=state,
                    visibility=visibility,
                )
            )
    if not records:
        raise ValueError("Empty review")
    return records


def align(refs, preds):
    """Match within anatomical families so a class swap need not be an ownership error."""

    def families(boxes):
        return [replace(b, category=(0, 1, 2, 1, 2)[b.category]) for b in boxes]

    pairs = compare(families(preds), families(refs))["pairs"]
    return {p["reference"]: p["manual"] for p in pairs}


def evaluate(entry, frame):
    links = frame["links"]
    person = links.get(entry["person"])
    cue = links.get(entry["cue"])
    reviews = frame["reviews"]
    item = entry["item"]
    assigned = {eid: r["person_detection_id"] for r in reviews for eid in r[item]["evidence_ids"]}
    selected = next((r[item] for r in reviews if r["person_detection_id"] == person), None)
    state = selected["state"] if selected else "missed_person"
    if entry["cue"] is None:
        ownership = "no_reference"
    elif cue is None:
        ownership = "cue_missed"
    elif cue not in assigned:
        ownership = "withheld"
    elif assigned[cue] != person:
        ownership = "wrong_owner"
    else:
        ownership = "aligned"
    return dict(
        predicted_person=person,
        visibility=selected["visibility"] if selected else None,
        actual=state,
        ownership=ownership,
        reason=selected["reason_code"] if selected else "missed_person",
    )


def score(entries, frames):
    counts = Counter()
    counts["wrong_owner"] = 0
    for entry in entries:
        result = evaluate(entry, frames[entry["row"]])
        entry.setdefault("results", {})[frames[entry["row"]]["mode"]] = result
        expected, actual = entry["expected"], result["actual"]
        counts[result["ownership"]] += 1
        counts["agreements"] += int(expected == actual)
        counts["uncertain_references"] += int(expected == "inconclusive")
        counts["decisive_on_uncertain"] += int(
            expected == "inconclusive" and actual in {"detected", "potentially_missing"}
        )
        counts["visibility_agreements"] += int(entry["visibility"] == result["visibility"])
        counts["assessments"] += 1
        counts["missed_person_items"] += int(actual == "missed_person")
        counts["ambiguous_owner"] += int(result["reason"] == "ambiguous_owner")
        counts["abstentions"] += int(actual == "inconclusive")
        counts["false_flags"] += int(actual == "potentially_missing" and expected == "detected")
        counts["flags_on_uncertain"] += int(
            actual == "potentially_missing" and expected == "inconclusive"
        )
        counts["expected_absences"] += int(expected == "potentially_missing")
        counts["missed_absences"] += int(expected == "potentially_missing" and actual != expected)
    return counts


def plot(path, summary):
    image, draw = canvas(
        630,
        "Person-level review   /   Full 960 and ROI",
        "204 validation images   |   Frame-local assessments   |   Human review only",
    )
    colors = [TEAL, ORANGE, BLUE, "#7353a3"]
    for j, (state, color) in enumerate(zip(STATES, colors, strict=True)):
        x = 34 + 280 * j
        draw.rectangle((x, 140, x + 16, 156), fill=color)
        text(draw, x + 25, 148, state.replace("_", " ").title(), 19, NAVY, True)
    for i, item in enumerate(ITEMS):
        top = 210 + i * 185
        text(draw, 34, top, item.replace("_", " ").title(), 22, bold=True)
        for j, mode in enumerate(MODES):
            counts = summary[mode]["states"][item]
            y = top + 48 + 56 * j
            text(draw, 34, y, ["Full", "Full + ROI"][j], 20)
            x = 180
            for state, color in zip(STATES, colors, strict=True):
                n = counts[state]
                width = 955 * n / sum(counts.values())
                if width:
                    draw.rectangle((x, y - 20, x + width, y + 20), fill=color)
                    if width >= 38:
                        text(draw, x + width / 2, y, str(n), 18, "white", True, "mm")
                x += width
    text(draw, 34, 594, "Inconclusive and not detected never count as possible missing items.", 19)
    image.save(path)


def build(root, prior, roi, folder):
    checked(prior / "quality.json", CAPTURE_SHA)
    quality, original = load(root, prior)
    base = predictions(quality, original, None, mode="fixed")
    supplement = json.loads(checked(roi / "roi.json", ROI_SHA))["replay"]
    references = {r["row_id"]: refs for r, refs, *_ in original}
    cohorts = {name: ledger(folder / f"{name}.csv", references) for name in ("focus", "controls")}
    if {e["row"] for e in cohorts["focus"]} & {e["row"] for e in cohorts["controls"]}:
        raise ValueError("Overlapping review cohorts")
    data = dict(
        policy=POLICY,
        weights=SMALL_SHA,
        manifest=MANIFEST_SHA,
        cutoff=0.25,
        cohorts=cohorts,
        summary={},
        frames={},
    )
    for mode, values in zip(MODES, (base, supplement), strict=True):
        frames = {}
        states = {item: Counter() for item in ITEMS}
        reasons = Counter()
        people = Counter()
        for row, refs, preds, _ in dataset(root, quality, values):
            idx = row["row_id"]
            path = root / "images/val" / row["file"]
            boxes = values[str(idx)]
            if boxes[: len(base[str(idx)])] != base[str(idx)]:
                raise ValueError("Full-frame replay mismatch")
            with Image.open(io.BytesIO(checked(path, row["image_sha256"]))) as image:
                if image.size != (row["width"], row["height"]):
                    raise ValueError("Image dimensions changed")
                detections = [Detection(NAMES[c], s, tuple(xy)) for c, s, *xy in boxes]
                frame = review_frame(image, detections)
            links = align(refs, preds)
            matched = sum(i in links for i, b in enumerate(refs) if b.category == 0)
            people.update(
                matched=matched,
                missed=sum(b.category == 0 for b in refs) - matched,
                extra=frame["people_count"] - matched,
                retained=frame["people_count"],
            )
            for review in frame["reviews"]:
                for item in ITEMS:
                    states[item][review[item]["state"]] += 1
                    reasons[review[item]["reason_code"]] += 1
            frame.update(links=links, mode=mode, boxes=boxes)
            frames[idx] = frame
            entry = data["frames"].setdefault(
                idx,
                dict(
                    image=quote(Path(os.path.relpath(path, folder)).as_posix()),
                    width=row["width"],
                    height=row["height"],
                    refs=[[b.category, b.x, b.y, b.w, b.h] for b in refs],
                ),
            )
            entry[mode] = frame
        data["summary"][mode] = dict(
            people=people,
            states=states,
            reasons=reasons,
            **{name: score(entries, frames) for name, entries in cohorts.items()},
        )
    plot(folder / "states.png", data["summary"])
    encoded = json.dumps(data, allow_nan=False)
    (folder / "results.json").write_text(encoded)
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8-sig")
    (folder / "index.html").write_text(
        template.replace("__DATA__", encoded.replace("<", "\\u003c")), encoding="utf-8"
    )
    print(json.dumps(data["summary"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "roi", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    build(args.root.resolve(), args.prior.resolve(), args.roi.resolve(), args.output.resolve())
