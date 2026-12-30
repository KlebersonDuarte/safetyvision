"""Run the pinned external clothing check or replay its predictions offline."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from safetyvision.association import POLICY, Detection, review_frame
from safetyvision.inference import CATALOG, LABELS, PPE, SIZE, Engine
from safetyvision.pose import overlap
from scripts.association_report import align, evaluate
from scripts.error_review import detection
from scripts.external_sample import ARCHIVE, COUNT, SOURCE_SHA, scene
from scripts.holdout_report import flags
from scripts.pilot import checked
from scripts.prepare_ppe import Box
from scripts.selection import SMALL_SHA
from scripts.torso_comparison import CLOTHING, center_guard

SAMPLE_SHA = "9f632ab82fc67d1c3e344a2610dc480fe58dc71535958df3da833d066533fb8d"
READINGS_SHA = "0405368f96aa40d5af3e64146b103551097a1bcce9d5bdeeda687d33c265b4df"
LINKS_SHA = "dfb443042fbc6db69b966e94801a21b12bce030f72b7b2020a8a7938db854531"
CAPTURE_SHA = "e531a270b35aa3d120c4148521889d364abcf7854973b235c74f1447121fabde"
PROFILE = dict(
    sample=SAMPLE_SHA,
    readings=READINGS_SHA,
    links=LINKS_SHA,
    weights=SMALL_SHA,
    policy="body-regions-v1",
    size=960,
    cutoff=0.25,
)
STATES = {"P": "detected", "N": "potentially_missing", "?": "inconclusive"}


def references(row, states, owners):
    people = row["person"]
    if len(states) != len(people) or len(owners) != len(people):
        raise ValueError("Incomplete external reference")
    used = set()
    entries = []
    for j, (code, owner) in enumerate(zip(states, owners, strict=True)):
        if code not in STATES:
            raise ValueError("Unknown reading")
        if owner is not None:
            if (
                type(owner) is not int
                or not 0 <= owner < len(row["vest"])
                or owner in used
                or code != "P"
            ):
                raise ValueError("Invalid reference link")
            used.add(owner)
        entries.append(
            dict(
                person=j,
                item=CLOTHING,
                expected=STATES[code],
                cue=None if owner is None else len(people) + owner,
            )
        )
    return entries


def load(folder):
    rows = json.loads(checked(folder / "sample.json", SAMPLE_SHA))["rows"]
    readings = json.loads(checked(folder / "readings.json", READINGS_SHA))
    owners = json.loads(checked(folder / "links.json", LINKS_SHA))
    if [r["row_id"] for r in rows] != list(range(1, COUNT + 1)):
        raise ValueError("Incomplete sample")
    return [
        (row, references(row, s, links))
        for row, s, links in zip(rows, readings, owners, strict=True)
    ]


def capture(folder, sample, archive):
    import torch

    path = folder / "gpu.json"
    if path.exists():
        raise FileExistsError(path)
    engine = Engine()
    engine.start()
    if "cuda" not in engine.devices or not engine.valid(PPE):
        raise ValueError("Pinned CUDA model unavailable")
    config = dict(model_id=PPE, device="cuda", runtime="pytorch", confidence_min=PROFILE["cutoff"])
    frames = {}
    torch.set_num_threads(4)
    for row, _ in sample:
        boxes = engine.predict(scene(archive, row), config)
        frames[str(row["row_id"])] = [asdict(d) for d in boxes]
    with path.open("x", encoding="utf8") as f:
        json.dump(
            dict(profile=PROFILE, frames=frames, gpu=engine.gpu, torch=engine.version),
            f,
            allow_nan=False,
        )


def links(row, det):
    refs = []
    for category, key in ((0, "person"), (2, "vest")):
        for x, y, r, b in row[key]:
            refs.append(Box(category, (x + r) / 1280, (y + b) / 1280, (r - x) / 640, (b - y) / 640))
    predictions = [detection([LABELS.index(d.label), d.score, *d.box], 640, 640) for d in det]
    return align(refs, predictions)


def score_person(entry, frame):
    result = evaluate(entry, frame)
    if result["ownership"] == "wrong_owner":
        cue = frame["links"][entry["cue"]]
        if any(
            cue in r[CLOTHING]["evidence_ids"]
            and r["person_detection_id"] not in frame["links"].values()
            for r in frame["reviews"]
        ):
            result["ownership"] = "unmatched_recipient"
    return entry | result


def assess(decisions, extra_flags):
    stats = flags(decisions, extra_flags)
    supported = stats["visible_absences"] >= 5 and stats["equipped"] >= 10
    gates = {}
    for metric, threshold in (("recall", 0.7), ("precision", 0.8), ("false_per_100", 5.0)):
        value = stats[metric]
        if value is None or not supported:
            gates[metric] = "blocked"
        else:
            ok = value <= threshold if metric == "false_per_100" else value >= threshold
            gates[metric] = "pass" if ok else "fail"
    stats.update(
        gates=gates,
        states=Counter(x["actual"] for x in decisions),
        reasons=Counter(
            x["reason"]
            for x in decisions
            if x["expected"] == "potentially_missing" and x["actual"] != "potentially_missing"
        ),
        correct_decisive=sum(
            x["actual"] == x["expected"] and x["expected"] != "inconclusive" for x in decisions
        ),
    )
    return stats


def missed_reason(reference, people):
    if not people:
        return "no_person_in_frame"
    best = max(overlap(reference, box) for box in people)
    if best == 0:
        return "no_overlap"
    return "below_iou" if best < 0.5 else "competing_match"


def replay(archive, sample, record):
    if record["profile"] != PROFILE or set(record["frames"]) != {
        str(r["row_id"]) for r, _ in sample
    }:
        raise ValueError("Unexpected capture")
    decisions = {"current": [], "vest_only": []}
    extras = Counter()
    changes = []
    unmatched = Counter()
    missed_absences = Counter()
    for row, entries in sample:
        idx = row["row_id"]
        det = [Detection(**x) for x in record["frames"][str(idx)]]
        mapping = links(row, det)
        people = [d.box for d in det if d.label == "person"]
        for entry in entries:
            j = entry["person"]
            if j not in mapping:
                reason = missed_reason(row["person"][j], people)
                unmatched[reason] += 1
                if entry["expected"] == "potentially_missing":
                    missed_absences[reason] += 1
        fixed = review_frame(scene(archive, row), det, cutoff=PROFILE["cutoff"])["reviews"]
        other = center_guard(fixed, det, positive_only=True)
        for a, b in zip(fixed, other, strict=True):
            if a[CLOTHING] != b[CLOTHING]:
                changes.append(
                    dict(
                        row=idx,
                        person=a["person_detection_id"],
                        before=a[CLOTHING],
                        after=b[CLOTHING],
                    )
                )
        for mode, reviews in (("current", fixed), ("vest_only", other)):
            frame = dict(links=mapping, reviews=reviews)
            extras[mode] += sum(
                r["person_detection_id"] not in mapping.values()
                and r[CLOTHING]["state"] == "potentially_missing"
                for r in reviews
            )
            decisions[mode].extend(dict(row=idx, **score_person(e, frame)) for e in entries)
    summary = {k: assess(d, extras[k]) for k, d in decisions.items()}
    return dict(
        summary=summary,
        changes=changes,
        decisions=decisions,
        unmatched=unmatched,
        missed_absences=missed_absences,
    )


def run(folder, collect):
    if (SIZE, POLICY["version"], CATALOG[PPE][1]) != (960, PROFILE["policy"], SMALL_SHA):
        raise ValueError("Unexpected runtime")
    sample = load(folder)
    with ZipFile(BytesIO(checked(ARCHIVE, SOURCE_SHA))) as archive:
        if collect:
            capture(folder, sample, archive)
            return
        record = json.loads(checked(folder / "gpu.json", CAPTURE_SHA))
        result = replay(archive, sample, record)
    (folder / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["summary"], len(result["changes"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--capture", action="store_true")
    args = parser.parse_args()
    run(args.folder, args.capture)
