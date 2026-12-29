"""Audit development labels and compare fixed clothing policies on validation only."""

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

from safetyvision.association import (
    DUPLICATE_IOU,
    POLICY,
    Detection,
    coverage,
    eligible,
    review_frame,
)
from safetyvision.images import decode
from safetyvision.pose import overlap
from scripts.annotation_lab import iou
from scripts.association_report import align, ledger
from scripts.calibration import by_class
from scripts.error_review import CUTOFF, analyze, read_frames
from scripts.ownership_report import DECISIVE, measure
from scripts.pilot import checked
from scripts.pilot_charts import BLUE, ORANGE, TEAL, canvas, text
from scripts.prepare_ppe import NAMES, parse_labels
from scripts.selection import SMALL_SHA
from scripts.torso_training import ARMS, RECIPE
from scripts.verify_ppe import MANIFEST_SHA

LEDGER_SHA = "5e7f980e9310ee5c30c892b650c676113b0cef1b6a2c97bac88a641c94cb83d3"
CLOTHING = "high_visibility_clothing"
MODES = ("geometry", "shared", "center", "positive", "guarded")


def audit(root):
    counts = {s: Counter() for s in ("train", "val")}
    for row in map(json.loads, checked(root / "manifest.jsonl", MANIFEST_SHA).splitlines()):
        split = row["split"]
        if split not in counts:
            continue
        file = root / "labels" / split / Path(row["file"]).with_suffix(".txt")
        boxes, _ = parse_labels(
            checked(file, row["label_sha256"]).decode(), sum(row["counts"].values())
        )
        pos = [b for b in boxes if b.category == 2]
        neg = [b for b in boxes if b.category == 4]
        counts[split].update(
            images=1,
            vest=len(pos),
            no_vest=len(neg),
            mixed=int(bool(pos and neg)),
            opposite_pairs=sum(iou(a, b) >= 0.5 for a in pos for b in neg),
        )
    return counts


def shared_guard(reviews, detections):
    """Abstain if a decisive clothing cue also fits a second torso. Never reassign."""
    result = []
    for review in reviews:
        item = review[CLOTHING]
        others = [r[CLOTHING]["region"] for r in reviews if r is not review]
        if item["state"] in DECISIVE and any(
            eligible(detections[i].box, region)
            and coverage(detections[i].box, region) >= POLICY["coverage"]
            for i in item["evidence_ids"]
            for region in others
        ):
            item = dict(
                item,
                state="inconclusive",
                reason_code="ambiguous_owner",
                evidence_ids=[],
                withheld_ids=sorted(item["evidence_ids"] + item["withheld_ids"]),
            )
            review = {**review, CLOTHING: item}
        result.append(review)
    return result


def center_guard(reviews, detections, *, positive_only=False):
    """Explore selecting one positive cue on a merged person box. Never add a flag."""
    result = []
    for review in reviews:
        item = review[CLOTHING]
        ids = item["evidence_ids"]
        if positive_only and item["state"] != "detected":
            result.append(review)
            continue
        if item["state"] in DECISIVE and any(
            overlap(detections[i].box, detections[j].box) < DUPLICATE_IOU
            for i, j in combinations(ids, 2)
        ):
            centered = [i for i in ids if eligible(item["region"], detections[i].box)]
            keep = centered if item["state"] == "detected" and len(centered) == 1 else []
            item = dict(
                item,
                evidence_ids=keep,
                withheld_ids=sorted(set(ids + item["withheld_ids"]) - set(keep)),
            )
            if not keep:
                item.update(state="inconclusive", reason_code="ambiguous_owner")
            review = {**review, CLOTHING: item}
        result.append(review)
    return result


def conflict_iou(item, detections):
    cues = [detections[i] for i in item["withheld_ids"]]
    return max(
        overlap(a.box, b.box)
        for a in cues
        for b in cues
        if a.label == "vest" and b.label == "no_vest"
    )


def verify(record, arm):
    recipe = {} if arm == "original" else dict(RECIPE, cls_pw=ARMS[arm])
    expected = dict(
        source=SMALL_SHA, manifest=MANIFEST_SHA, status="complete", arm=arm, recipe=recipe
    )
    if any(record[key] != value for key, value in expected.items()):
        raise ValueError("Mismatched training record")
    if arm == "original":
        if record["selected"] != SMALL_SHA:
            raise ValueError("Mismatched control")
    else:
        weights = record["class_weights"]
        if len(record["history"]) != RECIPE["epochs"]:
            raise ValueError("Incomplete training history")
        if (arm == "uniform" and weights != [1.0] * len(NAMES)) or (
            arm == "weighted" and not weights[4] > weights[2]
        ):
            raise ValueError("Unexpected class weights")


def load_arm(root, folder, arm):
    record = json.loads((folder / "run.json").read_bytes())
    verify(record, arm)
    digest = record["selected"]
    if arm != "original":
        checked(folder / "fit/weights/last.pt", digest)
    cache = json.loads(checked(folder / "validation.json", record["capture"]))
    filtered = {}
    for idx, values in cache["images"].items():
        boxes = values["full"]
        if any(not 0.001 <= b[1] <= 1 for b in boxes):
            raise ValueError("Invalid cached score")
        filtered[idx] = [b for b in boxes if b[1] >= CUTOFF]
    frames = read_frames(root, dict(cache, predictions=filtered), expected_sha=digest)
    return record, filtered, frames


def compare(root, folder, arm, review_path):
    record, filtered, frames = load_arm(root, folder / arm, arm)
    matrix = analyze(frames, CUTOFF)["matrix"]
    refs = {row["row_id"]: labels for row, labels, *_ in frames}
    checked(review_path, LEDGER_SHA)
    entries = [e for e in ledger(review_path, refs, allow_unlinked=True) if e["item"] == CLOTHING]
    reasons = {mode: Counter() for mode in MODES}
    conflicts = []
    changes = []
    output = {}
    for row, labels, preds, _ in frames:
        idx = row["row_id"]
        image = decode(
            checked(root / "images/val" / row["file"], row["image_sha256"]), "image/jpeg"
        )[0]
        det = [Detection(NAMES[k], s, tuple(box)) for k, s, *box in filtered[str(idx)]]
        links = align(labels, preds)
        fixed = review_frame(image, det, cutoff=CUTOFF)["reviews"]
        policies = dict(
            geometry=fixed,
            shared=shared_guard(fixed, det),
            center=center_guard(fixed, det),
            positive=center_guard(fixed, det, positive_only=True),
            guarded=review_frame(image, det, cutoff=CUTOFF, guarded=True)["reviews"],
        )
        output[idx] = {}
        for mode, reviews in policies.items():
            output[idx][mode] = dict(mode=mode, links=links, reviews=reviews)
            reasons[mode].update(r[CLOTHING]["reason_code"] for r in reviews)
        matched = {j: NAMES[labels[i].category] for i, j in links.items()}
        for r, alternative in zip(fixed, policies["center"], strict=True):
            item = r[CLOTHING]
            pid = r["person_detection_id"]
            if item["reason_code"] == "conflicting_evidence":
                conflicts.append(
                    dict(
                        row=idx,
                        person=pid,
                        iou=conflict_iou(item, det),
                        labels=[matched[i] for i in item["withheld_ids"] if i in matched],
                    )
                )
            if item != alternative[CLOTHING]:
                changes.append(
                    dict(
                        row=idx,
                        person=pid,
                        before=item,
                        after=alternative[CLOTHING],
                        labels=[matched.get(i) for i in item["evidence_ids"]],
                    )
                )
    challenge = {mode: measure(entries, output, mode) for mode in MODES}
    return dict(
        weights=record["selected"],
        ap=record["ap"],
        matrix=matrix,
        classes=by_class(matrix),
        reasons=reasons,
        conflicts=conflicts,
        center_changes=changes,
        challenge=challenge,
        entries=entries,
    )


def chart(path, arms):
    page, draw = canvas(
        815,
        "SafetyVision    /    Clothing evidence",
        "204 validation images   |   960 px   |   Score ≥ 0.25   |   Box IoU ≥ 0.50",
    )
    for i, label in enumerate(
        ["Detector", "mAP50–95", "no_vest P", "no_vest R", "TP / FP", "Conflicts"]
    ):
        text(draw, [30, 296, 485, 662, 854, 1010][i], 146, label, 21, bold=True)
    for j, (key, color) in enumerate(zip(("original", *ARMS), (BLUE, TEAL, ORANGE), strict=True)):
        arm = arms[key]
        name = key.title()
        m = arm["classes"]["no_vest"]
        y = 203 + j * 59
        draw.rounded_rectangle((20, y - 25, 1160, y + 25), 8, fill="white")
        text(draw, 30, y, name, 22, color, True)
        for x, value in zip(
            (296, 485, 662),
            (arm["ap"]["mean"]["ap50_95"], m["precision"], m["recall"]),
            strict=True,
        ):
            text(draw, x, y, f"{value:.2%}", 22)
            draw.rectangle((x, y + 16, x + 138, y + 19), fill="#e0e8eb")
            draw.rectangle((x, y + 16, x + 138 * value, y + 19), fill=color)
        text(draw, 854, y, f"{m['tp']} / {m['fp']}", 22)
        text(draw, 1010, y, str(len(arm["conflicts"])), 22, color, True)
    draw.rectangle((0, 364, 1180, 429), fill="#16384c")
    text(
        draw,
        30,
        395,
        "Original detector    /    128 reviewed people    •    105 matched clothing cues",
        23,
        "white",
        True,
    )
    for x, title in zip(
        [30, 305, 485, 670, 875],
        ["Association", "Aligned", "Wrong link", "Withheld", "Correct states*"],
        strict=True,
    ):
        text(draw, x, 468, title, 21, bold=True)
    for j, (mode, label) in enumerate(
        zip(
            MODES,
            ["Current", "Shared torso", "Center check", "Vest only", "Full guard"],
            strict=True,
        )
    ):
        s = arms["original"]["challenge"][mode]
        y = 514 + j * 49
        if j % 2 == 0:
            draw.rectangle((20, y - 21, 1160, y + 21), fill="white")
        text(draw, 30, y, label, 21, BLUE, True)
        for x, k in zip(
            [305, 485, 670, 875], ["aligned", "wrong_owner", "withheld", "useful"], strict=True
        ):
            text(draw, x, y, str(s[k]), 21, ORANGE if k == "wrong_owner" else TEAL, True)
    text(
        draw,
        30,
        776,
        "* Correct decisive states out of 128 provisional references. Development only.",
        19,
    )
    page.save(path)


def run(root, folder, review_path):
    counts = audit(root)
    arms = {arm: compare(root, folder, arm, review_path) for arm in ("original", *ARMS)}
    chart(folder / "comparison.png", arms)
    report = dict(labels=counts, arms=arms)
    (folder / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name, data in arms.items():
        print(name, data["classes"]["no_vest"], len(data["conflicts"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--ledger", type=Path, default=Path("runs/ownership-01/ledger.csv"))
    args = parser.parse_args()
    run(Path("datasets/construction-ppe/ppe-v1"), args.folder, args.ledger)
