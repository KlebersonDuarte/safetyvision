"""Score the locked internal holdout without loading any model."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from safetyvision.association import ITEMS, STATES
from safetyvision.inference import CATALOG, PPE
from scripts.association_report import align, evaluate
from scripts.error_review import analyze, detection
from scripts.holdout import LEDGER_SHA, load, reviews
from scripts.pilot import checked
from scripts.prepare_ppe import NAMES
from scripts.verify_ppe import MANIFEST_SHA

CAPTURES = {
    "yolo26s-ppe": "6166297278e9eea7120356075d5ccefd5018c08cee78790d2e2132290253ad8e",
    "yolo26n-ppe": "d08d1d7fd12e6e195fcacb3cdd87e587c3045f79180eee91627f43dba670c7c1",
    "yolo26n-coco": "4f66a59973e0d8d7c04c4be0e18cb7e98ded76b457136594bedbe9a8335ba6a1",
}


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def flags(decisions, unmatched):
    absent = "potentially_missing"
    outcomes = Counter((x["expected"], x["actual"]) for x in decisions)
    expected = Counter(x["expected"] for x in decisions)
    tp = outcomes[absent, absent]
    fp = outcomes["detected", absent]
    links = Counter(x["ownership"] for x in decisions)
    return dict(
        visible_absences=expected[absent],
        equipped=expected["detected"],
        unclear=expected["inconclusive"],
        missed_people=sum(x["actual"] == "missed_person" for x in decisions),
        missed_absences=expected[absent] - tp,
        correct_flags=tp,
        false_flags=fp,
        evaluable_flags=tp + fp,
        flags_on_unclear=outcomes["inconclusive", absent],
        flags_on_unmatched=unmatched,
        recall=ratio(tp, expected[absent]),
        precision=ratio(tp, tp + fp),
        false_per_100=ratio(fp * 100, expected["detected"]),
        links=links,
        ambiguous=sum(x["reason"] == "ambiguous_owner" for x in decisions),
    )


def person_review(frames, entries):
    subset = {e["row"] for e in entries}
    results = {}
    evidence = []
    states = {item: Counter() for item in ITEMS}
    extras = Counter()
    for i, frame in frames.items():
        linked = set(frame["links"].values())
        for review in frame["reviews"]:
            unmatched = i in subset and review["person_detection_id"] not in linked
            if unmatched:
                extras["people"] += 1
            for item in ITEMS:
                state = review[item]["state"]
                if state not in STATES:
                    raise ValueError("Invalid state")
                states[item][state] += 1
                if unmatched and state == "potentially_missing":
                    extras[item] += 1
    for item in ITEMS:
        decisions = []
        for entry in entries:
            if entry["item"] != item:
                continue
            frame = frames[entry["row"]]
            result = evaluate(entry, frame)
            if result["ownership"] == "wrong_owner":
                cue = frame["links"][entry["cue"]]
                owner = next(
                    r["person_detection_id"]
                    for r in frame["reviews"]
                    if cue in r[item]["evidence_ids"]
                )
                if owner not in frame["links"].values():
                    result["ownership"] = "unmatched_recipient"
            result["observed_visibility"] = result.pop("visibility")
            decisions.append(entry | result)
        results[item] = flags(decisions, extras[item])
        evidence.extend(decisions)
    unresolved = sum(s["not_detected"] + s["inconclusive"] for s in states.values())
    total = sum(s.total() for s in states.values())
    return dict(
        items=results,
        states=states,
        unresolved=unresolved,
        assessments=total,
        unresolved_rate=ratio(unresolved, total),
        sample_unmatched_people=extras["people"],
    ), evidence


def gates(summary):
    checks = {}

    def gate(name, value, limit, upper=False, supported=True):
        status = "Blocked"
        if supported and value is not None:
            passed = value <= limit if upper else value >= limit
            status = "Pass" if passed else "Fail"
        checks[name] = dict(
            value=value, limit=limit, comparison="<=" if upper else ">=", status=status
        )

    gate("map50_95", summary["map50_95"], 0.50)
    gate("precision", summary["precision"], 0.85)
    gate("recall", summary["recall"], 0.75)
    for name, limit in zip(NAMES, (0.90, 0.75, 0.80, 0.45, 0.40), strict=True):
        gate(name + "_recall", summary["classes"][name]["recall"], limit)
    review = summary["review"]
    gate("unresolved", review["unresolved_rate"], 0.35, upper=True)
    for item in ITEMS:
        r = review["items"][item]
        enough = r["visible_absences"] >= 5 and r["equipped"] >= 10
        gate(item + "_flag_recall", r["recall"], 0.70, supported=enough)
        gate(item + "_flag_precision", r["precision"], 0.80, supported=enough)
        gate(item + "_false_per_100", r["false_per_100"], 5, upper=True, supported=enough)
    gate("p95_ms", summary["application"]["p95_ms"], 125, upper=True)
    gate("fps", summary["application"]["fps"], 10)
    states = {c["status"] for c in checks.values()}
    return dict(verdict=next(s for s in ("Fail", "Blocked", "Pass") if s in states), checks=checks)


def timing(record):
    ms = record["ms"]
    if len(ms) != 105 or not all(math.isfinite(t) and t > 0 for t in ms):
        raise ValueError("Invalid timing samples")
    for field, value in (
        ("p50_ms", np.median(ms)),
        ("p95_ms", np.percentile(ms, 95)),
        ("fps", 1000 / np.mean(ms)),
    ):
        if not math.isclose(record[field], value):
            raise ValueError("Timing mismatch")
    if not all(
        math.isfinite(record[key]) and record[key] > 0 for key in ("rss_mib", "allocated_mib")
    ):
        raise ValueError("Missing memory data")
    return {k: v for k, v in record.items() if k != "ms"}


def validate(data, key, rows):
    expected = dict(model_id=key, device="cuda", runtime="pytorch", confidence_min=0.25)
    if (
        data["manifest"] != MANIFEST_SHA
        or data["model"] != key
        or data["weights"] != CATALOG[key][1]
        or data["config"] != expected
        or data["provider"] != "cuda"
        or data["size"] != 960
        or data["policy"] != "body-regions-v1"
        or list(data["records"]) != [str(row["row_id"]) for row in rows]
    ):
        raise ValueError("Incompatible holdout capture")


def summarize(data, key, rows, refs, entries):
    validate(data, key, rows)
    baseline = CATALOG[key][2] == "person_only"
    names = NAMES[:1] if baseline else NAMES
    frames = []
    associated = {}
    for row in rows:
        i = row["row_id"]
        rec = data["records"][str(i)]
        actual = [b for b in rec["boxes"] if b[1] >= 0.25]
        boxes = [detection(b, row["width"], row["height"]) for b in actual]
        labels = [b for b in refs[i] if b.category < len(names)]
        if any(b.category >= len(names) for b in boxes):
            raise ValueError("Unsupported class")
        frames.append((row, labels, boxes, [b[1] for b in actual]))
        if not baseline:
            people = [k for k, b in enumerate(boxes) if b.category == 0]
            if sorted(r["person_detection_id"] for r in rec["reviews"]) != people:
                raise ValueError("Missing or duplicated assessment")
            for item in ITEMS:
                states = Counter(r[item]["state"] for r in rec["reviews"])
                if states != Counter(rec["counts"]["by_equipment"][item]):
                    raise ValueError("Inconsistent dashboard counts")
            associated[i] = dict(links=align(labels, boxes), reviews=rec["reviews"])
    result = analyze(frames, 0.25)
    matrix = result["matrix"]
    classes = {}
    for k, name in enumerate(names):
        support = sum(matrix[k])
        predicted = sum(r[k] for r in matrix)
        tp = matrix[k][k]
        ap = data["ap"]["classes"][name]
        classes[name] = dict(
            support=support,
            tp=tp,
            fp=predicted - tp,
            fn=support - tp,
            precision=ratio(tp, predicted),
            recall=ratio(tp, support),
            ap50=ap["ap50"],
            ap50_95=ap["ap50_95"],
        )
    ap_scores = {}
    for field in ("ap50", "ap50_95"):
        values = [c[field] for c in classes.values()]
        mean = sum(values) / len(values)
        if not all(0 <= v <= 1 for v in values) or not math.isclose(
            mean, data["ap"]["mean"][field]
        ):
            raise ValueError("Inconsistent AP")
        ap_scores["m" + field] = mean
    counts = result["counts"]
    summary = dict(
        classes=classes,
        counts=counts,
        matrix=matrix,
        size=result["size"],
        family=result["family"],
        precision=ratio(counts["tp"], counts["tp"] + counts["fp"]),
        recall=ratio(counts["tp"], counts["tp"] + counts["fn"]),
        detector=timing(data["detector"]),
        application=timing(data["application"]),
        **ap_scores,
    )
    evidence = []
    if not baseline:
        summary["review"], evidence = person_review(associated, entries)
    return summary, dict(decisions=evidence, events=result["events"])


def build(folder):
    rows, refs = load()
    entries = reviews(folder, rows, refs)
    summary = dict(
        protocol="e3039f3",
        ledger=LEDGER_SHA,
        groups=Counter(r["group"] for r in rows),
        images=len(rows),
        sample_images=len({e["row"] for e in entries}),
        models={},
    )
    details = {}
    for key in CATALOG:
        raw = checked(folder / "results" / f"{key}.json", CAPTURES[key])
        data = json.loads(raw)
        model, details[key] = summarize(data, key, rows, refs, entries)
        model["capture_sha256"] = hashlib.sha256(raw).hexdigest()
        summary["models"][key] = model
    summary.update(gates(summary["models"][PPE]))
    for name, value in (("details", details), ("summary", summary)):
        (folder / f"{name}.json").write_text(json.dumps(value, allow_nan=False, indent=2))
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    payload = json.dumps(summary, allow_nan=False).replace("<", "\\u003c")
    (folder / "index.html").write_text(template.replace("__REPORT__", payload), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(build(args.folder)["verdict"])
