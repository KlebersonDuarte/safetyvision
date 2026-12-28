"""Compare shot-local IDs on shared person detections with optional nested-box filtering."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np

from safetyvision.duplicates import nested_people
from safetyvision.pose import overlap
from safetyvision.temporal import ShotTracker
from scripts.error_review import CUTOFF
from scripts.selection import SMALL_SHA
from scripts.video_clips import SHOTS, decode, digest

METHODS = ("local", "bytetrack", "botsort")


def references(keys, count):
    """Interpolate manually anchored visible extents in fixed, per-shot lane order."""
    times = [k[0] for k in keys]
    if len(times) < 2 or times != sorted(set(times)) or not 0 <= times[0] < times[-1] < count:
        raise ValueError("Invalid reference interval")
    result = {}
    for index in range(len(keys) - 1):
        start, *a = keys[index]
        stop, *b = keys[index + 1]
        for t in range(start, stop + 1):
            result[t] = []
            for src, dst in zip(a, b, strict=True):
                p = (t - start) / (stop - start)
                box = [4 * ((1 - p) * v + p * w) for v, w in zip(src, dst, strict=True)]
                x, y, r, bottom = box
                if not (0 <= x < r <= 1280 and 0 <= y < bottom <= 720):
                    raise ValueError("Invalid reference box")
                result[t].append(box)
    return result


def mot_data(records):
    """Pack windows as disjoint trajectories with dense IDs and original box coordinates."""
    gt_ids, track_ids = {}, {}
    data = dict(gt_ids=[], tracker_ids=[], similarity_scores=[])
    for shot, truth, outputs in records:
        data["gt_ids"].append(
            np.array(
                [gt_ids.setdefault((shot, i), len(gt_ids)) for i in range(len(truth))], dtype=int
            )
        )
        data["tracker_ids"].append(
            np.array([track_ids.setdefault((shot, i), len(track_ids)) for i in outputs], dtype=int)
        )
        data["similarity_scores"].append(
            np.array(
                [[overlap(g, b) for b in outputs.values()] for g in truth], dtype=float
            ).reshape(len(truth), len(outputs))
        )
    data.update(
        num_timesteps=len(records),
        num_gt_ids=len(gt_ids),
        num_tracker_ids=len(track_ids),
        num_gt_dets=sum(map(len, data["gt_ids"])),
        num_tracker_dets=sum(map(len, data["tracker_ids"])),
    )
    return data


def evaluate(records):
    from trackeval.metrics import CLEAR, HOTA, Identity

    data = mot_data(records)
    config = {"THRESHOLD": 0.5, "PRINT_CONFIG": False}
    scores = CLEAR(config).eval_sequence(data)
    return dict(
        frames=data["num_timesteps"],
        reference=data["num_gt_dets"],
        idf1=float(Identity(config).eval_sequence(data)["IDF1"]),
        hota=float(HOTA().eval_sequence(data)["HOTA"].mean()),
        switches=int(scores["IDSW"]),
        tp=int(scores["CLR_TP"]),
        fp=int(scores["CLR_FP"]),
        fn=int(scores["CLR_FN"]),
    )


def make_tracker(method):
    if method == "local":
        return ShotTracker(resume=True)
    from ultralytics.trackers import BOTSORT, BYTETracker
    from ultralytics.utils import ROOT, YAML

    settings = YAML.load(ROOT / "cfg" / "trackers" / f"{method}.yaml")
    if settings.get("with_reid", False) or settings["track_high_thresh"] != CUTOFF:
        raise ValueError("Unexpected tracker configuration")
    return {"bytetrack": BYTETracker, "botsort": BOTSORT}[method](SimpleNamespace(**settings))


def external_ids(tracker, people, image, accepted):
    from ultralytics.engine.results import Boxes

    indices = list(people)
    boxes = Boxes(
        np.asarray(list(people.values()), dtype=np.float32).reshape(-1, 6), image.shape[:2]
    )
    ids = {}
    for row in tracker.update(boxes, img=image):
        idx = int(row[7])
        if not 0 <= idx < len(indices):
            raise ValueError("Unexpected source index")
        pid = indices[idx]
        if pid in accepted:
            if pid in ids or int(row[4]) in ids.values():
                raise ValueError("Non-unique association")
            ids[pid] = int(row[4])
    return ids


def step(tracker, method, row, image, filter_nested):
    people = dict(enumerate(row["people"]))
    boxes = {i: p[:4] for i, p in people.items() if p[4] >= CUTOFF}
    removed = nested_people(boxes) if filter_nested else {}
    for i in removed:
        del boxes[i]
        del people[i]
    if method == "local":
        ids = {r["person_detection_id"]: r["track"] for r in tracker.link(row["us"], boxes)}
    else:
        ids = external_ids(tracker, people, image, boxes)
    return removed, ids, {tid: boxes[i] for i, tid in ids.items()}


def compare(clips, capture, anchors, output):
    import cv2

    cv2.setNumThreads(1)
    data = json.loads(capture.read_text())
    if data["weights"] != SMALL_SHA:
        raise ValueError("Unexpected model")
    keys = json.loads(anchors.read_text())
    output.mkdir()
    results = {}
    for filtered in (False, True):
        for method in METHODS:
            tag = method + ("_filtered" if filtered else "_raw")
            records = []
            samples = []
            shots = {}
            with (output / f"{tag}.jsonl").open("x") as file:
                for name, (_, _, count) in SHOTS.items():
                    path = clips / f"{name}.mp4"
                    shot = data["shots"][name]
                    if digest(path) != shot["sha256"]:
                        raise ValueError("Unexpected clip digest")
                    truth = references(keys[name], count)
                    tracker = make_tracker(method)
                    tracks = set()
                    assigned = removed = 0
                    for i, ((us, f), row) in enumerate(
                        zip(decode(path, count), shot["rows"], strict=True)
                    ):
                        if us != row["us"]:
                            raise ValueError("Mismatched timestamps")
                        image = f.to_ndarray(format="bgr24")
                        start = perf_counter_ns()
                        suppressed, ids, outputs = step(tracker, method, row, image, filtered)
                        samples.append((perf_counter_ns() - start) / 1e6)
                        tracks.update(outputs)
                        assigned += len(outputs)
                        removed += len(suppressed)
                        if i in truth:
                            records.append((name, truth[i], outputs))
                        print(
                            json.dumps(
                                dict(shot=name, index=i, us=us, removed=suppressed, ids=ids)
                            ),
                            file=file,
                        )
                    shots[name] = dict(starts=len(tracks), assigned=assigned, removed=removed)
            totals = {
                k: sum(r[k] for r in shots.values()) for k in ("starts", "assigned", "removed")
            }
            results[tag] = dict(
                **totals,
                **evaluate(records),
                p50_ms=float(np.median(samples)),
                p95_ms=float(np.percentile(samples, 95)),
                mean_ms=float(np.mean(samples)),
                shots=shots,
            )
            print(tag, {k: v for k, v in results[tag].items() if k != "shots"})
    (output / "scores.json").write_text(
        json.dumps(
            dict(anchors=digest(anchors), capture=digest(capture), results=results),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("clips", "capture", "anchors", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    compare(args.clips, args.capture, args.anchors, args.output)
