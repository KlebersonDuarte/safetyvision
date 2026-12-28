"""Short-lived tracklets and an optional persistence signal for one continuous shot."""

from dataclasses import dataclass, field

from safetyvision import association, pose

POLICY = dict(
    version="consecutive-v1",
    iou=pose.POLICY["person_iou"],
    margin=pose.POLICY["match_margin"],
    max_gap_us=250_000,
    min_samples=3,
    duration_us=400_000,
    resume_us=125_000,
    resume_iou=0.70,
)


@dataclass
class _Track:
    number: int
    box: tuple[float, ...]
    seen_us: int
    streaks: dict[str, tuple[int, int]] = field(default_factory=dict)

    def observe(self, item, state, now):
        if state not in association.STATES:
            raise ValueError("Invalid equipment assessment")
        if state != "potentially_missing":
            self.streaks.pop(item, None)
            return dict(samples=0, elapsed_us=0, persistent=False)
        start, samples = self.streaks.get(item, (now, 0))
        self.streaks[item] = start, samples + 1
        return dict(
            samples=samples + 1,
            elapsed_us=now - start,
            persistent=samples + 1 >= POLICY["min_samples"]
            and now - start >= POLICY["duration_us"],
        )


class ShotTracker:
    """Use a new object at each source, shot, settings change or decoding failure."""

    def __init__(self, *, resume=False):
        self._resume = resume
        self._last_us = None
        self._tracks = {}
        self._next = 1

    def update(self, timestamp_us, detections, frame):
        """Keep raw reviews immutable. Only mutually clear adjacent boxes inherit history."""
        if frame["capability"] != "ppe":
            raise ValueError("Expected a successful PPE frame")
        people = {r["person_detection_id"]: r for r in frame["reviews"]}
        if len(people) != frame["people_count"] or len(people) != len(frame["reviews"]):
            raise ValueError("Inconsistent person reviews")
        boxes = {}
        for pid in people:
            if not 0 <= pid < len(detections) or detections[pid].label != "person":
                raise ValueError("Expected frame-local person detection")
            boxes[pid] = detections[pid].box
        output = self._link(timestamp_us, boxes)
        for row in output:
            track = self._tracks[row["track"]]
            review = people[row["person_detection_id"]]
            row["signals"] = {
                item: track.observe(item, review[item]["state"], timestamp_us)
                for item in association.ITEMS
            }
        return output

    def link(self, timestamp_us, boxes):
        """Associate validated person boxes alone for the tracking benchmark."""
        output = self._link(timestamp_us, boxes)
        for track in self._tracks.values():
            track.streaks.clear()
        return output

    def _link(self, timestamp_us, boxes):
        if type(timestamp_us) is not int or timestamp_us < 0:
            raise ValueError("Expected a nonnegative integer presentation time")
        if self._last_us is not None and timestamp_us <= self._last_us:
            raise ValueError("Non-increasing presentation time")

        previous = {
            k: t.box
            for k, t in self._tracks.items()
            if t.seen_us == self._last_us and timestamp_us - t.seen_us <= POLICY["max_gap_us"]
        }
        matches = pose.match_boxes(boxes, previous)
        current = {}
        if self._resume:
            # Recover only isolated display numbers. Any miss destroys the evidence streak.
            recent = {
                k: t
                for k, t in self._tracks.items()
                if timestamp_us - t.seen_us <= POLICY["resume_us"]
            }
            lost = {k: t.box for k, t in recent.items() if k not in previous}
            for pid, k in pose.match_boxes(boxes, lost).items():
                if (
                    pid not in matches
                    and pose.overlap(boxes[pid], lost[k]) >= POLICY["resume_iou"]
                    and not any(
                        pose.overlap(boxes[pid], b) >= POLICY["iou"] for b in previous.values()
                    )
                ):
                    matches[pid] = k
            for k, track in recent.items():
                if k not in matches.values() and all(
                    pose.overlap(track.box, b) < POLICY["iou"] for b in boxes.values()
                ):
                    track.streaks.clear()
                    current[k] = track
        output = []
        for pid in boxes:
            resumed = pid in matches and matches[pid] not in previous
            if pid in matches:
                track = self._tracks[matches[pid]]
                track.box = boxes[pid]
                track.seen_us = timestamp_us
            else:
                track = _Track(self._next, boxes[pid], timestamp_us)
                self._next += 1
            current[track.number] = track
            output.append(dict(person_detection_id=pid, track=track.number, resumed=resumed))
        self._tracks = current
        self._last_us = timestamp_us
        return output
