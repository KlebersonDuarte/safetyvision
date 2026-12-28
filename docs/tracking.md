# Person tracking comparison

Use the five single shots from the [temporal experiment](video.md). Keep raw frame-local evidence available even if a tracker has yet to assign a number. This experiment neither changes PPE decisions nor enables automatic alert suppression.

## What was compared

- The frozen YOLO26s detector at 960 ran again in CUDA FP32. All 427 person boxes at the inclusive 0.25 cutoff and all 660 presentation times matched the earlier run. The recovered local tracker reproduced its original IDs.
- Compare local recovery, [Ultralytics ByteTrack and BoT-SORT](https://docs.ultralytics.com/modes/track/) using 8.4.251 defaults, with fresh state per shot. BoT-SORT uses sparse optical flow with ReID disabled. External trackers receive weak proposals above 0.10 for their standard second association stage. Only current boxes at or above 0.25 can enter scoring. Map each ID back to its original detection. Unconfirmed boxes have no scored track. A missing track can therefore cost recall.
- The optional filter considers only accepted person boxes before matching. For a candidate upper body, require 90% containment, a height ratio of 20–60%, a width ratio of 55–110%, top displacement within 8% of outer height and horizontal center displacement within 20% of outer width. Require an isolated pair. Keep the full extent even if its confidence is lower. This can hide a separate foreground person in crowded scenes. Preserve originals and disable the filter by default.
- Of 24 double detections inspected, 17 appeared duplicated. The filter removed 16, including all three jointly reviewed duplicates, and left seven distinct pairs intact. The suspected duplicate on rails frame 311 remained. All 24 had pairwise IoU below 0.50. The roof false person on control frame 40 scored 0.266. Neither external tracker confirmed it. They also left the selected body unconfirmed on rails frame 138. Treat both as pending detections.

## Exploratory scores

Codex marked visible person extents on a 320 × 180 grid with stable ordering inside each shot. Linear interpolation between 27 anchor frames, including two empty controls, supplied 248 reference boxes on 208 frames. Include the partially visible person on the left behind the rails. Windows are inclusive and zero-based. Control 0–47, close 0–47, pan 8–31, pair 48–95, rails 128–167. Run trackers over all frames before scoring windows. Give each shot a distinct ID namespace.

Use [TrackEval](https://pypi.org/project/trackeval/) for IDF1 and CLEAR at IoU 0.50 and mean HOTA across its standard thresholds. IDF1 measures identity consistency and coverage. HOTA combines detection and association quality. Missing tracks and bad localization both contribute to missed matches. Runtime below is the CPU median of 660 updates in the second run with one OpenCV thread, including optional filtering and ID mapping. It excludes decoding, YOLO, scoring and rendering. No end-to-end FPS claim.

| Tracker | Filter | IDF1 | HOTA | Switches | Matches | Extra | Missed | Median ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Local | Off | 52.11% | 51.84% | 3 | 113 | 42 | 135 | 0.021 |
| Local | On | 52.63% | 52.28% | 3 | 113 | 38 | 135 | 0.043 |
| ByteTrack | Off | 55.10% | 53.10% | 0 | 108 | 36 | 140 | 0.424 |
| ByteTrack | On | 55.81% | 53.49% | 0 | 108 | 31 | 140 | 0.441 |
| BoT-SORT | Off | 55.33% | 53.10% | 0 | 109 | 37 | 139 | 8.705 |
| BoT-SORT | On | 56.19% | 53.51% | 0 | 109 | 31 | 139 | 8.874 |

Two passes produced identical assignment and suppression traces. Across all 660 frames, filtering left 411 candidates. Local recovery assigned 411, ByteTrack 371 and BoT-SORT 378. Local track starts rose from 41 to 45. Fewer duplicates do not ensure less fragmentation. Prefer ByteTrack as a candidate for a low-cost optional display layer. Keep frame-local decisions independent and revisit pending boxes before any default change. This small, selected sample was inspected during development. It does not establish independent accuracy or performance on crowded scenes.

## Local reproduction

Use the earlier shots and traces, the frozen weights and the local keyframes.json ledger. The ledger stays out of Git with all media. To make another ledger use the shot names from scripts/video_clips.py. Each value is an ordered array of [frame_index, box_1, box_2, ...] rows with the same person order throughout each interval. Each box uses [left, top, right, bottom] in the 320 × 180 grid. Empty control rows contain just the frame index. Use a new output folder, or skip capture to replay an existing people.json with a new comparison folder.

~~~powershell
docker build --target tracking -q -t safetyvision:tracking .
if($LASTEXITCODE){throw "Build failed"}
$ErrorActionPreference="Stop"
$clips=(Resolve-Path runs/video-01/shots).Path
$weights=(Resolve-Path runs/tuning-02/pair/yolo26s/fit/weights/best.pt).Path
$prior=(Resolve-Path runs/video-01/final/trace).Path
$out=(Resolve-Path runs/tracking-01).Path
$mounts=@("--mount","type=bind,source=$clips,target=/clips,readonly","--mount","type=bind,source=$weights,target=/model/best.pt,readonly","--mount","type=bind,source=$prior,target=/prior,readonly","--mount","type=bind,source=$out,target=/output")
docker run --rm --network none --gpus all @mounts safetyvision:tracking python -u -m scripts.track_capture /clips /model/best.pt /prior /output/people.json
if($LASTEXITCODE){throw "Capture failed"}
docker run --rm --network none --mount "type=bind,source=$clips,target=/clips,readonly" --mount "type=bind,source=$out,target=/results" safetyvision:tracking python -u -m scripts.track_compare /clips /results/people.json /results/keyframes.json /results/verified
~~~
