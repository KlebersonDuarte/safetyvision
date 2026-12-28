# Temporary tracking and PPE persistence

This offline experiment keeps the [selective review](selective.md) and all original frame counts. Its secondary marker helps a reviewer find repeated evidence. Track numbers expire at the end of a shot. They have no meaning across files or cameras. Do not use them to count unique workers or incidents.

## Protocol

Use a fresh tracker for each continuous shot, source and settings revision. Cut boundaries are supplied by the experiment. There is no automatic edit detection. Only decoded frames containing explicit, unambiguous possible-absence evidence can advance a streak for one item on one track. Missing observations, positive detections, uncertain evidence and gaps over 250 ms reset that streak. The marker requires at least three consecutive observations spanning 400 ms by presentation time. Neither the original state nor the counts change. No retrospective marking.

The adjacent baseline requires mutual best person boxes with IoU at least 0.50 and a margin over 0.10 in both directions. A second tracker also tries to recover isolated numbers within 125 ms of the last observation, requiring IoU at least 0.70 and no competing adjacent match. Recovery never restores evidence. Both processes consume the same detections and must produce identical persistence signals. The heuristic uses no face or appearance features. Crossings and duplicate boxes can still cause errors.

## Footage and rights

Use these pinned public sources locally for research. Keep video, traces and screenshots out of Git. Download the original files to an ignored folder as indicated below. The lab transcodes short excerpts to silent 1280 × 720 H.264 and checks every normalized timestamp. This preparation step is separate from the bounded fixture reader. Only the five single-shot fixtures enter inference.

- [A construction framer talks about protecting his crew from falls](https://commons.wikimedia.org/wiki/File:A_construction_framer_talks_about_protecting_his_crew_from_falls.webm), NIOSH, 2014. Commons lists this US government work as public domain in the US. Save as source.webm.
- [Workers dismantling scaffolding](https://commons.wikimedia.org/wiki/File:Workers_dismantling_scaffolding.ogv), Pleclown, 2012, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Save as scaffold.ogv. Retain attribution, changes and the same license for shared adaptations. No footage is included here.

The first 804-frame diagnostic contained visible corruption in the original scaffold source, including frames 132 and 211. That run is excluded. The second run restricts the first scaffold shot to the initial four seconds. The clips were selected visually. This is an exploratory sample of two sources with repeated subjects. It has no exhaustive person or event ground truth.

## Measurements

One pass on an RTX 3060 with YOLO26s at 960, 0.25 confidence, FP32 and batch one. After ten detector warmups and segmenter initialization, synchronized timing includes reading and decoding, inference, optional masks, review and both trackers. It excludes trace writes, rendering, playback, startup and camera queues. One local run reached 30.94 FPS, 27.92 ms median and 50.82 ms p95. Peak PyTorch allocated memory was 207.5 MiB and reserved memory was 262 MiB. These numbers cannot establish live capacity.

| Shot | Start (s) | Frames | Frames with person | Mask calls | Adjacent starts | Recovery starts | Raw streaks | Reach 400 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Roof control | 48 | 48 | 1 | 0 | 1 | 1 | 0 | 0 |
| Close view | 9 | 120 | 118 | 0 | 2 | 1 | 0 | 0 |
| Camera pan | 87.5 | 60 | 52 | 0 | 2 | 1 | 3 | 1 |
| Scaffold pair | 0 | 96 | 57 | 2 | 7 | 4 | 7 | 2 |
| Behind rails | 44 | 336 | 175 | 25 | 46 | 34 | 32 | 0 |
| Total | | 660 | 403 | 27 | 58 | 41 | 42 | 3 |

Across 427 person boxes, 121 item observations were potentially missing. Five streaks reached 200 ms (36 item observations), three reached 400 ms (16) and one reached 800 ms (2). All three at 400 ms concerned high-visibility clothing. The first markers landed at frame 19 of the pan and frames 60 and 86 of the pair, about 417–418 ms after onset. The last two occurred on the same track.

A false person box appeared on roof tiles at frame 40 without a PPE alert. Nested torso and full-body detections behind rails at frames 159 and 160 duplicated a person. The gap recovery experiment produced 17 fewer track starts, including questionable resumptions around duplicates. A lower count cannot establish tracking accuracy. Behind rails the detector often lost people, interrupting all 32 streaks before 400 ms. Keep raw review visible. Evaluate duplicate handling and independently annotated occlusions before choosing a duration or promoting this policy.

## Reproduce

Use the repository environment, both original files in runs/video-01 and the verified local checkpoints from the selective experiment. Use fresh output directories. The Docker container runs with no network and reads only the derived clips and weights. The local viewer is a schematic silent MP4 with per-shot times, box positions and counts. Its global playhead concatenates the five shots. The chart uses a separate horizontal time scale per shot.

~~~powershell
.\.venv\Scripts\python.exe -W error -u -m scripts.video_clips runs/video-01 runs/video-01/shots
if($LASTEXITCODE){throw "Clip preparation failed"}
$ErrorActionPreference="Stop"
docker build --target sliced -q -t safetyvision:video .
if($LASTEXITCODE){throw "Build failed"}
$clips=(Resolve-Path runs/video-01/shots).Path
$weights=(Resolve-Path runs/tuning-02/pair/yolo26s/fit/weights/best.pt).Path
$seg=(Resolve-Path weights/yolo26s-seg.pt).Path
$out=(New-Item -ItemType Directory runs/video-01/final).FullName
$mounts=@("--mount","type=bind,source=$clips,target=/clips,readonly","--mount","type=bind,source=$weights,target=/model/best.pt,readonly","--mount","type=bind,source=$seg,target=/model/yolo26s-seg.pt,readonly","--mount","type=bind,source=$out,target=/output")
docker run --rm --network none --gpus all @mounts safetyvision:video python -u -m scripts.video_experiment /clips /model/best.pt /model/yolo26s-seg.pt /output/trace
if($LASTEXITCODE){throw "GPU experiment failed"}
.\.venv\Scripts\python.exe -W error -m scripts.video_report runs/video-01/final/trace runs/video-01/results
.\.venv\Scripts\python.exe -m pytest -q -W error
~~~

For a report-only replay, use the video_report command with an existing trace and a new output directory. The report rejects incomplete frame sequences and rechecks every encoded presentation timestamp.
