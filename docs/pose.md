# Pose-assisted PPE assignment

This offline experiment tests anatomical regions while keeping the original [person and equipment detections](association.md) fixed. Full-image YOLO26s at 960 and 25% remains the default control. The optional second model is [Ultralytics YOLO26s-Pose](https://docs.ultralytics.com/tasks/pose/) trained on COCO keypoints. Review the [model license](https://www.ultralytics.com/license) before reuse.

## Existing local report

~~~powershell
.\.venv\Scripts\python.exe -m scripts.pose_report datasets/construction-ppe/ppe-v1 runs/calibration-01 runs/association-01 runs/pose-01
Start-Process .\runs\pose-01\index.html
.\.venv\Scripts\python.exe -m pytest -q -W error
~~~

The report checks the previous capture digest, all full-image boxes and scores, model and dataset identities, configuration, timings and replayed assessments. Keep weights, pose coordinates, ledgers, images and reports private and outside Git. Only validation media are needed. No API, external uploads, camera or persistent person identity is involved.

- Use controls.csv and focus.csv from the prior study. Place challenge.csv in the new output folder with the [same columns](association.md). Label both items before reading model outputs. The challenge must exclude both prior sets of scene groups.
- To reproduce the selection, traverse the frozen validation rows and labels in order. Exclude prior groups and row 527's group if present. Take reference people with native height ≥75 px and width ≥58% of height. Shuffle using Python Random(42), then keep the first 24 distinct groups. This favors broad boxes including bent poses. It is not a posture annotation.
- Optionally add changes.csv after inspecting all differing outputs. Use row, detection, item and expected as columns without spaces. IDs are prediction indices for this diagnostic only. The report rejects stale, duplicate or incomplete change keys. Treat this selected subset as error analysis.
- In the viewer select a cohort and toggle zoom and landmarks. The fixed and guided panels show the same person. A separate region source indicates fallback. The full skeleton is visual context. Only face, shoulder and hip landmarks can change the two regions.

## Fresh GPU measurement

Start with a new ignored folder and the trusted tuned checkpoint. Verify the digest of the [official release asset](https://github.com/ultralytics/assets/releases/tag/v8.4.0) before loading it. Only the download and image build need network access. The following commands mount no labels or test media during inference.

~~~powershell
$pose="weights/yolo26s-pose.pt"
if(!(Test-Path $pose)){
    curl.exe -sSL --fail --proto "=https" --proto-redir "=https" --remove-on-error -o $pose https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s-pose.pt
    if($LASTEXITCODE){throw "Download failed"}
}
if((Get-FileHash $pose).Hash -ne "a083adb42303728ae14c4bd6bd56d80da46f82fb2564dbd6f31dcc92ea321646"){throw "Wrong pose checkpoint"}
docker build --target sliced -q -t safetyvision:pose .
if($LASTEXITCODE){throw "Build failed"}
New-Item -ItemType Directory runs/pose-02 -ErrorAction Stop | Out-Null
$ErrorActionPreference="Stop"
$root=(Resolve-Path datasets/construction-ppe/ppe-v1).Path
$weights=(Resolve-Path runs/tuning-02/pair/yolo26s/fit/weights/best.pt).Path
$pose=(Resolve-Path weights/yolo26s-pose.pt).Path
$out=(Resolve-Path runs/pose-02).Path
$mounts=@()
foreach ($item in @("manifest.jsonl","images/val")) {
    $mounts+=@("--mount","type=bind,source=$root/$item,target=/ppe/$item,readonly")
}
$mounts+=@("--mount","type=bind,source=$weights,target=/model/best.pt,readonly","--mount","type=bind,source=$pose,target=/model/yolo26s-pose.pt,readonly","--mount","type=bind,source=$out,target=/results")
foreach ($mode in @("pose","geometry")) {
    $extra=@()
    if($mode -eq "pose"){$extra=@("--pose","/model/yolo26s-pose.pt")}
    docker run --rm --network none --gpus all @mounts safetyvision:pose python -u -m scripts.pose_benchmark /ppe /model/best.pt "/results/$mode.json" @extra
    if($LASTEXITCODE){throw "Benchmark failed"}
}
~~~

For a second run, use another fresh directory, reverse the order and compare the saved replay objects. Point the report at the new directory after preparing its private review ledgers.

## Experimental policy

Use mutual best person matches at IoU ≥0.50 with a margin above 0.10 in both directions. A pose never creates a person or PPE cue. Require landmark scores ≥0.50 inside the original person box. Use at least two of the five facial landmarks for the head and both shoulders plus both hips for clothing. Expand their enclosing rectangle by fractions of person height (horizontal, above, below) of (0.14, 0.16, 0.11) or (0.15, 0.08, 0.08), clipped to the person. Fall back independently when points are missing. Preserve original boundary and minimum-size checks. Apply the same ownership, visibility and conflict rules. These thresholds are exploratory.

## Paired validation

Two independent process orders on one RTX 3060 each used 10 warmups and 3 × 204 synchronized samples per mode, batch one, CUDA FP32. Timing includes JPEG decoding, model calls, transfer of detections and landmarks, association and visibility. It excludes reading files, queues, display and camera I/O. Memory is peak PyTorch allocation. The repeat gave identical saved predictions and decisions. The table uses the pose-first repeat.

| Mode | Median ms | p95 ms | FPS | Peak MiB |
| --- | ---: | ---: | ---: | ---: |
| Geometry | 37.76 | 56.35 | 25.01 | 203.5 |
| Pose with fallback | 67.40 | 99.31 | 13.89 | 243.3 |

485 of 722 person detections paired with poses. Landmarks drove 382 head and 478 torso regions. Both methods agreed with the same 32/52 controls, 4/6 focus judgments and 40/48 new assessments. Counts include missed people. The two historical cohorts share some scene groups. Report each separately. The new cohort uses distinct groups. All judgments are exploratory, without independent human adjudication.

Sixteen of 1,444 states changed across 12 images. Some ownership disputes resolved, but a background helmet was also linked to a foreground person. Keypoints cannot establish depth order or PPE use. Keep geometry as the control and use pose only for investigation. The test set stays sealed.
