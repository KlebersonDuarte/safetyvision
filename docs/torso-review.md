# Torso visibility and person-guided ROI

Use the [calibration capture](calibration.md) and its frozen YOLO26s checkpoint. The local report compares full-frame 960, full plus regions of interest (ROI) and the prior selective SAHI capture at 25% on the same 204 validation images. Keep test and external scenes sealed. This is a box-level experiment. Never infer missing equipment from an empty crop.

## Rebuild an existing local review

~~~powershell
.\.venv\Scripts\python.exe -m scripts.torso_report datasets/construction-ppe/ppe-v1 runs/calibration-01 runs/roi-01
Start-Process .\runs\roi-01\index.html
~~~

Filter the ledger by inconclusive reviews or recovered matches. Each link opens the corresponding event. For additions, inspect the exact source square on the left, the cyan reference and the amber prediction. Disable zoom for the full scene. Inputs, review CSV, images, JSON, charts and pages stay outside Git. Keep local images private. Retain the dataset attribution when reviewing [Construction-PPE](dataset.md).

## Independent review

Start with a fresh folder and no model overlays. The contact sheets use the frozen validation labels, ordered by manifest row and zero-based reference index. Headers show native dimensions. Dark padding indicates the image boundary. Enlargement is for inspection only.

~~~powershell
$py=".\.venv\Scripts\python.exe"
& $py -m scripts.torso_audit datasets/construction-ppe/ppe-v1 runs/roi-02
if($LASTEXITCODE){throw "Audit preparation failed"}
~~~

Complete audit.csv locally before opening predictions. Preserve row and reference keys. For each box record obstruction as visible (any apparent foreground blockage, including arms or tools), none_seen or unclear. Separately choose one visibility assessment and its primary reason.

| Visibility for the decision | Allowed reason | Interpretation |
| --- | --- | --- |
| sufficient | consistent | Torso and garment appear interpretable and compatible with the reference |
| insufficient | scale, blur, occlusion, crop | Too little usable visual evidence |
| unknown | garment, position, owner | Clothing semantics, box placement or assignment need adjudication |

A partly blocked torso can still be legible. Bright fabric alone does not establish garment type. Use projected short side = 640 × min(native box width, native box height) / longer image side. This controls for source scale without estimating physical distance. Separate scale from occlusion as in [CityPersons](https://arxiv.org/abs/1702.05693). The bins and decision rules are local hypotheses.

The assess helper exercises reviewed inputs only. Conflicting evidence, disputed ownership, uncertain placement, known inadequate visibility or a cue of unknown visibility are inconclusive. With no cue and no known failure use not_detected. Sufficient visibility and valid worn evidence yield detected. Explicit unambiguous no_vest evidence alone may yield potentially_missing for review. Never interpret a prediction as an automatic worker decision.

## Paired GPU run

Run from the project root. The prior quality.json must match the pinned checkpoint, manifest, adapter and runtime. The two fresh processes preserve the full predictions exactly. Separate predictors use the same weights. Both must report CUDA FP32. Test images and labels remain unmounted.

~~~powershell
docker build --target sliced -q -t safetyvision:roi .
if($LASTEXITCODE){throw "Build failed"}
$ErrorActionPreference="Stop"
$root=(Resolve-Path datasets/construction-ppe/ppe-v1).Path
$weights=(Resolve-Path runs/tuning-02/pair/yolo26s/fit/weights/best.pt).Path
$out=(Resolve-Path runs/roi-02).Path
$mounts=@()
foreach ($item in @("manifest.jsonl","images/val","labels/val")) {
    $mounts+=@("--mount","type=bind,source=$root/$item,target=/ppe/$item,readonly")
}
$mounts+=@("--mount","type=bind,source=$weights,target=/model/best.pt,readonly","--mount","type=bind,source=$out,target=/results")
& $py -c "import json,sys; from scripts.selection import SMALL_SHA,NAMES; from scripts.verify_ppe import MANIFEST_SHA; f=open(sys.argv[1],'x'); json.dump(dict(weights=SMALL_SHA,manifest=MANIFEST_SHA,limits=dict.fromkeys(NAMES,.25)),f); f.close()" "$out/fixed.json"
if($LASTEXITCODE){throw "Policy creation failed"}
foreach ($mode in @("whole","roi")) {
    docker run --rm --network none --gpus all @mounts safetyvision:roi python -u -m scripts.sliced_inference /ppe /model/best.pt "/results/$mode.json" $mode --tuned --policy /results/fixed.json
    if($LASTEXITCODE){throw "Inference failed"}
}
& $py -m scripts.torso_report $root runs/calibration-01 $out
if($LASTEXITCODE){throw "Report failed"}
Start-Process "$out/index.html"
~~~

1. Accept full detections at raw confidence ≥ 0.25. Use only detected people at least 24 native pixels tall and at most 200 pixels tall at 960. Skip people with a clothing cue centered inside their width and between 10% and 72% of their height. Target up to four by descending confidence.
2. Center a square on each target with side 1.5 times its longer dimension, minimum 160 px, shifted and bounded to fit. Batch the native crops at 640 using [Ultralytics predict](https://docs.ultralytics.com/modes/predict/). Map coordinates back. Require a single eligible person matching the target. Reject conflicting crop classes. Keep at most the strongest torso cue and reject conflicts at intersection over smaller area ≥ 0.50. Original predictions are preserved. This geometry is a proposal heuristic, with no ownership ground truth.
3. Compare against original labels at IoU ≥ 0.50. Keep disputed labels in every denominator. A class swap is both a miss and a false positive. The selective SAHI comparison uses cached predictions at the same threshold. Its previous timing used other limits.
4. Measure decode through filtering with CUDA synchronization, ten warmups and three passes per mode. Exclude file reads, queues, camera and UI. FPS uses mean elapsed time. Memory is peak PyTorch allocation. Check the subgroup triggering crops separately.

## Validation findings

| Method | no_vest TP / FP / FN | Precision | Recall | Below 8 px | vest TP / FP |
| --- | --- | --- | --- | --- | --- |
| Full | 58 / 15 / 61 | 79.5% | 48.7% | 5/36 | 538 / 41 |
| Full + ROI | 62 / 19 / 57 | 76.5% | 52.1% | 9/36 | 546 / 42 |
| Selective SAHI | 63 / 25 / 56 | 71.6% | 52.9% | 10/36 | 559 / 62 |

One prediction-blind visual pass by Codex flagged 25 low-visibility cases and 28 unresolved cases among 119 references across 81 images and 50 groups. The other 66 appeared plausible. The added no_vest matches include two unresolved by scale. Review judgments require independent confirmation. They do not change annotations or measure system abstention.

ROI used 75 crops on 40 images. Of 61 original misses, 17 had no suitable person anchor at the reference center and 22 had a selected anchor. On the RTX 3060, full versus ROI measured 31.67 vs 31.77 ms median, 48.68 vs 59.80 ms p95, 29.48 vs 27.46 FPS and 203.5 vs 315.2 MiB. Activated frames alone reached 72.24 ms p95 with ROI. Keep full 960 as control. Reserve crops for optional review pending independent person-level evaluation.
