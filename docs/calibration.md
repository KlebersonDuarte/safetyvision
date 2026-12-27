# Class thresholds and selective SAHI

Use the frozen [YOLO26s checkpoint](fine-tuning.md), the original tuned batch capture and the [SAHI adapter](sahi.md). The experiment selects confidence cutoffs for labeled boxes. Scores remain detector outputs. It does not estimate calibrated probabilities, assign equipment to workers or decide compliance.

## Local replay

Run from the repository root in PowerShell. Existing evidence can be rebuilt without a GPU. The report verifies the validation manifest, media, labels, saved policy, replayed boxes, runtime configuration and original batch capture. Keep generated pages, media, weights and data outside Git.

~~~powershell
.\.venv\Scripts\python.exe -m scripts.calibration_report datasets/construction-ppe/ppe-v1 runs/calibration-01 runs/tuning-02/review/yolo26s-quality.json
Start-Process .\runs\calibration-01\index.html
~~~

The summary links to four confusion matrices. Click a nonzero cell for its errors. Compare the original frame, cyan reference and orange prediction. A candidate can be below threshold or overlap too little. A substitution contributes one false positive and one false negative. The dashboard distinguishes the earlier eight-image rectangular validation from the new single-image control.

## Reproduce from scratch

Use the verified local weights and capture from tuning-02. Choose a new output directory. The GPU containers run offline with read-only inputs and a dedicated writable output. Only the image build needs network access. Test media stay unmounted.

~~~powershell
docker build --target sliced -q -t safetyvision:calibration .
if($LASTEXITCODE){throw "Build failed"}
New-Item -ItemType Directory -Path runs/calibration-02 -ErrorAction Stop | Out-Null
$ErrorActionPreference="Stop"
$root=(Resolve-Path datasets/construction-ppe/ppe-v1).Path
$weights=(Resolve-Path runs/tuning-02/pair/yolo26s/fit/weights/best.pt).Path
$out=(Resolve-Path runs/calibration-02).Path
$mounts=@()
foreach ($item in @("manifest.jsonl","images/val","labels/val")) {
    $mounts+=@("--mount","type=bind,source=$root/$item,target=/ppe/$item,readonly")
}
$mounts+=@("--mount","type=bind,source=$weights,target=/model/best.pt,readonly","--mount","type=bind,source=$out,target=/results")
docker run --rm --network none --gpus all @mounts safetyvision:calibration python -u -m scripts.sliced_inference /ppe /model/best.pt /results/quality.json quality --tuned
if($LASTEXITCODE){throw "Capture failed"}
.\.venv\Scripts\python.exe -m scripts.calibration $root $out
if($LASTEXITCODE){throw "Calibration failed"}
foreach ($mode in "whole","sliced") {
    docker run --rm --network none --gpus all @mounts safetyvision:calibration python -u -m scripts.sliced_inference /ppe /model/best.pt "/results/$mode.json" $mode --tuned --policy /results/policy.json
    if($LASTEXITCODE){throw "Failed to measure $mode"}
}
.\.venv\Scripts\python.exe -m scripts.calibration_report $root $out runs/tuning-02/review/yolo26s-quality.json
if($LASTEXITCODE){throw "Report failed"}
Start-Process "$out/index.html"
~~~

## Protocol

- The 204 validation images contain 114 scene groups and 2,213 boxes. Assign the largest groups first to the least populated of five folds, resolving ties by group name and fold order. Score each fold with thresholds learned on the other four. The validation set previously informed checkpoint selection. Keep test and independent external scenes separate.
- Sweep inclusive raw cutoffs from 0.05 through 0.90 in 0.05 increments. Recompute same-class one-to-one matches at IoU ≥ 0.50 at every step. Optimize F1 for person, helmet and vest. Use F0.5 for no_helmet and no_vest to favor precision. Ties favor proximity to 0.25, then the higher threshold. Fall back to 0.25 when no candidate matches. See [threshold tuning](https://scikit-learn.org/stable/modules/classification_threshold.html) and [F-beta](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.fbeta_score.html).
- Fit on whole-image predictions. Apply the same limits to whole and merged candidates. Preserve accepted full detections and consider merged predictions in descending score order. Only add predicted boxes with a projected short side below eight pixels at 640 and no existing same-region conflict at intersection over smaller area ≥ 0.50. All 2,274 original-scale tiles are processed. Selection happens after inference.
- The dashboard reports pooled out-of-fold counts. A separate fit on all validation images yields an experimental policy in policy.json. The refit scores in summary.json are descriptive. Keep the original 25% control available. No application defaults are changed.
- Benchmark the refit policy in separate FP32 processes on the RTX 3060. Use ten warmups, three passes of 204, CUDA synchronization, batch one source and up to eight tiles per batch. Time JPEG decoding through returned boxes including filtering. Exclude file reads, camera I/O, queues and display. Verify exact first-pass predictions against the saved capture. GPU peaks describe PyTorch allocations.

## Observed validation results

| Single-image adapter | TP | FP | FN | Small hits / 509 |
| --- | ---: | ---: | ---: | ---: |
| Full 960 at 25% | 1827 | 160 | 386 | 245 |
| Selective SAHI at 25% | 1900 | 279 | 313 | 312 |
| Full 960 with grouped thresholds | 1785 | 116 | 428 | 220 |
| Selective SAHI with grouped thresholds | 1871 | 211 | 342 | 300 |

The refit limits in class order were 35%, 40%, 30%, 40% and 25%. The no_vest threshold ranged from 25% to 55% across folds. Grouped full-image tuning reduced no_vest false positives from 15 to 12 while losing ten correct matches. The experiment does not justify automatically promoting these limits. Selective SAHI took 109.02 ms median versus 31.19 ms for the full view. Reserve it for targeted review pending independent evaluation.
