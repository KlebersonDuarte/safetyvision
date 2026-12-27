# Instance segmentation and PPE ownership

The tuned YOLO26s detector supplies people and PPE evidence. A separate [Ultralytics YOLO26s-seg](https://docs.ultralytics.com/tasks/segment/) trained on COCO supplies person silhouettes. Neither model identifies workers. The mask model cannot infer helmet use, garment type or regulatory compliance. Check the [Ultralytics license](https://www.ultralytics.com/license) before deployment.

## Protocol

Run the original [fixed regions](association.md), the stricter [ownership checks](ownership.md) and fixed regions with mask screening separately. The third policy tests whether a silhouette can reject a bad link while preserving a second, well-supported link. It never reassigns evidence, creates a possible absence, overrides an unknown region or creates a person.

1. Use the same detector boxes at 960, confidence 0.25, batch one and CUDA FP32. Run the second model at 960 only in mask mode. Restrict it to people and request original-resolution masks.
2. Match person boxes by mutual best IoU of at least 0.50 with a margin greater than 0.10 in both directions. Keep geometry for unpaired people. All silhouettes can compete for a cue, even if they lack a detector match.
3. For an accepted link, take the fraction of pixels in the equipment box covered by the matched person. Round the box outward. Require at least 50% coverage and a lead above 15 percentage points over the next silhouette. These are experimental thresholds. A helmet protruding above a silhouette can lose support.
4. Retain the decision if another accepted cue of the same class survives. Otherwise withhold the disputed evidence and return inconclusive. Two-dimensional masks cannot reliably establish depth order.

The validation set has no verified person masks. Evaluate evidence ownership and PPE decisions instead of claiming mask accuracy. Keep the prior 256 assessments and 204 matched cue denominator. A separate local review file updates item states only. Use a CSV header of `row,person,item,expected` with original reference indices. The reviewed subset was selected for error analysis. It is part of the larger sample and cannot measure independent generalization.

## Replay the local comparison

Use the [calibration](calibration.md) capture, original ownership ledger and summary, three benchmark captures, packed masks and private review file. The report verifies detector equality, source hashes and mask replays. It also checks that both earlier policies reproduce the original results. The viewer, rendered silhouettes, scores, raw boxes, labels and media remain local.

~~~powershell
.\.venv\Scripts\python.exe -m scripts.segmentation_report datasets/construction-ppe/ppe-v1 runs/calibration-01 runs/ownership-01 runs/segmentation-02
Start-Process .\runs\segmentation-02\index.html
.\.venv\Scripts\python.exe -m pytest -q -W error
~~~

## Fresh GPU run

Use a fresh directory and the same reviewed CSV. The tuned checkpoint and validation data follow the [pose setup](pose.md). Verify the [official asset](https://github.com/ultralytics/assets/releases/tag/v8.4.0) before loading it. Each container has network access disabled and only sees validation media, the manifest, checkpoints and an output folder. No test images are mounted.

~~~powershell
$seg="weights/yolo26s-seg.pt"
if(!(Test-Path $seg)){
    curl.exe -sSL --fail --proto "=https" --proto-redir "=https" --remove-on-error -o $seg https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s-seg.pt
    if($LASTEXITCODE){throw "Download failed"}
}
if((Get-FileHash $seg).Hash -ne "3da1d83e31caec96f9300eb4064f4f62882c133c7c264d63dfe61a7c197837a4"){throw "Wrong checkpoint"}
docker build --target sliced -q -t safetyvision:segment .
if($LASTEXITCODE){throw "Build failed"}
New-Item -ItemType Directory runs/segmentation-03 -ErrorAction Stop | Out-Null
Copy-Item -LiteralPath runs/segmentation-02/review.csv -Destination runs/segmentation-03
$ErrorActionPreference="Stop"
$root=(Resolve-Path datasets/construction-ppe/ppe-v1).Path
$weights=(Resolve-Path runs/tuning-02/pair/yolo26s/fit/weights/best.pt).Path
$seg=(Resolve-Path weights/yolo26s-seg.pt).Path
$out=(Resolve-Path runs/segmentation-03).Path
$mounts=@()
foreach ($item in @("manifest.jsonl","images/val")) {
    $mounts+=@("--mount","type=bind,source=$root/$item,target=/ppe/$item,readonly")
}
$mounts+=@("--mount","type=bind,source=$weights,target=/model/best.pt,readonly","--mount","type=bind,source=$seg,target=/model/yolo26s-seg.pt,readonly","--mount","type=bind,source=$out,target=/results")
foreach ($mode in @("segment","guarded","geometry")) {
    $extra=@()
    if($mode -eq "segment"){$extra=@("--segment","/model/yolo26s-seg.pt","--masks","/results/masks")}
    docker run --rm --network none --gpus all @mounts safetyvision:segment python -u -m scripts.segmentation_benchmark /ppe /model/best.pt "/results/$mode.json" $mode @extra
    if($LASTEXITCODE){throw "Benchmark failed"}
}
.\.venv\Scripts\python.exe -m scripts.segmentation_report datasets/construction-ppe/ppe-v1 runs/calibration-01 runs/ownership-01 runs/segmentation-03
~~~

Ten warmups precede three rounds of 204 synchronized samples per mode. Measurements include JPEG decode, inference, transfer to CPU, association and visibility checks. The timer excludes filesystem I/O, saving packed masks, model startup, rendering and camera queues. VRAM is peak PyTorch allocation after warmup, excluding unrelated applications. Throughput here is sequential and does not predict the number of live cameras.

## Paired results

One complete run on an RTX 3060 used masks first, guarded geometry second and original geometry last. An interrupted earlier attempt was excluded. Expect variation between runs, particularly for the two geometry modes.

| Metric | Original | Guarded | Masks |
| --- | ---: | ---: | ---: |
| Median ms | 37.92 | 35.85 | 79.81 |
| p95 ms | 57.42 | 57.01 | 117.35 |
| Images per second | 24.58 | 25.58 | 11.94 |
| Peak allocated MiB | 203.5 | 203.5 | 332.9 |
| Peak reserved MiB | 306 | 306 | 442 |
| Links to another matched person / 204 | 5 | 1 | 1 |
| Links to an unmatched person box / 204 | 3 | 2 | 2 |
| Aligned links / 204 | 157 | 149 | 154 |
| Withheld links / 204 | 39 | 52 | 47 |
| Correct decisive states / 256 | 160 | 152 | 156 |
| Inconclusive outputs / 256 | 55 | 63 | 59 |
| Possible absences recovered / 26 | 22 | 21 | 21 |
| Agreement before review / 256 | 172 | 164 | 168 |
| Agreement after review / 256 | 173 | 165 | 169 |
| Agreement on reviewed items / 15 | 6 | 3 | 5 |

Of 722 detected people, 679 paired uniquely with one of 725 masks. Screening withheld 23 links across 21 assessments. Sixteen states changed to inconclusive. In the overlap stratum (52 people, 78 matched cues) masks preserved 49 aligned links versus 49 for original and 41 for guarded geometry. The three methods linked 5, 1 and 1 cues respectively to another matched person. That stratum is defined by reference annotations, so its results do not establish the benefit of an automatic routing rule.

Eight of the 15 jointly reviewed items lacked a paired person detection. An unmatched person may reflect localization or a missed detection. All three methods retained one possible-absence alert on an inconclusive head. Treat the review as provisional and keep the control unchanged. Test selective use on predicted overlap and multiple competing cues with fresh scenes before considering adoption. No camera capacity or compliance claims follow from this experiment.
