# Selective instance segmentation

Build on the [mask experiment](segmentation.md) without changing its default behavior. Only image pixels, detected boxes and scores influence routing. No reference labels, person identifiers, source filenames or review outcomes are available to the routing function.

## Routing and visibility

Run YOLO26s-seg once on the whole image if any of these conditions hold.

- Two detected people overlap by at least 15% of the smaller box.
- Multiple cues in one equipment family have centers inside the same candidate region.
- A persistent edge suggests obstruction of an explicit possible-absence cue.

In the recorded run, these conditions fired on 29, 34 and 4 images respectively, with overlap between triggers. The 48 routed images supplied 263 silhouettes and 243 unique person matches. The original control runs on every skipped frame.

For absence cues at least 16 pixels wide and tall, expand the crop by 25% on each side. Skip the edge check when context falls outside the image. Resample to 72 × 72 grayscale pixels. Compare opposite sides of nearly horizontal and vertical lines at nine slopes. Require a consistent intensity change of at least 32 along 70% of the cue and half of both extensions. Accept an edge in the central 60% or a peripheral edge that also crosses the other absence region of a common candidate person. Require at least 40% longitudinal overlap for each crossing.

A surviving possible absence affected by this signal becomes inconclusive. Other equipment stays independent. The check cannot create alerts, reverse conflicting evidence or prove that an object is in front of someone. Curved, diagonal or low-contrast obstructions can escape it. In the local viewer the yellow line is the candidate edge, mint is the person silhouette and violet marks withheld cues.

## Paired CUDA results

Each mode ran in its own offline Docker process on the same RTX 3060, in the order selective, original and full masks. The tuned YOLO26s detector at 960 and 25% confidence produced identical boxes and scores. All 48 selected mask arrays matched the full pass byte for byte. The original and full replays matched the previous experiment. Each mode had ten warmups and 612 synchronized measurements (three passes over 204 validation images, batch one, FP32). Measurements include decode, inference, transfers, routing where applicable and review. They exclude disk I/O, startup, saving masks, camera queues and rendering.

| Metric | Original | Full masks | Selective |
| --- | ---: | ---: | ---: |
| Images using segmentation | 0 | 204 | 48 |
| Median ms | 38.87 | 79.68 | 40.94 |
| p95 ms | 62.74 | 111.76 | 97.23 |
| Images per second | 23.60 | 11.90 | 18.84 |
| Peak PyTorch allocation MiB | 203.5 | 332.9 | 320.7 |
| Peak reserved MiB | 306 | 442 | 442 |
| Aligned / assigned links | 157/165 | 154/157 | 157/160 |
| Link precision | 95.15% | 98.09% | 98.13% |
| Assigned to another matched person | 5 | 1 | 1 |
| Assigned to an unmatched person box | 3 | 2 | 2 |
| Withheld / 204 matched cues | 39 | 47 | 44 |
| Agreement / 256 item judgments | 173 | 169 | 173 |
| Correct decisive states | 160 | 156 | 159 |
| Inconclusive outputs | 55 | 59 | 57 |
| Recovered possible absences / 26 | 22 | 21 | 22 |
| Alerts on unclear items / 31 | 1 | 1 | 0 |

Precision counts assigned cues with a matched reference and divides aligned links by all such assignments, counting unmatched recipients as errors. Withheld cues are excluded from this ratio. These are provisional decisions on the same 128-person challenge, including the prior six-scene review. This is separate from detector precision, mAP or compliance. The small difference between full and selective precision is not evidence of superiority.

The selective path skipped 156 frames. Its median was 37.94 ms on skipped frames and 87.77 ms on routed frames. Their respective p95 values were 59.93 and 124.00 ms. The second model stays resident, so fewer calls do not imply a proportional reduction in peak allocation. The scene mix determines throughput. No simultaneous camera load was measured.

## Obstruction audit

The mask screen rejected 12 links. The external-edge rule withheld four additional possible-absence decisions in the 1,444 full-frame item assessments. Nine states changed overall. Replaying the same routes with the edge veto disabled yielded 172/256 agreements and one alert on an unclear head. Enabling it gave 173/256 and zero such alerts. Only one of the four affected items had an existing joint judgment. A background structure also appears to have blocked a plausible alert in the visual audit. The rule was refined after inspecting validation examples, so it needs fresh independent evaluation.

Keep the original control. The selective path is a candidate for further evaluation, with results intended only for human review.

## Reproduce locally

Reuse the frozen [ownership ledger](ownership.md), review CSV, calibration capture and validation images. Keep all captures, masks and the report outside Git. To replay an existing local run use the following commands.

~~~powershell
.\.venv\Scripts\python.exe -m scripts.segmentation_report datasets/construction-ppe/ppe-v1 runs/calibration-01 runs/ownership-01 runs/selective-01 --routed
Start-Process .\runs\selective-01\index.html
.\.venv\Scripts\python.exe -m pytest -q -W error
~~~

For a fresh run, verify the checkpoints as described in [the full mask protocol](segmentation.md). The following commands require a new output directory.

~~~powershell
docker build --target sliced -q -t safetyvision:selective .
if($LASTEXITCODE){throw "Build failed"}
New-Item -ItemType Directory runs/selective-02 -ErrorAction Stop | Out-Null
Copy-Item -LiteralPath runs/segmentation-02/review.csv -Destination runs/selective-02
$ErrorActionPreference="Stop"
$root=(Resolve-Path datasets/construction-ppe/ppe-v1).Path
$weights=(Resolve-Path runs/tuning-02/pair/yolo26s/fit/weights/best.pt).Path
$seg=(Resolve-Path weights/yolo26s-seg.pt).Path
$out=(Resolve-Path runs/selective-02).Path
$mounts=@()
foreach ($item in @("manifest.jsonl","images/val")) {
    $mounts+=@("--mount","type=bind,source=$root/$item,target=/ppe/$item,readonly")
}
$mounts+=@("--mount","type=bind,source=$weights,target=/model/best.pt,readonly","--mount","type=bind,source=$seg,target=/model/yolo26s-seg.pt,readonly","--mount","type=bind,source=$out,target=/results")
foreach ($mode in @("selective","geometry","segment")) {
    $extra=@()
    if($mode -ne "geometry"){$extra=@("--segment","/model/yolo26s-seg.pt","--masks","/results/$mode-masks")}
    docker run --rm --network none --gpus all @mounts safetyvision:selective python -u -m scripts.segmentation_benchmark /ppe /model/best.pt "/results/$mode.json" $mode @extra
    if($LASTEXITCODE){throw "Benchmark failed"}
}
.\.venv\Scripts\python.exe -m scripts.segmentation_report datasets/construction-ppe/ppe-v1 runs/calibration-01 runs/ownership-01 runs/selective-02 --routed
~~~
