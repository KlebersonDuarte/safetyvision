# General and specialized person detectors

This development experiment compares the original [YOLO26s](https://docs.ultralytics.com/models/yolo26/) COCO detector with the same-size fine-tuned PPE model. The runtime, model catalog, thresholds and user-facing behavior are unchanged.

## Why compare them?

The prior [CHVG check](external-results.md) missed 34 of 45 provisional clothing absences. The person box was unmatched in 27 of those misses. Replaying that frozen capture produced 85 unmatched people in 39 scenes. Only 12 of the 85 boxes were shorter than 100 pixels. Visual inspection also found large cropped portraits, dark scenes, groups, unusual viewpoints and merged boxes. In one case the best IoU was about 0.49, just below the 0.50 rule. The visual review is descriptive and cannot establish causality. We did not run new detectors on the consumed sample.

## Configurations

| System | Person boxes | Equipment and per-person review |
|---|---|---|
| Fine-tuned | YOLO26s PPE | Same network, current geometry |
| General only | YOLO26s COCO, person class only | Unavailable |
| Split | YOLO26s COCO | Separate YOLO26s PPE pass, discarding its person boxes |
| Supplement | Preserve tuned people, then add non-overlapping COCO candidates | Same PPE cues and geometry as split |

Supplement visits generalist detections in descending score order. It rejects a candidate if IoU with any retained person is at least 0.50 or either box covers at least 80% of the other. This is a conservative duplicate screen that can suppress genuinely different people in crowds. It does not recalibrate scores. Both dual systems use two resident networks and sequential inference over the same full image. Neither uses a separately retrained equipment-only head.

## Data and measurement

- Construction-PPE validation has 204 images and 748 people. Review both equipment types on the previously used 128-person ownership challenge. Keep the 105 internal test images out of inference.
- [CHVG v1](https://figshare.com/articles/dataset/CHVG_Dataset/19625166/1), Md. Ferdous and Sk. Md. Masudul Ahsan, 2022, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [authors' paper](https://doi.org/10.7717/peerj-cs.999). Continue the previous deterministic ordering and duplicate screening. Require the exact 48-image prefix, then skip it. The 96 additional images contain 268 person references. Of 151 candidates screened across both cohorts, three were ineligible, two matched the prior corpus and two matched an earlier selection. This extension is development data. Perceptual screening cannot rule out related sites, crops, incomplete labels or pretraining exposure. Keep overlays, labels and media private.
- Before inference, review all 61 person boxes in the first 24 additional images with equipment labels and predictions hidden. Provisional clothing references comprise 23 visibly equipped people, 25 possible absences and 13 uncertain cases. Missing annotations alone never define an absence. No CHVG helmet or ownership reference was inferred. Person-level CHVG alert estimates need human adjudication.
- Score ≥ 0.25, one-to-one descending IoU ≥ 0.50, 960 px. Precision = TP / (TP + FP). Recall = TP / (TP + FN). Unmatched reference people remain in the absence denominator. Flag precision only includes evaluable matched people. Report flags on uncertain and unmatched people separately.
- PyTorch CUDA on RTX 3060 with PyTorch 2.14.1+cu130 and Ultralytics 8.4.251, one offline container per system with four PyTorch CPU threads and one OpenCV thread, TF32 disabled, batch one. Ten warm-ups per cohort, then a synchronized pass on every image. Detector timing includes color/layout conversion, model calls, transfer of boxes and merging. Pipeline timing adds JPEG decode, person review where supported and construction of the local record. Exclude file reads, HTTP, drawing and encoding. FPS is reciprocal mean latency. The [peak allocation](https://docs.pytorch.org/docs/stable/generated/torch.cuda.max_memory_allocated.html) includes live model tensors and excludes other applications, driver overhead and unused cached memory. These single-run wall times do not measure concurrent camera capacity.
- Also time the four configurations in the same process on 24 evenly spaced frames per dataset. Preload JPEG bytes, warm each configuration on three frames and rotate order every frame. Each configuration occupies each position six times. Compare every output box against the corresponding isolated capture. Use the isolated processes for peak allocation since the paired process holds both networks. Machine load varied and the small timing sample makes p95 especially sensitive to stalls.

## Visual findings

In the prior CHVG sample, 31 unmatched people were in frames without any person prediction, 19 had no overlap with any predicted person, 31 had some overlap below threshold and four lost a competing one-to-one match. These counts refer to people rather than frames.

The new galleries use identical crops across configurations. Orange marks one reference and cyan marks all predicted people. The best overlap in a crop can differ from the one-to-one match.

- CHVG 51, 53 and 61 show a dimly lit person, a cropped worker at a machine and a worker high on a wall. General recovered all three. CHVG 58 shows the reverse. General covered only part of the person (IoU 0.484). Tuned and supplement reached 0.804.
- Construction-PPE 36 shows a partially obscured forklift operator recovered by both dual systems. In row 13, the supplement rule suppressed a useful candidate within a group (best IoU 0.337 vs 0.881 with split).

## Person detection

| Set | System | TP | FP | FN | Precision | Recall | Gained | Lost |
|---|---|---|---|---|---|---|---|---|
| PPE | Tuned | 697 | 25 | 51 | 96.54% | 93.18% | 0 | 0 |
| PPE | General | 706 | 24 | 42 | 96.71% | 94.39% | 22 | 13 |
| PPE | Split | 706 | 24 | 42 | 96.71% | 94.39% | 22 | 13 |
| PPE | Supplement | 712 | 41 | 36 | 94.56% | 95.19% | 15 | 0 |
| CHVG | Tuned | 130 | 28 | 138 | 82.28% | 48.51% | 0 | 0 |
| CHVG | General | 241 | 30 | 27 | 88.93% | 89.93% | 112 | 1 |
| CHVG | Split | 241 | 30 | 27 | 88.93% | 89.93% | 112 | 1 |
| CHVG | Supplement | 203 | 48 | 65 | 80.88% | 75.75% | 73 | 0 |

PPE denotes the Construction-PPE validation set. Gains and losses refer to individual reference people relative to tuned. General and split share identical person predictions.

## Misses and difficult subsets

| Set | System | Empty frame | No overlap | Low IoU | Competition | Edge hits | Short hits |
|---|---|---|---|---|---|---|---|
| PPE | Tuned | 0 | 32 | 19 | 0 | 60 / 64 | 158 / 196 |
| PPE | General | 0 | 32 | 10 | 0 | 63 / 64 | 158 / 196 |
| PPE | Split | 0 | 32 | 10 | 0 | 63 / 64 | 158 / 196 |
| PPE | Supplement | 0 | 20 | 16 | 0 | 64 / 64 | 168 / 196 |
| CHVG | Tuned | 51 | 26 | 59 | 2 | 14 / 32 | 3 / 6 |
| CHVG | General | 5 | 3 | 18 | 1 | 31 / 32 | 4 / 6 |
| CHVG | Split | 5 | 3 | 18 | 1 | 31 / 32 | 4 / 6 |
| CHVG | Supplement | 5 | 3 | 55 | 2 | 28 / 32 | 4 / 6 |

The first four numeric columns partition missed people. Edge means within 0.2% of any image boundary. Short means below 100 px. These two subsets can overlap.

## Runtime on one RTX 3060

| Set | System | Rotating pipeline | Isolated pipeline | Isolated detector | Peak MiB |
|---|---|---|---|---|---|
| PPE | Tuned | 12.39 / 69.6 / 116.3 | 9.81 / 72.9 / 236.2 | 12.92 / 54.0 / 195.3 | 164.45 |
| PPE | General | 15.02 / 64.9 / 97.0 | 6.18 / 132.9 / 338.1 | 7.36 / 111.8 / 289.1 | 164.56 |
| PPE | Split | 8.77 / 102.5 / 191.5 | 5.34 / 137.4 / 395.2 | 6.18 / 108.7 / 364.1 | 200.93 |
| PPE | Supplement | 9.79 / 88.1 / 140.7 | 8.88 / 90.0 / 210.0 | 10.95 / 71.9 / 181.4 | 200.93 |
| CHVG | Tuned | 26.28 / 36.5 / 50.8 | 14.23 / 55.6 / 160.0 | 15.18 / 50.0 / 156.1 | 164.53 |
| CHVG | General | 32.37 / 29.7 / 43.2 | 13.50 / 52.7 / 137.7 | 14.08 / 49.4 / 132.8 | 164.64 |
| CHVG | Split | 15.00 / 61.6 / 104.7 | 15.47 / 60.8 / 87.6 | 16.32 / 57.1 / 84.9 | 201.01 |
| CHVG | Supplement | 15.00 / 63.7 / 85.1 | 14.77 / 60.4 / 99.3 | 15.52 / 57.1 / 96.2 | 201.01 |

Each timing cell shows **FPS / p50 ms / p95 ms**. Prefer the rotating measurements for relative speed. Separate runs encountered variable system load. General skips equipment assessment. Neither timing includes file reads.

## Possible absence flags

| Set | System | Item | Found | Precision | Recall | False | Unclear | Unmatched | Decisive hits |
|---|---|---|---|---|---|---|---|---|---|
| PPE | Tuned | Helmet | 11 / 14 | 100.0% | 78.6% | 0 | 1 | 0 | 70 |
| PPE | Tuned | Clothing | 11 / 12 | 100.0% | 91.7% | 0 | 0 | 0 | 89 |
| PPE | Split | Helmet | 12 / 14 | 100.0% | 85.7% | 0 | 1 | 0 | 79 |
| PPE | Split | Clothing | 11 / 12 | 100.0% | 91.7% | 0 | 0 | 0 | 96 |
| PPE | Supplement | Helmet | 11 / 14 | 100.0% | 78.6% | 0 | 1 | 0 | 70 |
| PPE | Supplement | Clothing | 11 / 12 | 100.0% | 91.7% | 0 | 0 | 0 | 89 |
| CHVG | Tuned | Clothing | 15 / 25 | 100.0% | 60.0% | 0 | 1 | 0 | 28 |
| CHVG | Split | Clothing | 14 / 25 | 100.0% | 56.0% | 0 | 1 | 1 | 29 |
| CHVG | Supplement | Clothing | 16 / 25 | 100.0% | 64.0% | 0 | 1 | 0 | 30 |

False counts flags on visibly equipped people. Unclear and unmatched count additional flags outside evaluable precision. Decisive hits count correct equipment-present and possible-absence states. The 128-person PPE subset has 95 equipped, 14 potential absences and 19 unclear helmet references, plus 103 equipped, 12 potential absences and 13 unclear clothing references. CHVG clothing readings are provisional. A low-confidence or missing cue alone cannot trigger an absence.

## Ownership on the construction challenge

| System | Item | Aligned | Wrong person | Unmatched recipient | Withheld | Cue missed | No reference |
|---|---|---|---|---|---|---|---|
| Tuned | Helmet | 69 | 2 | 2 | 26 | 9 | 20 |
| Tuned | Clothing | 88 | 3 | 1 | 13 | 10 | 13 |
| Split | Helmet | 79 | 0 | 0 | 20 | 9 | 20 |
| Split | Clothing | 95 | 1 | 0 | 9 | 10 | 13 |
| Supplement | Helmet | 69 | 2 | 2 | 26 | 9 | 20 |
| Supplement | Clothing | 88 | 3 | 1 | 13 | 10 | 13 |

The three equipment-capable configurations emitted identical equipment boxes. Micro precision was 89.25% and recall 77.06% across four equipment classes (1,129 TP, 136 FP and 336 FN). Different person boxes changed who received those cues.

## Decision

Keep the current model and policy in the application. Split is the strongest person-localization candidate on CHVG. It recovered 112 reference people and lost one. In the construction challenge it reduced wrong-person assignments from five to one and increased correctly linked cues from 157 to 174. It also reduced provisional CHVG clothing recall from 15/25 to 14/25. Supplement kept all previous person matches on both datasets but produced more false positives and improved CHVG clothing recall by only one case. Neither dual approach establishes better alert quality. At 15 FPS on the rotating CHVG sample, both also cost throughput relative to tuned at 26.28 FPS.

In CHVG 53, split recovered the person but lacked qualifying clothing evidence. In 58, the new person box missed the match threshold. In 60, a different person box made the same clothing evidence spatially uncertain. In 61, a newly matched person received a valid provisional flag. Review these cases with a human before changing any labels. The provisional reference reflects visible clothing only. It cannot establish a job requirement or a safety violation.

Next, study torso visibility and positive versus negative clothing cues on development data. Test any frozen candidate on a new independent sample before considering a change. Keep the 105 internal and 48 prior external images out of selection.

## Local reproduction

The [external protocol](external-results.md) describes the source archive and initial sample. Replaying the study also requires local verified Construction-PPE data, the ownership ledger, the two weight files and the original private run artifacts. Keep those outside Git. Run at the repository root in PowerShell. To validate the archived results and regenerate the galleries, use the first command below.

```powershell
.\.venv\Scripts\python.exe -m scripts.people_report runs/people-01
.\.venv\Scripts\python.exe -m pytest -q -W error tests/test_people.py
```

To repeat capture in a fresh directory, keep the original blind reference fixed. The preparation step requires the verified sample, prediction cache and corpus fingerprints in `runs/external-01`. Inspect the blind sheets before loading any predictions. The Docker runtime needs CUDA access.

```powershell
.\.venv\Scripts\python.exe -m scripts.people_sample runs/people-reproduction
if ($LASTEXITCODE) { exit 1 }
Copy-Item runs/people-01/blind.json runs/people-reproduction/blind.json
$ErrorActionPreference="Stop"
$folder=(Resolve-Path runs/people-reproduction).Path
$data=(Resolve-Path datasets/construction-ppe/ppe-v1).Path
$tuned=(Resolve-Path runs/tuning-02/pair/yolo26s/fit/weights/best.pt).Path
$general=(Resolve-Path weights/yolo26s.pt).Path
docker build --target runtime -q -t safetyvision:people .
if($LASTEXITCODE){exit 1}
foreach($mode in 'tuned','general','split','supplement','paired'){
docker run --rm --network none --gpus all --read-only --cap-drop ALL --security-opt no-new-privileges --tmpfs /tmp:rw,nosuid,nodev,size=768m `
  -v "${data}/images/val:/app/datasets/construction-ppe/ppe-v1/images/val:ro" `
  -v "${data}/manifest.jsonl:/app/datasets/construction-ppe/ppe-v1/manifest.jsonl:ro" `
  -v "${tuned}:/app/runs/tuning-02/pair/yolo26s/fit/weights/best.pt:ro" `
  -v "${general}:/app/weights/yolo26s.pt:ro" `
  -v "${folder}:/review" `
  safetyvision:people python -m scripts.people_benchmark /review $mode
if($LASTEXITCODE){exit 1}
(Get-FileHash "runs/people-reproduction/$mode.json").Hash
}
```

Timings change between runs. The report verifies all five original SHA-256 digests before scoring. Review and pin new capture digests in a separate experiment before evaluating a repeat. Reusing these frames cannot create another independent test.
