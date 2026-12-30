# Selective torso review

**Decision.** Keep the application unchanged. On CHVG, split detectors with an exploratory suggestion rule recovered three additional visible garments while keeping the original flags. Requiring confirmation lost 21 correct provisional flags. Neither experiment demonstrates a reliable false-alert reduction.

## Data

Use the [person comparison](person-detectors.md) development images and pinned detections. Tuned uses the PPE YOLO26s. Split uses COCO YOLO26s people and the same tuned equipment boxes. Person matching remains one-to-one at IoU ≥ 0.50. Never use reference boxes to select or locate a crop. Keep the 105 internal and 48 earlier external scenes out of selection.

- Construction-PPE has 204 validation images. Score clothing on the existing 128-person challenge in 73 images, with 103 equipped, 12 potential absences and 13 uncertain readings.
- [CHVG v1](https://figshare.com/articles/dataset/CHVG_Dataset/19625166/1), Md. Ferdous and Sk. Md. Masudul Ahsan, 2022, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Related paper](https://doi.org/10.7717/peerj-cs.999). Local crops and separate provisional readings only. Preserve the prior 61 readings in 24 images. Review 207 more reference people from the remaining 72 images with predictions and equipment labels hidden. The extra readings comprise 82 equipped, 79 potential absences and 46 uncertain cases. All 268 readings are provisional visual interpretations by Codex. The detector comparison had already used these images. This is development analysis without independent human validation.

## Second pass

Select only a possible absence with sufficient visibility or a missing cue with no disqualifying visibility signal. Existing ambiguous and inconclusive reviews stay unchanged. The [earlier ROI experiment](torso-review.md) targeted small people. Here, start with the predicted torso from 10% to 74% of the person height. Pad each side by 20% of the region dimension, clip to image bounds and batch the active crops for each frame at 640 px. Use the original YOLO26s PPE weights with [Ultralytics prediction](https://docs.ultralytics.com/modes/predict/), vest and no_vest only, score ≥ 0.25.

Return boxes to source coordinates. Require a center inside the target torso, no other eligible torso center match, at least 60% box coverage by the target region and sufficient visibility under the existing guarded screen. Treat disputed or low-quality evidence as uncertain. A crop cannot generate a new absence. This reuses the same detector, so agreement between passes is correlated.

| Rule | Treatment |
|---|---|
| Baseline | Keep the frozen per-person review. |
| Recover | When evidence was missing, accept a vest as the sole usable crop class with no ambiguity. If a vest contradicts an existing flag, defer the flag as inconclusive. |
| Confirm | Also defer a flag unless the crop gives only usable no_vest evidence. |
| Advisory | Exploratory follow-up. Only propose previously undetected clothing. Reject if any vest starts within one pixel of the crop top or has its center inside the predicted head region (top 32%). Leave all existing flags unchanged. |

The advisory screen followed a visual error where a yellow helmet triggered a vest box. It rejected that proposal while retaining the three recoveries. The screen was designed after seeing the outcomes and needs new data. It can reject valid clothing near a crop boundary. A helmet never proves garment status.

## CHVG results

| Detector | Rule | Clothing found / 105 | Correct flags / 104 | Flag recall | Flags on uncertain / 59 | Flags on unmatched | Inconclusive |
|---|---|---:|---:|---:|---:|---:|---:|
| Tuned | Baseline | 49 | 43 | 41.35% | 2 | 8 | 14 |
| Tuned | Recover | 49 | 42 | 40.38% | 2 | 8 | 15 |
| Tuned | Confirm | 49 | 25 | 24.04% | 2 | 4 | 32 |
| Tuned | Advisory | 49 | 43 | 41.35% | 2 | 8 | 14 |
| Split | Baseline | 61 | 48 | 46.15% | 3 | 2 | 30 |
| Split | Recover | 64 | 47 | 45.19% | 3 | 2 | 31 |
| Split | Confirm | 64 | 27 | 25.96% | 2 | 1 | 52 |
| Split | Advisory | 64 | 48 | 46.15% | 3 | 2 | 30 |

No arm flagged a visibly equipped person under the provisional readings. This leaves no observed false flags to reduce among those references. Uncertain and unmatched flags remain outside evaluable precision. The tuned detector missed 138 people and split missed 27. Those people stay in recall denominators. All rules incorrectly indicated clothing on three provisional absences for tuned and four for split. Recover and confirm also suggested clothing for one uncertain head-only view. Advisory avoided that proposal. The three additional split matches raise equipped-person recall from 58.10% to 60.95%.

### Sensitivity to disputed readings

A separate local review considered four selected potential absences equipped. Keeping all other decisions fixed yields 109 equipped, 100 potential absences and 59 uncertain. Split baseline and advisory have 47 correct and one false flag. Recover has 46 correct and one false flag. Confirm has 27 correct and zero false flags. This trades 20 correct flags for one disputed flag. The four cases were deliberately selected for investigation. Neither reading is independent ground truth. Preserve both records privately.

### Construction-PPE

Tuned recognized 78/103 equipped people and split recognized 85/103 for every rule. Both retained 11/12 correct flags with baseline, recover and advisory. Confirm reduced this to 9/12. No evaluable false flags, flags on uncertain references or unmatched flags were observed on these challenge frames. Neither arm increased correct clothing recognition here.

## Incremental cost

| Set | Detector | Frames with crops | Crops | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|
| Construction-PPE | Tuned | 79/204 | 123 | 28.08 | 47.99 |
| Construction-PPE | Split | 87/204 | 132 | 25.40 | 53.98 |
| CHVG | Tuned | 37/96 | 68 | 19.48 | 40.28 |
| CHVG | Split | 68/96 | 146 | 19.49 | 40.95 |

RTX 3060, PyTorch 2.14.1+cu130, Ultralytics 8.4.251, TF32 off. Five warm-ups per dataset, alternating arm order. Single synchronized timed pass from cropping through model output transfer on active frames. Exclude the original inference, decode, target selection, scoring, storage and UI. PyTorch peak allocation for the crop process was 408.37 MiB on Construction-PPE and 490.25 MiB on CHVG across both arms. These values include the crop model and depend on batch size. They do not measure end-to-end FPS or incremental memory in a live application.

## Reproduction

From the repository root, replay requires the original verified local files, including the ownership ledger, the two person captures in `runs/people-01` and the extra private readings and crop capture in `runs/torso-03`. The extra JSON contains one string per remaining CHVG image in sample order with P, N or ? per reference person. Keep source media, individual reviews and predictions outside Git.

```powershell
.\.venv\Scripts\python.exe -m scripts.torso_decisions runs/torso-03
.\.venv\Scripts\python.exe -m pytest -q -W error tests/test_torso_decisions.py
```

To repeat GPU capture, use an empty destination with the same extra readings. The scorer verifies the original digest including timings. Validate and pin any new capture separately. A repeat on these images remains a development experiment.

```powershell
New-Item -ItemType Directory runs/torso-repeat -ErrorAction Stop
Copy-Item runs/torso-03/more.json runs/torso-repeat/more.json
$ErrorActionPreference='Stop'
$source=(Resolve-Path runs/people-01).Path
$out=(Resolve-Path runs/torso-repeat).Path
$data=(Resolve-Path datasets/construction-ppe/ppe-v1).Path
$weights=(Resolve-Path runs/tuning-02/pair/yolo26s/fit/weights/best.pt).Path
docker build --target runtime -q -t safetyvision:torsos .
if ($LASTEXITCODE) {exit 1}
docker run --rm --network none --gpus all --read-only --cap-drop ALL --security-opt no-new-privileges --tmpfs /tmp:rw,nosuid,nodev,size=768m `
 -v "${data}/images/val:/app/datasets/construction-ppe/ppe-v1/images/val:ro" `
 -v "${data}/manifest.jsonl:/app/datasets/construction-ppe/ppe-v1/manifest.jsonl:ro" `
 -v "${weights}:/app/runs/tuning-02/pair/yolo26s/fit/weights/best.pt:ro" `
 -v "${source}:/app/runs/people-01:ro" -v "${out}:/review" `
 safetyvision:torsos python -m scripts.torso_crops /review
if ($LASTEXITCODE) {exit 1}
(Get-FileHash runs/torso-repeat/crops.json).Hash
```
