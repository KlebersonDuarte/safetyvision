# Internal model acceptance · 2026-12-29

**Fail.** YOLO26s PPE met 16 of 17 [pre-registered criteria](acceptance-protocol.md). It flagged 26 of 39 visible clothing absences in the prediction-blind review (66.67%). Reaching 70% required at least 28. The model, thresholds and association rules remain unchanged. Keep human review and the inconclusive state. This experiment does not support automatic enforcement.

## Evidence boundary

- Protocol commit `e3039f3` preceded holdout evaluation. Application commit `4de384a`. All 105 JPEGs and 633 labels passed the [pinned manifest](dataset.md) checks. No group or exact image hash crossed a split. The five groups contained 29, 28, 28, 16 and 4 images. These observations are clustered. Unknown real versus generated provenance prevents separate source-type estimates and external validation claims.
- Frozen PyTorch FP32 on RTX 3060, CUDA 13, PyTorch 2.14.1+cu130, Ultralytics 8.4.251, 960 px, batch one. Full images, no augmentation or slicing. The application and detector retained exactly the same boxes at 0.25 on all 315 model-image pairs. AP uses the separate ranked list from 0.001. Values below are rounded for display only.
- The 40-image subsample covers all five groups, 82 reference people and 164 assessments. Codex recorded helmet and torso judgments on person crops before viewing cue assignments or predictions. The states were locked before linking reference cues by location. No second human review. Results are provisional. A non-detection cannot establish absence.

## Detection on all 105 images

| Model | Scope | TP | FP | FN | Precision | Recall | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| yolo26s-ppe | All five | 541 | 59 | 92 | 90.17% | 85.47% | 86.94% | 63.95% |
| yolo26n-ppe | All five | 514 | 84 | 119 | 85.95% | 81.20% | 83.03% | 60.48% |
| yolo26n-coco | Person only | 193 | 4 | 22 | 97.97% | 89.77% | 95.50% | 76.79% |

| Model | Class | References | TP | FP | FN | Precision | Recall | AP50 | AP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| yolo26s-ppe | person | 215 | 200 | 7 | 15 | 96.62% | 93.02% | 95.57% | 81.27% |
| yolo26s-ppe | helmet | 87 | 82 | 10 | 5 | 89.13% | 94.25% | 94.68% | 83.49% |
| yolo26s-ppe | vest | 104 | 97 | 11 | 7 | 89.81% | 93.27% | 92.77% | 80.95% |
| yolo26s-ppe | no_helmet | 122 | 81 | 21 | 41 | 79.41% | 66.39% | 69.78% | 35.57% |
| yolo26s-ppe | no_vest | 105 | 81 | 10 | 24 | 89.01% | 77.14% | 81.89% | 38.46% |
| yolo26n-ppe | person | 215 | 196 | 25 | 19 | 88.69% | 91.16% | 94.02% | 78.73% |
| yolo26n-ppe | helmet | 87 | 81 | 10 | 6 | 89.01% | 93.10% | 94.03% | 82.61% |
| yolo26n-ppe | vest | 104 | 93 | 13 | 11 | 87.74% | 89.42% | 91.97% | 76.51% |
| yolo26n-ppe | no_helmet | 122 | 68 | 23 | 54 | 74.73% | 55.74% | 58.86% | 30.16% |
| yolo26n-ppe | no_vest | 105 | 76 | 13 | 29 | 85.39% | 72.38% | 76.27% | 34.39% |
| yolo26n-coco | person | 215 | 193 | 4 | 22 | 97.97% | 89.77% | 95.50% | 76.79% |

The primary model matched 541 boxes, with 59 extras and 92 misses. Of 122 uncovered-head references, eight were paired with helmet predictions and 33 had no match. Four of 105 no_vest references were paired with vest predictions and 20 had no match. Recall was 50/86 (58.14%) for small objects and 491/547 (89.76%) for larger ones. The source and numbered filename families had 266/340 and 275/293 matches respectively. Filename families do not establish provenance.

## Person-level review

| Model | Item | Flagged / absent | Recall | Correct / evaluable flags | False / equipped | Flags on unclear | Flags on unmatched |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| yolo26s-ppe | helmet | 22/28 | 78.57% | 22/22 | 0/38 | 2 | 0 |
| yolo26s-ppe | high visibility clothing | 26/39 | 66.67% | 26/26 | 0/39 | 0 | 1 |
| yolo26n-ppe | helmet | 20/28 | 71.43% | 20/20 | 0/38 | 4 | 1 |
| yolo26n-ppe | high visibility clothing | 28/39 | 71.79% | 28/28 | 0/39 | 0 | 0 |

The 215 person annotations yielded 200 matches, 15 misses and seven extra people with the primary detector. On the review subset it missed four people and produced two unmatched people. Visible absence recall includes missed people. Flag precision only includes flags on matched, evaluable people. The two helmet flags on uncertain references and the one clothing flag on an unmatched person remain outside that denominator. Zero observed false flags in these small equipped samples does not establish a zero false-alarm rate.

- **Helmet.** Six missed absences included three low-visibility cases, two ambiguous owners and one missed person. Reference cue links across 82 people comprised 55 aligned, 13 withheld, 12 missed cues, one absent reference and one assignment to another matched person when the reference owner was missed.
- **High-visibility clothing.** Thirteen missed absences included four conflicting signals, two ambiguous owners, one low-visibility case, two with no qualifying evidence, two classified as equipped and two missed people. Eight of the 13 came from two images. Reference cue links comprised 64 aligned, 11 withheld, five missed cues and two absent references. Alignment concerns ownership and can coexist with a class error.
- **Abstentions.** Across all images, helmet had 23 inconclusive and 18 not detected assessments. Clothing had 22 and 15 respectively. That is 78/414 unresolved (18.84%). The tuned nano's 28/39 clothing result is descriptive only. Selecting it because of this observation would reuse the test set.

## Decision record

| Criterion | Observed | Target | Result |
| --- | ---: | ---: | ---: |
| map50 95 | 63.95% | >= 50.00% | Pass |
| precision | 90.17% | >= 85.00% | Pass |
| recall | 85.47% | >= 75.00% | Pass |
| person recall | 93.02% | >= 90.00% | Pass |
| helmet recall | 94.25% | >= 75.00% | Pass |
| vest recall | 93.27% | >= 80.00% | Pass |
| no helmet recall | 66.39% | >= 45.00% | Pass |
| no vest recall | 77.14% | >= 40.00% | Pass |
| unresolved | 18.84% | <= 35.00% | Pass |
| helmet flag recall | 78.57% | >= 70.00% | Pass |
| helmet flag precision | 100.00% | >= 80.00% | Pass |
| helmet false per 100 | 0.00 | <= 5.00 | Pass |
| high visibility clothing flag recall | 66.67% | >= 70.00% | Fail |
| high visibility clothing flag precision | 100.00% | >= 80.00% | Pass |
| high visibility clothing false per 100 | 0.00 | <= 5.00 | Pass |
| p95 ms | 80.22 | <= 125.00 | Pass |
| fps | 15.78 | >= 10.00 | Pass |

## Performance

| Model | Stage | p50 ms | p95 ms | FPS | RSS MiB | CUDA MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| yolo26s-ppe | detector | 41.26 | 50.88 | 23.90 | 1465.36 | 141.51 |
| yolo26s-ppe | application | 61.69 | 80.22 | 15.78 | 1447.40 | 141.51 |
| yolo26n-ppe | detector | 42.55 | 49.68 | 23.35 | 1427.36 | 83.09 |
| yolo26n-ppe | application | 61.72 | 81.02 | 15.73 | 1415.88 | 83.09 |
| yolo26n-coco | detector | 36.09 | 48.72 | 26.68 | 1496.04 | 81.81 |
| yolo26n-coco | application | 53.60 | 71.93 | 18.00 | 1477.46 | 81.81 |

Ten warm-ups per phase, then the same 105 images once per phase. Synchronized detector timing excludes file reads and JPEG decode. Application timing includes decode, review and result construction, excluding disk, HTTP and rendering. RSS is sampled after each timed image. CUDA memory is peak allocated PyTorch tensor memory. Both stages share a process per model, so resident memory also includes previous allocations. Do not infer live capacity or a reliable speed ranking from these single runs.

## Recheck the frozen record

Use the original local manifest, read-only test files, prediction-blind ledger and three pinned captures. The report verifies their hashes and rebuilds the metrics and local HTML from the recorded predictions and AP summaries. A separate offline Docker replay recomputed AP from all three ranked outputs. A separate fixed-point check reproduced the detection counts and both primary flag recalls. No model rerun is needed. A fresh clone intentionally contains no test data, weights, review ledger or outputs.

```powershell
.\.venv\Scripts\python.exe -m pytest -q -W error tests/test_holdout.py
.\.venv\Scripts\python.exe -m scripts.holdout_report runs/holdout-01
Start-Process -FilePath (Resolve-Path runs/holdout-01/index.html).Path
```

The command prints the **model verdict**. A successful script execution can report Fail. The separate offline report supports switching models and inspecting the frozen decision. The inference dashboard continues to use its original defaults.

The initial collection used [holdout_capture.py](../scripts/holdout_capture.py) in three offline Linux containers with CUDA, four compute threads, TF32 disabled, read-only model files and read-only manifest, images/test and labels/test. Each used a separate process, the locked ledger and a new output location. The hashes in the report identify these exact captures including timings. Preserve them. Use fresh, independently collected scenes to evaluate any revised model or policy.
