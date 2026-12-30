# Reserved CHVG clothing check

**Failed recall.** Precision and the false-alert rate met their thresholds. Keep the application unchanged. [Frozen protocol](clothing-check-protocol.md) at 40712d1, private reference digests pinned at d34b734. No new training. The [earlier internal decision](holdout.md) stands.

The next 64 images in the CHVG order contained 163 annotated people. The locked visual readings were 60 visibly equipped, 64 possible absences and 39 uncertain. These are provisional Codex readings made before inference. No second independent human annotation. These images come from the same source as the development study. Site independence and pretraining exposure remain unknown. The cumulative screen for all 208 selected images considered 217 candidates and excluded four ineligible, two prior-corpus matches and three within-selection matches. The earlier 144 images were skipped in full.

| System | Person TP / FP / FN | Garments found of 60 | Flags of 64 | Flag recall | Evaluable precision | False | Unclear flags | Unmatched flags | False presence |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Control | 85 / 14 / 78 | 26 | 24 | 37.50% | 92.31% | 2 | 0 | 1 | 5 |
| Split | 154 / 13 / 9 | 37 | 24 | 37.50% | 92.31% | 2 | 0 | 0 | 6 |
| Candidate | 154 / 13 / 9 | 39 | 24 | 37.50% | 92.31% | 2 | 0 | 0 | 7 |

Control uses the current tuned YOLO26s. Split takes people from the generalist and equipment from the same tuned predictions. Candidate adds the frozen advisory rule. Unclear and unmatched flags stay outside evaluable precision. False presence counts possible absences classified as equipped. Candidate false flags per 100 equipped people were 3.33. At least 45 correct flags were required to reach 70% recall.

Candidate misses by reason were no qualifying evidence 30, worn in region 6, ambiguous owner 2, advisory 1, conflicting evidence 1. The crop pass covered 96 regions across 47 images. New garment suggestions by provisional reference were detected 2, potentially_missing 1. Two suggestions correctly located clothing and one incorrectly indicated presence on a provisional absence. The predeclared descriptive suggestion check failed. Split and candidate preserve identical flags by design. No intervention decisions are supported. Treat all 64 images as consumed.

## Local replay

From the repository root with the verified private artifacts, run the scorer and tests. The sample script requires the CHVG archive, previous selections and history listed in the [person comparison](person-detectors.md). Each reading string follows reference person order, using P, N or ?. No private data are distributed.

```powershell
.\.venv\Scripts\python.exe -m scripts.clothing_score runs/clothing-01
.\.venv\Scripts\python.exe -m pytest -q -W error
```

For a repeat with the same local inputs, use a fresh folder, copy the original readings and run the following commands. The original capture used the previous verified Docker runtime with the two new modules mounted read-only. None of the reference files were mounted. The report checks the archived capture digest, so independently verify any different runtime or output before repinning. A repeat cannot count as another independent evaluation.

```powershell
.\.venv\Scripts\python.exe -m scripts.clothing_sample runs/clothing-repeat
if ($LASTEXITCODE) {exit 1}
Copy-Item runs/clothing-01/readings.json runs/clothing-repeat/readings.json
New-Item -ItemType Directory runs/clothing-repeat/output -ErrorAction Stop
$ErrorActionPreference='Stop'
$source=(Resolve-Path runs/clothing-repeat).Path
$general=(Resolve-Path weights/yolo26s.pt).Path
$weights=(Resolve-Path runs/tuning-02/pair/yolo26s/fit/weights/best.pt).Path
docker build --target runtime -q -t safetyvision:clothing .
if ($LASTEXITCODE) {exit 1}
docker run --rm --network none --gpus all --read-only --cap-drop ALL --security-opt no-new-privileges --tmpfs /tmp:rw,nosuid,nodev,size=768m `
 -v "${source}/images:/review/images:ro" -v "${source}/frames.json:/review/frames.json:ro" `
 -v "${general}:/app/weights/yolo26s.pt:ro" `
 -v "${weights}:/app/runs/tuning-02/pair/yolo26s/fit/weights/best.pt:ro" `
 -v "${source}/output:/output" safetyvision:clothing python -m scripts.clothing_capture /review /output/gpu.json
if ($LASTEXITCODE) {exit 1}
(Get-FileHash runs/clothing-repeat/output/gpu.json).Hash
```
