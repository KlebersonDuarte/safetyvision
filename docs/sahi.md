# SAHI validation

Use the frozen [pilot](pilot.md) and [Construction-PPE split](dataset.md). This experiment tests whether overlapping crops recover small references without retraining. See the [SAHI paper](https://arxiv.org/abs/2202.06934), [library](https://github.com/obss/sahi) and [Ultralytics integration](https://docs.ultralytics.com/guides/sahi-tiled-inference/).

## Inspect a local run

Run from the repository root in PowerShell with the existing lightweight environment. Rebuilding from the four JSON files verifies the checkpoint and manifest identifiers, the AP capture digest, validation labels and source images. It replaces the derived summary, charts and viewer.

```powershell
.\.venv\Scripts\python.exe -m scripts.sliced_report datasets/construction-ppe/ppe-v1 runs/pilot-01/sahi
Start-Process .\runs\pilot-01\sahi\index.html
```

Select **Gained with SAHI**, filter by **no_helmet** and check **Below 8 px at 640**. Toggle **Show tile boundaries** to see overlapping windows in amber on the original frame. Zoom back in for the label and matched predictions. Switch to **Lost with SAHI** and clear the filters to review regressions. Each case represents a reference. The viewer omits unpaired predictions, which still count in precision.

## Reproduce on Linux Docker with CUDA

Use a fresh output directory. Only the optional sliced image installs SAHI. The build requires package access. Inference and evaluation run offline as a non-root user with read-only validation inputs and pilot checkpoint. Keep test data unmounted. Use only trusted local artifacts.

```powershell
docker build --target sliced -q -t safetyvision:sahi .
if ($LASTEXITCODE) { throw "Build failed" }
docker run --rm --network none safetyvision:sahi python -m pytest -q -W error -p no:cacheprovider
if ($LASTEXITCODE) { throw "Tests failed" }
$ErrorActionPreference="Stop"
$root=(Resolve-Path datasets/construction-ppe/ppe-v1).Path
$weights=(Resolve-Path runs/pilot-01/pilot/weights/best.pt).Path
$out=(New-Item -ItemType Directory -Path runs/pilot-01/sahi-02).FullName
$mounts=@()
foreach ($item in @("manifest.jsonl","images/val","labels/val")) {
    $mounts+=@("--mount","type=bind,source=$root/$item,target=/ppe/$item,readonly")
}
$mounts+=@("--mount","type=bind,source=$weights,target=/model/best.pt,readonly","--mount","type=bind,source=$out,target=/results")
$mode="quality"
docker run --rm --network none --gpus all @mounts safetyvision:sahi python -u -m scripts.sliced_inference /ppe /model/best.pt "/results/$mode.json" $mode
if ($LASTEXITCODE) { throw "Capture failed" }
docker run --rm --network none @mounts safetyvision:sahi python -m scripts.sliced_metrics /ppe /results
if ($LASTEXITCODE) { throw "Scoring failed" }
foreach($mode in "whole","sliced"){
    docker run --rm --network none --gpus all @mounts safetyvision:sahi python -u -m scripts.sliced_inference /ppe /model/best.pt "/results/$mode.json" $mode
    if($LASTEXITCODE){throw "Failed to measure $mode"}
}
.\.venv\Scripts\python.exe -m scripts.sliced_report $root $out
if ($LASTEXITCODE) { throw "Report failed" }
Start-Process "$out/index.html"
```

## Measurement protocol

- Use 204 validation images and 2,213 references. The control is the full 960 pass from the same SAHI adapter. The [resolution experiment](resolutions.md) used a different batched validator. Compare changes within this experiment.
- Run 640 × 640 original-pixel tiles with nominal 20% overlap on both axes, up to eight tiles per batch, plus the full image. Edge anchoring can increase overlap. Shift boxes to original coordinates. Class-aware NMS uses an intersection-over-smaller-area threshold of 0.50. This can suppress a whole object when a stronger partial box overlaps it.
- Capture from confidence 0.001. Score the top 300 per image with the pinned Ultralytics detection validator on the original grid. AP uses confidence ranking. The library's precision and recall in ap.json use its own operating point. Use summary.json for pooled counts at confidence ≥ 0.25 and IoU ≥ 0.50 with one-to-one same-class matching. A class substitution contributes one false positive and one false negative. Group small references by projected short side below eight pixels at 640 for both methods.
- Raw candidates include the full pass before cross-view suppression. Among unpaired extras, record same-class overlaps with a reference at IoU ≥ 0.50 as possible duplicates. Flag edges within two pixels of a corresponding internal window edge with overlapping spans. These diagnostics can overlap and do not establish causation.
- The exploratory supplement preserves all accepted full boxes. In descending confidence, add only small merged detections using their predicted size and reject IoS ≥ 0.50 conflicts in the same region (person, head or torso). This heuristic uses cached boxes. It still needs the tiles and has no separate speed or AP measurement.
- Time each mode in a separate process at 0.25, FP32, one source image at a time, ten warmups and three passes. Synchronize CUDA before and after each sample. Include JPEG decoding, inference, merging and result conversion. Exclude disk reads, checksums, camera I/O, queueing and display. Report PyTorch peak allocated and reserved memory separately from process RSS. Live camera capacity needs a concurrency test.

## Pilot findings

| Metric | Full 960 | SAHI + full | Exploratory supplement |
| --- | ---: | ---: | ---: |
| Correct / false positive / missed | 1582 / 161 / 631 | 1727 / 618 / 486 | 1711 / 275 / 502 |
| Precision / recall | 90.76% / 71.49% | 73.65% / 78.04% | 86.15% / 77.32% |
| Small matches out of 509 | 124 | 262 | 240 |
| Small no_helmet out of 123 | 0 | 10 | 7 |
| Small no_vest out of 36 | 0 | 0 | 0 |
| mAP50 / mAP50-95 | 64.79% / 42.36% | 65.08% / 40.80% | — |

Retain full 960 as the quality reference. Reassess selective crops after training with a fixed validation protocol. These results concern labeled regions only. Missing detections cannot establish missing equipment. All review media and outputs stay local and outside Git.
