# Validation error review

This local diagnostic targets the exact [first pilot](pilot.md) checkpoint. Keep its weights, media, logs, HTML output and prediction records out of source control. A fresh training run can produce a different digest. This script deliberately rejects a different checkpoint so it cannot silently replace the pilot evidence.

## Inspect the existing report

From the repository root in PowerShell, open the generated report in a browser.

```powershell
Start-Process .\runs\pilot-01\review\index.html
```

Choose a nonzero confusion matrix cell and move through the cases with Previous and Next. Read the original crop, cyan reference and orange prediction from left to right. Disable zoom for the entire frame. Show other boxes to check for competing detections. The case ID after the URL hash opens that case directly. Case IDs are local to this run. Keep the report in its original directory because it uses relative paths to validation images.

## Capture predictions once

The following command requires the selected local checkpoint, [prepared dataset](dataset.md), CUDA and Docker. Skip this step when predictions.json already exists. Capture rejects an existing file. Use a separate output folder if repeating it.

```powershell
docker build -t safetyvision:review .
if ($LASTEXITCODE) { throw "Build failed" }
$root=(Resolve-Path datasets/construction-ppe/ppe-v1).Path
$weights=(Resolve-Path runs/pilot-01/pilot/weights/best.pt).Path
$out=(New-Item -ItemType Directory -Path runs/pilot-01/review -Force).FullName
$mounts=@()
foreach ($item in @("manifest.jsonl","images/val","labels/val")) {
    $mounts+=@("--mount","type=bind,source=$root/$item,target=/ppe/$item,readonly")
}
docker run --rm --network none --gpus all @mounts --mount "type=bind,source=$weights,target=/model/best.pt,readonly" --mount "type=bind,source=$out,target=/review" safetyvision:review python -m scripts.validation_predictions /ppe /model/best.pt /review/predictions.json
```

Only the manifest, validation split and weights are mounted read-only. The container writes the prediction cache in a dedicated directory. The validator stages checksummed pairs temporarily. It uses 640 pixels, rectangular batches of eight, FP32, 300 detections at most, a 0.001 evaluation floor and a 0.05 cache floor. The underlying validator computes pilot metrics before the cache filter.

## Rebuild locally without a GPU

```powershell
.\.venv\Scripts\python.exe -m scripts.error_review datasets/construction-ppe/ppe-v1 runs/pilot-01/review
.\.venv\Scripts\python.exe -m pytest -q -W error
```

This replaces the generated review.json, index.html, matrix.png, thresholds.png and size.png in the report folder. Source images and annotations stay unchanged.

## Interpret the matrix

- Rows are annotated classes. Columns are predicted classes. The 0.25 confidence cutoff is an educational operating point.
- Greedily match same-class boxes first by descending IoU at or above 0.50. Match remaining boxes by descending IoU at the same cutoff to describe class substitutions. Each box participates once.
- A diagonal cell is a true positive. A class substitution is one false positive for the predicted class and one false negative for the annotated class. Extra predictions have no matched annotation. Missed references have no matched prediction. Background against background is undefined.
- For unmatched cases the nearest overlapping same-class box may appear for context, including a candidate below the cutoff. This does not award a match. Labels can be incomplete or ambiguous. Review the image before interpreting a discrepancy.
- The threshold chart pools box counts across classes. The pilot uses a separate mean F1 operating point and class averages. This diagnostic does not recompute AP. The size chart estimates the short side of each annotated box after scaling the long image edge to 640 pixels. Filename families cannot establish real or synthetic origin.

These measurements do not associate equipment with specific people or identify verified safety violations. Keep the internal test split sealed.
