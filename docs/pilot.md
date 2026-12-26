# YOLO26n GPU pilot

This is a local learning experiment on the [frozen v1 dataset](dataset.md). The original COCO model measures person detection only. Keep the 105 internal test images and labels out of the container. No webcam, remote inference or paid service is used.

## Reproduce from the repository root

Use PowerShell with the Python checks environment, Docker Desktop with Linux GPU support and sufficient RAM, GPU memory and temporary disk. Check `nvidia-smi`, `Get-PSDrive C` and available memory first. Leave security controls enabled. Obtain the official [Ultralytics v8.4.0 weights](https://github.com/ultralytics/assets/releases/tag/v8.4.0) only after reviewing [model terms](https://www.ultralytics.com/license).

```powershell
New-Item -ItemType Directory -Force weights | Out-Null
if (!(Test-Path weights/yolo26n.pt)) {
    curl.exe --fail --location --proto "=https" --proto-redir "=https" -o weights/yolo26n.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt
}
if ((Get-FileHash weights/yolo26n.pt).Hash -ne "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef") { throw "Unexpected weights" }
```

Choose a fresh run name. Use the default batch of eight or append `--batch 4` to the training command if GPU memory is insufficient. Record any change as a separate experiment. The build may require internet access. Training is offline. The script verifies the manifest and pair hashes, then stages a temporary copy to isolate generated caches.

```powershell
$ErrorActionPreference = "Stop"
$inputDir = (Resolve-Path datasets/construction-ppe/ppe-v1).Path
$weights = (Resolve-Path weights/yolo26n.pt).Path
$out = (New-Item -ItemType Directory -Path runs -Force).FullName
$mounts = @()
foreach ($part in @("manifest.jsonl","images/train","labels/train","images/val","labels/val")) {
    $mounts += @("--mount","type=bind,source=$inputDir/$part,target=/ppe/$part,readonly")
}
$run = "pilot-02"
docker build -t safetyvision:pilot .
if ($LASTEXITCODE) { throw "Build failed" }
docker run --rm --network none --gpus all --shm-size 1g @mounts --mount "type=bind,source=$weights,target=/base/yolo26n.pt,readonly" --mount "type=bind,source=$out,target=/results" safetyvision:pilot python -u -m scripts.pilot /ppe /base/yolo26n.pt "/results/$run"
if ($LASTEXITCODE) { throw "Check the run status and console output" }
.\.venv\Scripts\python.exe -m scripts.pilot_charts "runs/$run"
```

The run folder contains `run.json`, `pilot/args.yaml`, `pilot/results.csv`, `pilot/weights/best.pt` and `last.pt`. Follow the CSV after each epoch. Check for status `complete` before interpreting results. Interrupted runs may retain their last saved status. Chart generation reads only the JSON. Never commit run folders, media or weights.

## Read the results

- Compare `baseline` with `pilot_person` on the same 204 validation images and 748 person boxes. Both restrict scoring to class 0. The original model has no PPE verdicts.
- Inspect `pilot_all` for the five classes. Precision and recall use the evaluator's smoothed maximum mean F1 operating point for each evaluation. It can differ between person-only and multi-class runs. AP integrates over confidence. The 0.001 candidate cutoff is not a deployment threshold.
- The pilot freezes the first ten model modules and trains for five epochs at 640 pixels with AMP, AdamW and seed 42. Horizontal flips and brightness jitter are enabled once in the trainer. No external augmentation pass, scale jitter, translation or mosaic is used. The biggest validation mAP50-95 selects the checkpoint. The final standalone evaluation can differ slightly from the in-training validation curve.
- These measurements describe annotated regions. They cannot establish equipment ownership, compliance, external validity or camera capacity. Use separately authorized, frozen real scenes before operational claims.

## Reopen a saved run from any PowerShell directory

Use the actual repository location on your computer. This example assumes a clone called safetyvision directly under your home folder. Change only the first line for another location.

```powershell
$repo = Join-Path $HOME "safetyvision"
Set-Location -LiteralPath $repo -ErrorAction Stop
.\.venv\Scripts\python.exe -m pytest -q -W error
.\.venv\Scripts\python.exe -m scripts.pilot_charts runs/pilot-01
```

Open `people.png` for the two person-only evaluations, `learning.png` for unsmoothed epoch metrics and `classes.png` for the separate five-class evaluation. The chart renderer rejects incomplete runs. These commands do not launch training.
