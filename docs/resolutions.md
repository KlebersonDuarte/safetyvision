# Resolution comparison

This offline experiment needs the exact [pilot checkpoint](pilot.md) and [validation split](dataset.md). Keep test media sealed. Only the prediction cache and charts need a GPU-free Windows environment for review. The measurements require a Linux Docker container with CUDA. No additional packages or weights are needed after setup.

## Reopen existing evidence

Run these commands from the repository root in PowerShell. Regenerating the report replaces only derived charts, the summary and the local viewer.

```powershell
.\.venv\Scripts\python.exe -m scripts.resolution_report datasets/construction-ppe/ppe-v1 runs/pilot-01/resolutions
Start-Process .\runs\pilot-01\resolutions\index.html
```

Choose a group, then filter by class and size. The three panels use a common crop of the original validation image. They show the annotation and the selected matches at 640 and 960. Each case represents one reference. A missed reference can still have a low-confidence or poorly localized candidate. Extra predictions count in precision and the confusion matrices in summary.json. Do not publish generated case pages or media.

## Measure from scratch

Choose a fresh directory for each run. The commands below use resolutions-02. The scripts refuse to replace raw measurement files. Check available GPU memory, RAM and disk before starting and avoid competing GPU workloads.

```powershell
docker build -t safetyvision:resolutions .
if ($LASTEXITCODE) { throw "Build failed" }
$ErrorActionPreference="Stop"
$root=(Resolve-Path datasets/construction-ppe/ppe-v1).Path
$weights=(Resolve-Path runs/pilot-01/pilot/weights/best.pt).Path
$out=(New-Item -ItemType Directory -Path runs/pilot-01/resolutions-02 -Force).FullName
$mounts=@()
foreach ($item in @("manifest.jsonl","images/val","labels/val")) {
    $mounts+=@("--mount","type=bind,source=$root/$item,target=/ppe/$item,readonly")
}
$mounts+=@("--mount","type=bind,source=$weights,target=/model/best.pt,readonly","--mount","type=bind,source=$out,target=/results")
foreach ($size in 640,960) {
    docker run --rm --network none --gpus all @mounts safetyvision:resolutions python -m scripts.validation_predictions /ppe /model/best.pt "/results/val-$size.json" --resolution $size
    if ($LASTEXITCODE) { throw "Validation failed" }
}
foreach ($mode in "forward","pipeline") {
    $sizes=if ($mode -eq "forward"){640,960}else{960,640}
    foreach ($size in $sizes) {
        docker run --rm --network none --gpus all @mounts safetyvision:resolutions python -m scripts.resolution_benchmark /ppe /model/best.pt "/results/$mode-$size.json" $size $mode
        if ($LASTEXITCODE) { throw "Benchmark failed" }
    }
}
# Optional separate contrast experiment
docker run --rm --network none --gpus all @mounts safetyvision:resolutions python -m scripts.validation_predictions /ppe /model/best.pt /results/contrast-960.json --resolution 960 --clahe
if ($LASTEXITCODE) { throw "Contrast test failed" }
.\.venv\Scripts\python.exe -m scripts.resolution_report $root $out
```

## Measurement protocol

- Quality uses the same FP32 checkpoint, 204 images, rectangular batches of eight and the original validator at both sizes. AP integrates over confidence. For box counts, reuse the [matching rules](error-review.md) at confidence 0.25 and IoU 0.50. Class-average validation precision/recall and pooled fixed-cutoff results answer different questions.
- Compare the same small references at both sizes. The group uses the shorter side below eight pixels after scaling the original image to a 640-pixel long side. A change in input resolution never moves a reference between groups.
- The optional OpenCV CLAHE trial equalizes the L channel of a Lab conversion on resized, padded validation inputs with clip limit 2 and an 8 × 8 tile grid. It is evaluated separately at 960. Source images stay unchanged.
- Speed uses square inputs, batch one, one OpenCV thread and fresh processes per setting. Warm up on ten frames, then visit all 204 validation images three times in manifest order. Synchronize before and after timing. The forward interval covers the model on a prepared tensor. The pipeline interval starts from JPEG bytes and ends with CPU box data. Exclude file reads, hash checks, display, camera capture and transport.
- FPS is 1,000 divided by mean milliseconds. Report median and p95 separately. GPU peaks are PyTorch allocated and reserved memory in MiB. Process RSS is the Linux process high-water mark, including initialization. Memory for validation batches is reported separately. Scheduling and clock variation can affect timings. These measurements cannot establish simultaneous camera capacity.
- An improvement on validation must be assessed against regressions per class, independent scenes and human review. A non-detection never confirms missing equipment.
