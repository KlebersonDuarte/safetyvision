# Matched YOLO26 fine-tuning

Train both COCO detectors on the [frozen development split](dataset.md) and evaluate the selected weights at 960 px. The [pilot](pilot.md) used five epochs and an initially frozen backbone. That pilot also used different input size and augmentation during training. The comparison with the pilot measures the combined change.

## Run locally

Use the [project environment](../README.md) and PowerShell from the repository root. Docker Desktop needs Linux GPU support. Check RAM, free disk, NVIDIA memory and competing workloads first. Keep the computer awake. Obtain the original YOLO26n weights following the pilot guide, review [model terms](https://www.ultralytics.com/license) and use the same [official release](https://github.com/ultralytics/assets/releases/tag/v8.4.0) for the small checkpoint.

~~~powershell
if (!(Test-Path weights/yolo26s.pt)) {
    curl.exe --fail --location --proto "=https" --proto-redir "=https" --remove-on-error -o weights/yolo26s.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt
    if ($LASTEXITCODE) { throw "Download failed" }
}
if ((Get-FileHash weights/yolo26s.pt).Hash -ne "646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b") { throw "Unexpected checkpoint" }
docker build -q -t safetyvision:training .
if($LASTEXITCODE){throw "Build failed"}
$ErrorActionPreference="Stop"
$root=(Resolve-Path datasets/construction-ppe/ppe-v1).Path
$mounts=@()
foreach ($part in @("manifest.jsonl","images/train","labels/train","images/val","labels/val")) {
    $mounts+=@("--mount","type=bind,source=$root/$part,target=/ppe/$part,readonly")
}
foreach ($name in "yolo26n.pt","yolo26s.pt") {
    $path=(Resolve-Path "weights/$name").Path
    $mounts+=@("--mount","type=bind,source=$path,target=/base/$name,readonly")
}
$out=(New-Item -ItemType Directory -Path runs/tuning-03).FullName
docker run -d --name safetyvision-tuning-03 --network none --gpus all --shm-size 1g @mounts --mount "type=bind,source=$out,target=/results" safetyvision:training python -u -m scripts.fine_tune /ppe /base /results/pair
if($LASTEXITCODE){throw "Launch failed"}
~~~

Use a fresh folder and container name per attempt. The build requires package access. Training and evaluation are offline. The trainer checks starting weight digests and verifies 691 training and 204 validation pairs in temporary storage. Keep test images and labels unmounted. The container writes only to its private filesystem and the dedicated output mount. A separate process per model frees GPU resources between jobs. The small model runs first. A failed process stops the sequence.

### Follow progress

Once gpu.csv exists, run the watcher in another terminal. Open the index file in a browser. The watcher updates it every ten seconds and the browser refreshes every fifteen seconds. Stopping the watcher leaves the detached training job running. Omit `--watch` to regenerate a single snapshot.

~~~powershell
docker logs --tail 5 safetyvision-tuning-03
docker inspect safetyvision-tuning-03 --format '{{.State.Status}} {{.State.ExitCode}} {{.State.OOMKilled}}'
.\.venv\Scripts\python.exe -m scripts.tuning_report runs/tuning-03/pair --watch
~~~

Read each model's run.json, fit/args.yaml, fit/results.csv, learning.png and fit/weights. An abrupt termination can leave stale status in JSON. Check the container state, telemetry timestamps and saved epochs. The watcher flags a telemetry gap over two minutes. Require successful exit, two complete records and verified selected weights before comparing checkpoints.

### Recovery of an interrupted small model

Inspect the saved best.pt from a trusted local attempt before deserializing it. Verify archive integrity, epoch, optimizer state and the SHA-256 digest. Retain the interrupted output unchanged. A CSV row alone does not guarantee a completed checkpoint write. Never load third-party user-supplied checkpoints into this workflow.

The local second attempt used this pattern. Recreate the read-only training mounts from above first. Use fresh names and substitute a verified digest for the placeholder. For an interrupted nano run, preserve the completed small model and launch a fresh nano-only job using `--single` with the nano weight path and a new model output directory.

~~~powershell
$old=(Resolve-Path runs/tuning-01/pair/yolo26s).Path
$mounts+=@("--mount","type=bind,source=$old,target=/prior,readonly")
$digest="<verified-best-sha256>"
$out=(New-Item -ItemType Directory -Path runs/tuning-02).FullName
docker run -d --name safetyvision-tuning-02 --network none --gpus all --shm-size 1g @mounts --mount "type=bind,source=$out,target=/results" safetyvision:training python -u -m scripts.fine_tune /ppe /base /results/pair --resume-small /prior $digest
~~~

Recovery copies the verified best checkpoint and the CSV prefix through its epoch into a fresh run. It restores the optimizer and schedule, checks the first resumed epoch and keeps the original baseline. The current session restarts CSV elapsed time. JSON adds elapsed time through the retained checkpoint. Prior peak memory can include discarded epochs. The resumed trajectory can differ from an uninterrupted run.

## Interpretation

- Both use 960 px, batch 8, two workers and AMP with all backbone stages trainable. AdamW starts at 0.001 with three warmup epochs and cosine decay. Seed 42. At most 40 epochs, with early stopping after ten epochs without improved validation fitness. Inspect actual trainable and frozen parameter names in run.json.
- Horizontal flips, small brightness and saturation shifts, mild translation and scale jitter occur only during training. Mosaic, mixup, contrast preprocessing and sliced inference stay off.
- Each original COCO model and its tuned counterpart get a person-only comparison on 748 person annotations. Compare all five classes only for tuned models. The final FP32 validation uses batch 8 and rectangular padding. It can differ slightly from the in-training curve. Ultralytics reports precision and recall at a model-specific operating point. AP uses confidence ranking.
- Training peaks in run.json describe PyTorch allocations and reservations. The five-second GPU samples include desktop activity and may miss instantaneous peaks. Temperatures and memory do not establish live camera capacity.

## Paired reference review and timing

This example reads tuning-02. Substitute the completed run's folder in both paths. Keep inference benchmarks separate from training and competing GPU tasks. Validate from a trusted local run only.

~~~powershell
docker build -q -t safetyvision:validation .
if ($LASTEXITCODE) { throw "Build failed" }
$ErrorActionPreference="Stop"
$root=(Resolve-Path datasets/construction-ppe/ppe-v1).Path
$pair=(Resolve-Path runs/tuning-02/pair).Path
$review=(New-Item -ItemType Directory -Path runs/tuning-02/review).FullName
$mounts=@()
foreach ($part in @("manifest.jsonl","images/val","labels/val")) {
    $mounts+=@("--mount","type=bind,source=$root/$part,target=/ppe/$part,readonly")
}
$mounts+=@("--mount","type=bind,source=$pair,target=/pair,readonly")
$mounts+=@("--mount","type=bind,source=$review,target=/review")
foreach ($model in "yolo26n","yolo26s") {
    foreach ($mode in "quality","pipeline") {
        docker run --rm --network none --gpus all @mounts safetyvision:validation python -u -m scripts.tuned_validation /ppe /pair /review --model $model --mode $mode
        if($LASTEXITCODE){throw "Failed $model $mode"}
    }
}
.\.venv\Scripts\python.exe -m scripts.tuned_validation $root $pair $review
if ($LASTEXITCODE) { throw "Report failed" }
Start-Process "$review/index.html"
~~~

The final report checks the selected hashes and independently reproduces the five-class scores. It pairs each annotation across the two models at confidence ≥ 0.25 and IoU ≥ 0.50. A wrong class contributes a false positive and a false negative. Each panel shows the reference and selected matches only. Extras count toward precision. Small references retain the same projected short side below eight pixels at 640 used in the [resolution experiment](resolutions.md). The JSON includes support and matches by class, size and filename family.

Measure JPEG bytes through CPU boxes in fresh processes at batch one, square padding, FP32, ten warmups and three passes of 204 samples with CUDA synchronization. Exclude file reads, capture, serving and display. The speed pass and rectangular validation serve different purposes. Keep outputs outside source control and inspect any equipment-related finding manually.
