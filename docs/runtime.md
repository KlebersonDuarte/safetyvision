# YOLO26s runtime comparison

## Dashboard integration

Select **Settings > Inference engine** in Images, Videos or Live. PyTorch is the default. ONNX Runtime requires the exact approved YOLO26s PPE export, its source checkpoint and a compatible installed provider. Use the [startup guide](image-review.md). The browser filters devices when switching engines and requires an explicit choice if the current device becomes unavailable. Recorded results retain their own settings. Stop all live feeds before switching. On CPU try one feed at 1 FPS first.

GET `/api/v1/ready` lists `supported_runtimes`, `runtime_devices`, `runtime_digests` and the last loaded and failed runtime per model. The top-level model digest still identifies the source checkpoint. Responses identify the applied artifact. CUDAExecutionProvider and CPUExecutionProvider are checked at session creation. Providers advertised at startup can still fail to initialize. An explicit CUDA request never silently switches the entire session to CPU. ONNX can assign individual operations to CPU.

### Why the earlier speedup is historical

The previous direct CUDA buffer path passed still-image parity but produced intermittent false detections during the transition from image analysis to a video worker. Two of three diagnostic MP4 pairs disagreed on one or more frames. We removed raw pointer binding and the custom CUDA stream. The application and lab now use the synchronous session API with host arrays. The exact low-level cause remains unconfirmed. The old timings do not represent the current adapter.

- **Validation.** On 204 validation images the new CUDA capture matched all 1,987 boxes against the frozen PyTorch reference, including 722 person detections, with zero changed review states. Precision 91.90%, recall 82.51%, mAP50-95 55.16%. Single-image throughput was 25.69 FPS in this run. Background host activity varied.
- **MP4.** Three paired 96-frame synthetic runs matched all 819 retained boxes and 273 person detections per run, with no changed counts or states. Pair by presentation timestamp and same-class overlap to avoid depending on prediction order. The median verified processing rate was 25.23 FPS for PyTorch and 28.47 FPS for ONNX. Detector stage medians were 25.09 and 23.12 ms. H.264 encoding took 3.57 and 3.37 ms. Frame timing fields include decode, overlay with conversion, and encoding. The existing `total_ms` measures the review path. Use `processing_fps` for the whole job including finalization.
- **Native decoder.** Across three alternating trials of 64 local synthetic JPEGs each, the median of per-run medians was 3.14 ms for the validated Pillow path and 2.90 ms for the [OpenCV C++ decoder](https://docs.opencv.org/4.x/d4/da8/group__imgcodecs.html) through Python. All decoded pixels matched. The OpenCV microbenchmark skips upload and orientation checks. The observed difference did not justify replacing the input path or adding a new native extension.
- **Live.** The RTX 3060 profile allows four sources at 1–5 FPS per source with either verified engine. Each other configuration defaults to one. The synthetic lab uses HTTP producers with a batch cap of four. Each row below is a single run. Stage measurements include per-request queue time and the decode and inference costs shared by its batch. HTTP overhead includes client and server work outside the measured service interval. Percentiles cannot be summed. Keep coverage and worst-stream age as the admission criteria.

| ONNX feeds | Seconds | Completed | FPS | Latency p95 ms | Worst feed age p95 ms | Board peak MiB | Target |
|---:|---:|---:|---:|---:|---:|---:|---|
| 4 | 15 | 300/300 | 20.00 | 157.00 | 167.33 | 2023 | Pass |
| 6 | 15 | 408/450 | 27.14 | 275.81 | 433.76 | 2053 | Miss |
| 8 | 15 | 540/600 | 35.52 | 250.47 | 416.67 | 2047 | Miss |
| 4 | 75 | 1500/1500 | 20.00 | 159.24 | 175.73 | 2042 | Pass |

In the longer run 21 responses exceeded the 200 ms sampling interval. All four feeds met the 95% coverage and 250 ms p95 age targets. At eight feeds the median queue delay rose to 43.38 ms from 0.53 ms at four. No physical cameras were used. Repeat measurements under representative load before changing the profile.

### Run the integrated checks

Use the Docker image and read-only mounts in the [startup guide](image-review.md) with the dashboard idle. Use a new output folder. The MP4 command generates a synthetic clip, verifies both exports and fails on a parity discrepancy. Only the benchmark can exceed the dashboard's source limit.

```powershell
New-Item -ItemType Directory runs/adapter-replay -ErrorAction Stop
$out = (Resolve-Path runs/adapter-replay).Path
$scene = (Resolve-Path web/public/site-demo.png).Path
$lab = @("--rm","--network","none","--gpus","all","--cap-drop","ALL","--security-opt","no-new-privileges","--read-only","--tmpfs","/tmp:rw,nosuid,nodev,size=768m","-e","OMP_NUM_THREADS=4","-e","MKL_NUM_THREADS=4","-e","NVIDIA_TF32_OVERRIDE=0","--mount","type=bind,source=$out,target=/lab","--mount","type=bind,source=$scene,target=/app/web/public/site-demo.png,readonly")
foreach ($round in 1,2,3) {
  docker run @lab @mounts safetyvision:live python -m scripts.media_profile "/lab/check-$round"
  if ($LASTEXITCODE) { throw "Check video parity" }
}
docker run @lab @mounts safetyvision:live python -m scripts.live_benchmark --runtime onnx --sources 4 6 8 --seconds 15 --batches 4 --output /lab/live.json
docker run @lab @mounts safetyvision:live python -m scripts.live_benchmark --runtime onnx --sources 4 --seconds 75 --batches 4 --output /lab/sustained.json
```

## Earlier offline comparison

The results below describe the pre-integration experiment. The commands now exercise the revised detector and can produce different timings. The comparison changes the detector backend, keeping the PPE checkpoint, input policy, decoding and decision rules fixed.

## What can run where?

| Environment | Evidence and scope |
|---|---|
| Linux container without GPU access | The application can select CPU for either supported engine. Both detectors were measured on an Intel Core i7-8700K with four compute threads. The application API selected CPU by default, returned 200 with three person detections on the synthetic image and returned 503 when CUDA was requested explicitly. The image still contains CUDA dependencies. |
| Linux container with NVIDIA RTX 3060 | Tested PyTorch CUDA and ONNX Runtime CUDA. Both verified adapters share the four-source limit. |
| Other NVIDIA devices | Check the driver, CUDA and cuDNN combination first. Additional devices have no measured capacity profile here. |
| AMD, Intel GPU, Apple | The [ONNX Runtime provider list](https://onnxruntime.ai/docs/execution-providers/) includes MIGraphX, OpenVINO and CoreML. These require separate adapters, compatible builds and hardware validation. They are not enabled here. |

Keep the server on loopback. The lab does not certify a remote, multi-user or industrial deployment. An ONNX file contains a computation graph and weights. Applications still need preprocessing, output decoding, appropriate device support and independent checks of the resulting decisions.

## Evaluation protocol

- **Export.** Verify the checkpoint digest and class order, copy the source into temporary storage, then use [Ultralytics export](https://docs.ultralytics.com/modes/export/) with dynamic NCHW, FP32, opset 18, nominal size 960 and no graph simplification. Run ONNX full checking. Store the actual export digest beside the graph. Keep both local. Only load files from a trusted local run. A colocated digest catches accidental changes and cannot authenticate an untrusted model.
- **Detector.** Ultralytics 8.4.251 uses external suppression for this application. In this version, `nms=False` selects an alternate NMS-free head and outputs 1,000 rows of six values. This trial changed validation precision to 87.48% and was excluded. The corrected `nms=None` exports raw boxes and five class scores. Both paths use RGB, matching stride-32 rectangular letterboxing, normalization, a single class-aware suppression pass at IoU 0.50, a limit of 1,000 and original pixel coordinates. The original CUDA adapter used [I/O binding](https://onnxruntime.ai/docs/performance/tune-performance/iobinding.html) for input and output. PyTorch tensors and Ultralytics still provide shared pre/postprocessing. This measures a backend substitution within the application stack.
- **Providers.** PyTorch 2.14.1, CUDA 13.0, cuDNN 9, ONNX 1.24.0, ONNX Runtime 1.32.0. See [CUDA compatibility](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html). Check the first active provider and disable session retry on provider failure. ORT reported some operations assigned outside CUDA. Per-node CPU execution is possible. CPU tests omit GPU access entirely.
- **Data.** Verify hashes for the frozen manifest and only mount validation images and labels. There are 204 images and 2,213 reference boxes across five classes. Keep all 105 test images sealed. The same images supported model development. These are validation results.
- **Quality.** Match at confidence 0.25 and IoU 0.50 with the existing error-review method. Compute mAP from ranked predictions at confidence 0.001, up to 300 per image. This uses the dashboard's single-image pipeline rather than training-time rectangular validation batches. For parity, pair detections greedily by descending same-class IoU of at least 0.95, require absolute score difference at most 0.01 and compare both review states per matched person. Flag unmatched boxes at 0.25, cutoff crossings and changed states. Extra candidates down to 0.05 help identify crossings. Identical decisions can still be wrong.
- **Timing.** Five warm-ups precede 204 sequential calls per device and engine. Time from decoded RGB through preprocessing, inference, suppression and boxes returned to host. FPS is count divided by summed call time. Image loading, HTTP and PPE association are excluded here. Peak RSS is sampled after each prediction. These are single sequential runs with host variability.
- **Live.** Follow the [camera protocol](live.md) using local HTTP, five warm-ups per synthetic producer, a 960 x 640 JPEG, 5 FPS per feed, batch limit four, 12 seconds per load. Measure capture through overlay, including association. Age also counts delay before capture. Require at least 95% coverage and p95 age at most 250 ms on each feed. Each engine runs in a separate process. Sample whole-board VRAM every 250 ms with nvidia-smi. Other applications contribute and short peaks may be missed. Comparing PyTorch allocator totals with ORT allocations would be misleading. Simulated feeds do not measure USB, real-world accuracy or long-term reliability.

## Results

| Engine | Device | FPS | p50 / p95 ms | Peak process RSS MiB |
|---|---|---:|---:|---:|
| PyTorch | RTX 3060 | 22.09 | 39.76 / 74.81 | 1468 |
| ONNX Runtime | RTX 3060 | 35.59 | 25.37 / 38.74 | 1839 |
| PyTorch | CPU | 3.27 | 290.59 / 517.27 | 1027 |
| ONNX Runtime | CPU | 3.39 | 274.22 / 505.67 | 1097 |

All four captures produced 1,826 true positives, 161 false positives and 387 missed boxes (91.90% precision, 82.51% recall, mAP50 75.86%, mAP50-95 55.16%). GPU parity matched 1,987 boxes including 722 person detections with minimum IoU 0.999964 and maximum absolute score error 0.00000376. CPU parity also matched 1,987 boxes with minimum IoU 0.999925 and maximum score error 0.00000260. Neither pair had unmatched detections, confidence crossings at 0.25 or changed PPE states. The validation suite does not establish equivalence on unseen imagery.

| Feeds | Engine | Total FPS | Frames | Latency p95 ms | Age p95 ms, worst feed | Board peak MiB | Target |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | PyTorch | 5.00 | 60/60 | 113.06 | 113.26 | 1008 | Pass |
| 1 | ONNX Runtime | 5.00 | 60/60 | 84.44 | 84.63 | 1001 | Pass |
| 2 | PyTorch | 10.00 | 120/120 | 120.30 | 123.60 | 1078 | Pass |
| 2 | ONNX Runtime | 10.00 | 120/120 | 156.90 | 160.00 | 1139 | Pass |
| 4 | PyTorch | 20.00 | 240/240 | 151.91 | 162.02 | 1358 | Pass |
| 4 | ONNX Runtime | 20.00 | 240/240 | 166.13 | 175.81 | 1921 | Pass |
| 6 | PyTorch | 29.93 | 899/900 | 213.87 | 297.47 | 1436 | Miss |
| 6 | ONNX Runtime | 29.98 | 900/900 | 203.93 | 228.19 | 1986 | Pass |
| 8 | PyTorch | 37.20 | 452/480 | 237.38 | 410.65 | 1358 | Miss |
| 8 | ONNX Runtime | 38.61 | 468/480 | 221.29 | 398.13 | 1919 | Miss |

The six-source follow-up uses 30 seconds per engine in fresh processes. ONNX also passed a 75-second run at six sources with 2,250/2,250 frames, 29.99 FPS, latency p95 of 203.65 ms and worst p95 age of 223 ms. There were 513 results beyond the shorter 200 ms sampling period. Board peak was 2,016 MiB. Some local checks ran in the background during the follow-up. Longer sessions and physical feeds remain unverified. At eight feeds the late-sample problem persists. The single-image speedup of 61% on CUDA became a 3.8% throughput gain at eight feeds. At four feeds both reached the requested rate and ONNX used 563 MiB more sampled board memory. Keep the existing PyTorch default. Additional GPU providers and higher camera limits require separate integration and sustained checks.

## Language choices

TypeScript owns browser events, capture and rendering. Python handles model orchestration, evaluation, association and HTTP coordination. The CUDA trial bound buffers directly to ORT and reused the existing tensor pipeline. The measured change came from the runtime and adapter together. It cannot isolate the effect of a programming language. Before introducing C++ or Rust, profile decoding, JPEG encoding, queue wait, association and overlay separately. Require a repeatable benefit under the same coverage and parity criteria.

## Reproduce locally

Use the [prepared split](dataset.md), the verified [fine-tuned checkpoint](fine-tuning.md), Docker and the lightweight environment in the [README](../README.md). The initial image build needs package downloads. The measurements are offline. Choose an empty output directory and run one command at a time with other heavy workloads idle. CPU-only users can run the export and CPU loop independently. The combined chart requires all four validation captures and the CUDA matrices including the six-feed follow-ups.

```powershell
$ErrorActionPreference='Stop'
docker build --target parity -t safetyvision:parity .
if ($LASTEXITCODE) { throw 'Build failed' }
New-Item -ItemType Directory runs/onnx-replay -ErrorAction Stop
$lab='runs/onnx-replay'
$mounts=@('--rm','--network','none','--read-only','--tmpfs','/tmp:rw,nosuid,nodev,size=768m','--cap-drop','ALL','--security-opt','no-new-privileges','-e','OMP_NUM_THREADS=4','-e','MKL_NUM_THREADS=4','-e','NVIDIA_TF32_OVERRIDE=0')
foreach($file in @("runs/tuning-02/pair/yolo26s/fit/weights/best.pt","web/public/site-demo.png","scripts","safetyvision","tests","datasets/construction-ppe/ppe-v1/manifest.jsonl","datasets/construction-ppe/ppe-v1/images/val","datasets/construction-ppe/ppe-v1/labels/val")){
 $src=(Resolve-Path $file).Path
 $mounts+=@("--mount","type=bind,source=$src,target=/app/$file,readonly")
}
$src=(Resolve-Path $lab).Path
$mounts+=@("--mount","type=bind,source=$src,target=/lab")
docker run @mounts safetyvision:parity python -m scripts.onnx_export /lab
if ($LASTEXITCODE) { throw 'Export failed' }
foreach ($mode in 'onnx','pytorch') {docker run @mounts --gpus all safetyvision:parity python -m scripts.runtime_lab /lab $mode cuda; if($LASTEXITCODE){throw 'Measurement failed'}}
foreach ($mode in 'pytorch','onnx') {
 $extra=@(); if ($mode -eq 'onnx') {$extra=@('--onnx','/lab')}
 docker run @mounts --gpus all safetyvision:parity python -m scripts.live_benchmark --batches 4 --sources 1 2 4 8 --seconds 12 --output "/lab/$mode-live.json" @extra
 if($LASTEXITCODE){throw 'Measurement failed'}
}
foreach ($mode in 'onnx','pytorch') {docker run @mounts safetyvision:parity python -m scripts.runtime_lab /lab $mode cpu; if($LASTEXITCODE){throw 'Measurement failed'}}
foreach ($mode in 'pytorch','onnx') {
 $extra=@(); if ($mode -eq 'onnx') {$extra=@('--onnx','/lab')}
 docker run @mounts --gpus all safetyvision:parity python -m scripts.live_benchmark --batches 4 --sources 6 --seconds 30 --output "/lab/$mode-six.json" @extra
 if($LASTEXITCODE){throw 'Measurement failed'}
}
docker run @mounts --gpus all safetyvision:parity python -m scripts.live_benchmark --batches 4 --sources 6 --seconds 75 --output /lab/onnx-sustained.json --onnx /lab
if ($LASTEXITCODE) { throw 'Sustained measurement failed' }
.\.venv\Scripts\python.exe -m scripts.runtime_report $lab
```

Read `summary.json` and `comparison.png` in the output directory. Each live JSON includes individual feed timings and coverage. The supplementary six-feed trial has separate files. The export and per-image outputs stay outside Git.
