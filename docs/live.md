# Live camera review

Start the [local dashboard](image-review.md) and open [Live](http://127.0.0.1:8765/#live). Use one loopback server process. The live workflow is private to this application. Swagger UI exposes the separate image client interface.

## Try it

1. **Add simulation** loads the synthetic construction scene locally. Add sources one at a time to compare independent scheduling. They are variations of one image, so this cannot measure real-world scene diversity.
2. **Start camera** requests [browser camera access](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia) without a microphone. Use authorized local devices only. After permission, additional inputs are available by number. Selecting the same device twice does not provide independent physical cameras.
3. Set target FPS before adding each source. Each card shows achieved analysis FPS, capture-to-overlay latency, age of the displayed sample, replaced or skipped samples and results later than one sampling interval. The browser samples the video rather than processing every captured frame. Short events may be missed.
4. Expand a card for its frame-local equipment assessments. Changing its confidence threshold takes effect on a subsequent verified frame with a new revision. A missed detection cannot establish absence. No automatic enforcement or worker identification.
5. Stop an individual feed or use **Stop all**. Switching modes, hiding the page or leaving the tab stops capture. A disconnected or denied source can be removed and reopened. No live audio, recording, history, download or external camera URL. A stale view is withheld and the client times out after 25 seconds without a result.

## Scheduling

A file job holds the exclusive slot. Live sources share a single model, inference engine and device. Stop all sources before switching engines. The browser maintains one request and one replaceable pending canvas per feed. Each response must match the source, increasing sequence, capture offset and revision. No queue of old frames. The server rotates ready submissions in arrival order, with only one outstanding frame per source. A batch forms from distinct ready sources for up to 8 ms after the first selection. A stopped slot is released once ongoing work finishes. Each source expires after 30 seconds idle outside an active request.

The private browser contract uses session cookies and request tokens under `/api/v1`. POST `/live` admits one feed with model, device, runtime, confidence and target FPS. POST `/live/{id}/frames` accepts raw JPEG bytes with sequence, capture_us, revision and optional confidence_min as query parameters. DELETE `/live/{id}` is idempotent. Readiness includes the capacity and remaining slots. No image data or credentials go into the query string. An unavailable profile, excess source, duplicate in-flight request or stale revision fails explicitly.

## Measurements

The local profile allows four feeds with the pinned YOLO26s PPE weights on RTX 3060 CUDA using PyTorch or ONNX Runtime. The [integrated ONNX tests](runtime.md) include six and eight simulated sources. Other models and devices fall back to one. The application target is configurable from 1 to 5 FPS. A lab-only server override inside an isolated container tested eight feeds. There is no public override.

Each simulated camera uses an independent producer and HTTP connection. A shared monotonic clock measures a synthetic RGB capture, JPEG encoding, loopback HTTP, decode, PyTorch inference, association, JSON reply and overlay drawing. Frame age additionally includes lateness relative to the scheduled sample. The lab excludes camera driver delays, browser layout and screen refresh. Input is 960 × 640 JPEG, quality 85, model size 960, FP32, confidence 0.25. Five warm-up requests per source precede each 12-second trial. The local experiment requires at least 95% of planned samples and p95 frame age at most 250 ms on **every** source.

| Feeds | Max batch | Total FPS | Worst FPS | Latency p50 / p95 ms | Age p95 ms | Peak allocated MiB | Device peak MiB | Replaced | Late |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 5.00 | 5.00 | 59.13 / 126.46 | 126.58 | 131.6 | 1714 | 0 | 0 |
| 2 | 1 | 10.00 | 5.00 | 76.13 / 118.27 | 122.12 | 131.6 | 1827 | 0 | 0 |
| 4 | 1 | 20.00 | 5.00 | 109.55 / 172.58 | 197.49 | 131.6 | 1753 | 0 | 11 |
| 8 | 1 | 25.62 | 3.19 | 306.35 / 364.07 | 503.84 | 131.6 | 1804 | 166 | 307 |
| 1 | 4 | 5.00 | 5.00 | 54.16 / 124.69 | 124.85 | 131.6 | 1827 | 0 | 0 |
| 2 | 4 | 10.00 | 5.00 | 100.55 / 108.79 | 108.92 | 194.8 | 1948 | 0 | 0 |
| 4 | 4 | 20.00 | 5.00 | 135.44 / 158.18 | 187.83 | 322.9 | 1940 | 0 | 9 |
| 8 | 4 | 37.26 | 4.65 | 209.22 / 239.92 | 398.60 | 322.9 | 1938 | 28 | 443 |

[Peak allocated](https://docs.pytorch.org/docs/stable/generated/torch.cuda.max_memory_allocated.html) measures PyTorch tensor memory. Device peak is total VRAM used by all applications, sampled through nvidia-smi at 250 ms intervals. GPU use, process CPU cores and peak resident memory are also included in the local reports. Batch throughput and median latency can move in opposite directions.

Four feeds sustained 5 FPS each for 75 seconds. All 1500 planned frames completed. 24 finished beyond their individual 200 ms periods. Overall latency p95 was 156.16 ms and the worst source's p95 frame age was 160.70 ms. Eight feeds at 5 FPS missed both criteria. Reducing eight feeds to 3 FPS delivered all 480 frames over 20 seconds but the worst p95 age reached 260.15 ms. These are single runs on synthetic scenes. Physical USB bandwidth, prolonged operation, real scene accuracy and live safety performance require separate evidence.

## Reproduce the lab

Use the runtime image built in the [setup guide](image-review.md), local weights and the lightweight Python environment. Close competing workloads before measuring. Run from the repository root in PowerShell with the dashboard idle. The benchmark container has only loopback networking. The GPU runtime includes psutil and the NVIDIA driver utility. Use a fresh output folder to preserve earlier reports.

```powershell
New-Item -ItemType Directory -Path runs/live-replay -ErrorAction Stop
$mounts = @()
foreach ($file in @("runs/tuning-02/pair/yolo26s/fit/weights/best.pt","web/public/site-demo.png")) {
  $src = (Resolve-Path $file).Path
  $mounts += @("--mount","type=bind,source=$src,target=/app/$file,readonly")
}
$dest = (Resolve-Path "runs/live-replay").Path
function Invoke-SafetyVisionCapacity {
  docker run --rm --gpus all --network none --read-only --tmpfs /tmp:rw,nosuid,nodev,size=512m --cap-drop ALL --security-opt no-new-privileges --mount "type=bind,source=$dest,target=/results" @mounts safetyvision:live python -m scripts.live_benchmark @args
}
Invoke-SafetyVisionCapacity --output /results/matrix.json --seconds 12
Invoke-SafetyVisionCapacity --output /results/sustained.json --sources 4 --rates 5 --batches 4 --seconds 75
Invoke-SafetyVisionCapacity --output /results/lower-rate.json --sources 8 --rates 3 --batches 4 --seconds 20
.\.venv\Scripts\python.exe -m scripts.live_report runs/live-replay
.\.venv\Scripts\python.exe -m pytest -q -W error tests/test_live.py
npm.cmd --prefix web test
```

CI uses synthetic detections and simulated permission denial and device loss. Never record real camera output in evidence. Keep all benchmark output and local device information out of Git.
