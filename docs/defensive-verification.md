# Defensive verification and recovery

This check covers a single local process, the YOLO26s PPE catalog and synthetic media. It does not establish safety, accuracy in a workplace or suitability for network deployment. Keep the server on loopback. A browser session separates temporary results on a trusted device. It is not an account or an authorization system for remote users.

## Recovery contract

| Scenario | Required behavior | Evidence |
| --- | --- | --- |
| Interrupted image, video or live transfer | Treat a disconnected request as incomplete. Release admission and preserve the last accepted frame sequence and settings revision. | The API maps the interruption to 400 when a response can still be delivered. The next valid request succeeds. |
| Video worker refuses a new submission | Close all three new handles, release the slot and preserve the prior completed result. | An injected refusal returns retryable 503 with code `worker_unavailable`. A subsequent accepted job replaces the previous one. |
| Temporary storage failure, cancellation or session clear | Withhold partial output, release temporary files and allow a retry. | Injected write failure, cancellation during inference and finalization, and session clear during rendering. Check errors for synthetic private markers. |
| Process interruption | Do not recover media, partial results or stale request credentials. | A disposable child exits after two processed frames without shutdown hooks. Its dedicated temp directory must be empty. A fresh application rejects the previous result and request token, then finishes a new video. |
| Independent retention | A separate session must keep its own result. | A controlled clock expires the first video at 15 minutes. The second remains playable. Live leases expire separately after 30 idle seconds. |
| Stalled source | Preserve progress, identity and capacity on other feeds. | Hold one transfer open while another returns three sequential frames. Stop the held source and confirm its late frame is discarded. Admit a replacement and recheck the original healthy source. |
| Capacity and cleanup | Enforce the actual application profile independently of the load harness. | Both CUDA engines admitted four slots, refused a fifth with 409, replaced a stopped feed and released all slots on session clear. Each cancelled an MP4 and completed a subsequent 96-frame review. |

The application previously misclassified interruptions and removed the previous video before the worker accepted its replacement. Regression tests now cover both cases. CI promotes Python warnings to errors to catch resource cleanup regressions. A lost connection cannot receive a guaranteed HTTP response.

## Isolation and evidence

- The offline probes used Linux containers without external networking, running as a non-root user with no effective capabilities, a read-only root, no privilege escalation and 768 MiB temporary storage. Only the benchmark report directory was mounted writable for measurements. Source media and model artifacts were read-only. No dataset or physical camera was mounted.
- The GPU recovery probe used the application profile and the synthetic scene. Counts of open, unlinked temporary file handles returned to baseline after cancellation and after clearing a completed video. No synthetic filename, session cookie name, request token header or API path was observed in the checked probe output. The test suite checks error bodies and selected log markers. These checks do not guarantee forensic erasure or cover host swap, browser downloads or external logging.
- Review the pinned packages in `requirements/`, the web lockfile, [upload boundaries](image-review.md), [video retention](video-review.md) and [live scheduling](live.md) before a release. Dependency consistency checks do not replace an advisory review. See the [OWASP upload checklist](https://cheatsheetseries.owasp.org/cheatsheets/File_Upload_Cheat_Sheet.html), [resource consumption guidance](https://owasp.org/API-Security/editions/2023/en/0xa4-unrestricted-resource-consumption/) and [Docker tmpfs limitations](https://docs.docker.com/engine/storage/tmpfs/).

## Load replay

RTX 3060, 960 × 640 synthetic JPEGs, 5 FPS per source, batch cap four. Separate processes for each engine and duration group. The benchmark sets a lab capacity override. Admission was checked separately with the application defaults. Latencies cover capture through overlay. Age also includes scheduling delay. Each feed must complete at least 95% of planned samples with p95 age ≤250 ms. Late samples exceed the shorter 200 ms period. RSS is process memory and VRAM is sampled whole-board usage, both in MiB. Other workloads can affect timings and VRAM.

| Engine | Feeds | Seconds | Completed | Latency p50 / p95 ms | Worst p95 age ms | Late | RSS / VRAM peak | Result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| PyTorch | 1 | 20 | 100/100 | 55.32 / 122.33 | 122.60 | 0 | 1472.9 / 1404 | Pass |
| PyTorch | 2 | 20 | 200/200 | 107.50 / 133.14 | 134.32 | 0 | 1496.9 / 1555 | Pass |
| PyTorch | 4 | 20 | 400/400 | 139.11 / 178.58 | 186.87 | 3 | 1548.9 / 1755 | Pass |
| ONNX | 1 | 20 | 100/100 | 55.23 / 120.92 | 121.19 | 0 | 1717.0 / 1368 | Pass |
| ONNX | 2 | 20 | 200/200 | 103.89 / 128.17 | 133.79 | 0 | 1786.8 / 1496 | Pass |
| ONNX | 4 | 20 | 400/400 | 127.80 / 143.72 | 152.93 | 0 | 1914.7 / 2284 | Pass |
| PyTorch | 4 | 75 | 1500/1500 | 138.12 / 171.61 | 179.01 | 16 | 1552.6 / 1796 | Pass |
| ONNX | 4 | 75 | 1500/1500 | 130.48 / 157.05 | 175.10 | 29 | 1903.2 / 2284 | Pass |

All 4,400 scheduled frames were processed. In the sustained tests PyTorch had 16 late samples and ONNX had 29. Both reached 20 aggregate FPS. Observed process RSS increased by 42.9 and 83.4 MiB respectively over the two 75-second runs. Longer measurements are needed to assess steady-state memory use.

These synthetic runs exclude camera driver delays, browser rendering and long-duration operation. Keep the existing four-source limit on the tested profile. See the [runtime report](runtime.md) for earlier measurements beyond the supported limit.

## Reproduce

Run the [local checks](../README.md#local-checks) first. The following commands use only synthetic fixtures. The restart test exits a dedicated child, leaving the operator's server untouched.

```powershell
.\.venv\Scripts\python.exe -m pytest -q -W error tests/test_api.py tests/test_video_api.py tests/test_live.py tests/test_runtime.py
docker build --target parity -t safetyvision:recovery .
docker run --rm --network none --read-only --tmpfs /tmp:rw,nosuid,nodev,size=768m --cap-drop ALL --security-opt no-new-privileges safetyvision:recovery python -m pytest -q -W error -p no:cacheprovider
```

For optional GPU measurements, use the approved local checkpoint and graph. Run from the repository root with the dashboard idle. Keep the output directory private. Each live report contains individual feed counters and percentiles.

```powershell
New-Item -ItemType Directory runs/recovery-replay -ErrorAction Stop
$ErrorActionPreference='Stop'
$out=(Resolve-Path runs/recovery-replay).Path
$lab=@("--rm","--network","none","--gpus","all","--read-only","--tmpfs","/tmp:rw,nosuid,nodev,size=768m","--cap-drop","ALL","--security-opt","no-new-privileges","-e","OMP_NUM_THREADS=4","-e","MKL_NUM_THREADS=4","-e","NVIDIA_TF32_OVERRIDE=0")
foreach($file in @("runs/tuning-02/pair/yolo26s/fit/weights/best.pt","runs/onnx-02/ppe.onnx","web/public/site-demo.png")){
 $src=(Resolve-Path $file).Path
 $lab+=@("--mount","type=bind,source=$src,target=/app/$file,readonly")
}
$lab+=@("--mount","type=bind,source=$out,target=/lab")
foreach($mode in 'pytorch','onnx'){
 docker run @lab safetyvision:recovery python -m scripts.live_benchmark --runtime $mode --sources 1 2 4 --seconds 20 --batches 4 --output "/lab/$mode.json"
 if($LASTEXITCODE){throw 'Load measurement failed'}
 docker run @lab safetyvision:recovery python -m scripts.live_benchmark --runtime $mode --sources 4 --seconds 75 --batches 4 --output "/lab/$mode-sustained.json"
 if($LASTEXITCODE){throw 'Sustained measurement failed'}
}
```

Inspect each row's `passed` flag and the per-source measurements. A successful process exit indicates report generation. It does not imply a passing performance result.

## Release verification · 2026-12-30 to 2026-12-31

The [v1.0.0 installer](release.md) checks exact lengths and pinned SHA-256 digests before publishing files locally. It refuses conflicting files and checks existing installations again. The runtime invalidates cached verification on file metadata changes. The installation directory and checkout must be trusted. A digest cannot protect against someone who controls both the source and the weights or races the loader.

- The Python suite passed 400 tests, including eight installer and integrity checks. Ruff and pip check passed. Native Windows readiness reported CPU and CUDA for PyTorch.
- The dashboard build and Chrome checks passed for images, video and simulated live sources. The browser suite uses intercepted responses. Its eight-second timeout proved unreliable on a busy host, so the test now allows up to 60 seconds per action. No assertions or application limits changed.
- A clean offline installation and a repeat verification used the three release assets. In a network-isolated Linux container with the current source and read-only mounts, the CPU API processed the synthetic illustration with both PyTorch models and the small ONNX model. Each returned three people and one person to review. This checks integration on one fixture. It does not establish accuracy.
- npm audit reported no known issues. A PyPI advisory lookup for the direct Python pins, ONNX and ONNX Runtime GPU reported [GHSA-rr9w-vmjp-9cg9](https://osv.dev/vulnerability/GHSA-rr9w-vmjp-9cg9) for Pillow 13.0.0. No fixed version was listed at review time. The application has no direct calls to the affected ImageMath evaluation functions. Recheck before further distribution, upgrade when a fix is available and rerun the decoder tests. This check does not cover every transitive dependency or system library.

Keep the server local, use trusted media and apply the existing upload and concurrency limits. This was a focused defensive review. It does not certify security or workplace suitability.
