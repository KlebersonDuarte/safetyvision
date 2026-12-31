# SafetyVision

Local computer vision prototype for human review of helmet and high-visibility clothing evidence in images and video.

A missing detection cannot establish that equipment is absent. The project excludes worker identification, automatic enforcement and certification of compliance.

Keep private media, datasets, model weights, credentials and experiment outputs outside source control.

## Try the trained models

[Download v1.0.0](https://github.com/KlebersonDuarte/safetyvision/releases/tag/v1.0.0) · [Setup and launch instructions](docs/release.md) · [Evaluation](docs/clothing-check.md)

From the v1.0.0 checkout, run this command with Python 3.13 to install YOLO26s PPE, YOLO26n PPE and the YOLO26s ONNX export. No training or dataset download is required.

```bash
python -m scripts.install_models
```

The installer checks all three files against SHA-256 values pinned in the source. Follow the setup guide to install dependencies, build the dashboard and start the local server. Use the included synthetic scene for a first review.

**For human review only.** The released small detector flagged 24 of 64 possible clothing absences in the reserved evaluation. Its 37.5% recall fell below the 70% target.

## Hardware and implementation

The local dashboard can run on **CPU without a GPU**. In the [startup guide](docs/image-review.md), omit `--gpus all` for CPU execution. The same Linux image includes the CUDA libraries and still requires the verified local weights. The GPU check below is specific to NVIDIA CUDA.

The [ONNX Runtime comparison](docs/runtime.md) covers the exported YOLO26s detector, CPU and RTX 3060 validation, latency, memory and simulated streams. Choose PyTorch or ONNX Runtime under **Settings > Inference engine** for YOLO26s PPE in Images, Videos and Live. PyTorch is the default. Other GPU backends require compatible builds and hardware tests. Keep the service on loopback.

TypeScript and React handle browser media, interaction and rendering. Python coordinates FastAPI, validation, tracking and inference. PyTorch, ONNX Runtime, OpenCV and the FFmpeg libraries used by PyAV execute native operations. Measure the bottleneck before moving another component across a language boundary.

## Internal evaluation

The [reserved clothing check](docs/clothing-check.md) evaluated 64 additional CHVG images. The released small detector had two false alerts among 60 visibly equipped people and one unmatched alert. Precision among evaluable alerts was 24/26 (92.31%). The experimental alternative did not improve recall. Reference readings are provisional.

The [selective torso review](docs/torso-crops.md) recovered three more visible garments with split detectors on CHVG. Requiring confirmation lost 21 of 48 correct provisional flags. The exploratory suggestion rule leaves alerts unchanged and needs separate validation.

The [person detector comparison](docs/person-detectors.md) covers 300 development images. Using a separate generalist to locate people increased CHVG person recall from 48.51% to 89.93%. Provisional clothing alerts fell from 15/25 to 14/25. The application still uses the fine-tuned detector.

The [frozen YOLO26s evaluation](docs/holdout.md) passed 16 of 17 criteria and **failed overall**. It flagged 26 of 39 visible clothing absences in a provisional review, below the 70% target. The 105 held-out images cover five scene groups. This prototype requires human review.

The [clothing conflict experiment](docs/torso-conflicts.md) compares two training continuations and five ownership policies on development data. The original model and application defaults remain unchanged.

The [external clothing review](docs/external-results.md) recovered 11 of 45 provisional absences across 48 CHVG images. Person matching accounted for 27 of the 34 misses. The original policy remains in use.

## Current scope

The [image review guide](docs/image-review.md) starts the local FastAPI service and React dashboard. Upload a JPEG or PNG, inspect evidence per person, compare two runs and export an annotated still. The browser and Swagger UI use the same local image endpoint.

The [MP4 review guide](docs/video-review.md) covers upload, progress, cancellation, temporary tracks, frame inspection and verified silent export.

The [live camera guide](docs/live.md) covers independent local cameras, synthetic feeds and the 1/2/4/8 source GPU comparison. The dashboard requests camera permission only on explicit start. No live recording or audio.

The project includes an environment check, a [reproducible Construction-PPE audit](docs/dataset.md), an [annotation and augmentation exercise](docs/annotation.md) and a [local GPU baseline and pilot](docs/pilot.md). The lightweight checks use synthetic fixtures and require no weights, dataset or camera.

The [visual validation review](docs/error-review.md) compares reference boxes and pilot predictions in a local browser. Use its confusion matrix to explore false positives, missed objects and class substitutions.

The [resolution comparison](docs/resolutions.md) pairs each reference across 640 and 960, compares GPU latency and memory, and isolates an optional contrast experiment.

The [SAHI experiment](docs/sahi.md) tests overlapping tiles against a full 960 pass. Explore recovered and lost matches, false positives, throughput and the cost of processing small regions.

The [full fine-tuning guide](docs/fine-tuning.md) covers sequential YOLO26s and YOLO26n training, live curves, checkpoint recovery, per-class validation and matched GPU benchmarks.

The [threshold and selective SAHI study](docs/calibration.md) reviews YOLO26s errors, fits per-class confidence limits by scene group and measures small-object recovery and latency.

The [torso visibility audit](docs/torso-review.md) examines disputed no_vest labels, defines inconclusive reviews and compares person-guided crops with full-frame inference and selective SAHI.

The [person-level PPE review](docs/association.md) links evidence to head and torso regions, screens visibility and compares full-frame and ROI decisions against separate local review ledgers.

The [pose comparison](docs/pose.md) tests landmark-guided head and torso regions against fixed geometry with paired CUDA timing, fallback counts and local visual comparisons.

The [ownership study](docs/ownership.md) tests competing links, cumulative overlap and pose disagreement on difficult scenes. Its offline viewer shows both withheld cues and lost decisions.

The [instance segmentation experiment](docs/segmentation.md) compares both geometry policies with person masks. Inspect cue coverage, paired decisions, synchronized latency and peak GPU memory in the offline report.

The [selective segmentation study](docs/selective.md) tests when to request masks, flags possible external obstructions and measures the precision and cost of retained links.

The [offline video experiment](docs/video.md) compares temporary box tracking with short recovery, measures uninterrupted PPE evidence and renders a schematic replay without source pixels.

The [tracking comparison](docs/tracking.md) tests nested person boxes, ByteTrack and BoT-SORT on the same clips with temporary IDs and an interpolated reference sample.

The [defensive verification report](docs/defensive-verification.md) covers stalled feeds, upload interruptions, process restart, video retention and the measured four-source limit.

## Local checks

Use Python 3.13 and Node.js 24. From the repository root in PowerShell, create an isolated environment and run the same lightweight checks as CI. If the Windows launcher does not list Python 3.13, replace the first line with `& "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe" -m venv .venv` for a per-user installation. Skip that line when reusing an existing environment.

```powershell
py -3.13 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install --only-binary=:all: -r requirements/checks.txt
& $python -m pip check
& $python -m ruff check .
& $python -m ruff format --check .
& $python -m pytest -q -W error
npm.cmd --prefix web ci --ignore-scripts
npm.cmd --prefix web run build
npm.cmd --prefix web test
```

The web test uses an installed Chrome browser and a simulated service. The media tests encode and decode four synthetic frames with irregular timestamps, check order and verify rejection of a corrupted MP4. They run entirely in memory.

## Optional NVIDIA CUDA check

Use a compatible NVIDIA driver and Docker with Linux GPU support. The initial build downloads several gigabytes of dependencies. The checks run offline without host file mounts.

```powershell
docker build -t safetyvision:setup .
docker run --rm --network none --gpus all safetyvision:setup
docker run --rm --network none safetyvision:setup python -m pytest -q -p no:cacheprovider
```

The GPU probe must report a CUDA device, a finite mixed-precision convolution, a parameter update and the expected torchvision suppression result. It exits with a failure if CUDA is unavailable. This is a smoke test, not a model accuracy or camera throughput benchmark.

For native CUDA 13.0 installations, use the project environment above and install PyTorch first.

```powershell
& $python -m pip install --no-cache-dir -r requirements/cuda.txt
& $python -m pip install --no-cache-dir -r requirements/local.txt
& $python -m pip check
& $python scripts/check_cuda.py
```

If Windows Application Control blocks a native PyTorch DLL, leave the security policy enabled and use the Docker checks. If Docker cannot see the device, verify GPU access in Docker Desktop and the host driver before installing anything else.

## License

The project source is licensed under [GNU AGPL version 3](LICENSE). Third-party software, models and datasets retain their own terms. See the [Ultralytics license](https://www.ultralytics.com/license) before redistribution or deployment.
