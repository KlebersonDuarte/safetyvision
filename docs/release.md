# Run the trained models

The [v1.0.0 release](https://github.com/KlebersonDuarte/safetyvision/releases/tag/v1.0.0) ships the two trained checkpoints and the corresponding small ONNX export outside Git. Use the versioned source with its pinned checksums. No training, dataset, cloud account or GPU is required for image inference. The optional development studies require separate local data. Keep model files in the dedicated paths created by the installer.

## Windows quick start

Use a trusted local computer with Python 3.13, Node.js 24 and Git. The following PowerShell commands start a single CPU server. The first installation requires internet access and space for PyTorch. Stop on any failed command.

```powershell
git clone --branch v1.0.0 --depth 1 https://github.com/KlebersonDuarte/safetyvision.git
Set-Location safetyvision
py -3.13 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m scripts.install_models
& $py -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 torchvision==0.29.1
& $py -m pip install --only-binary=:all: -r requirements/local.txt
& $py -m pip check
npm.cmd --prefix web ci --ignore-scripts --no-audit --no-fund
npm.cmd --prefix web run build
& $py -m uvicorn safetyvision.api:app --host 127.0.0.1 --port 8765 --no-access-log --no-proxy-headers
```

For native CPU ONNX inference install `onnxruntime==1.32.0` into that environment before starting the server. To use NVIDIA CUDA, follow the [GPU instructions](../README.md#local-checks). For Docker, install the artifacts at the repository root and use the [container guide](image-review.md). Docker Desktop must be running. Leave Windows security controls enabled.

## Linux CPU quick start

Use Python 3.13 and Node.js 24 on Linux x86-64. Run these commands in the versioned checkout.

```bash
python3.13 -m venv .venv
.venv/bin/python -m scripts.install_models
.venv/bin/python -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 torchvision==0.29.1
.venv/bin/python -m pip install --only-binary=:all: -r requirements/local.txt
.venv/bin/python -m pip check
npm --prefix web ci --ignore-scripts --no-audit --no-fund
npm --prefix web run build
.venv/bin/python -m uvicorn safetyvision.api:app --host 127.0.0.1 --port 8765 --no-access-log --no-proxy-headers
```

## Verify the application

Open [the dashboard](http://127.0.0.1:8765/). The included construction illustration is synthetic. Check the boxes and per-person evidence, then switch between the small and nano checkpoints in Settings. With the optional runtime installed, select the small model and ONNX. Use only authorized media. See the [video](video-review.md) and [camera](live.md) guides. No camera is needed for the simulation.

In [Swagger UI](http://127.0.0.1:8765/docs), expand **GET /api/v1/ready**, choose **Try it out** and **Execute**. Verify the PPE models are available. Then expand **POST /api/v1/detect**, choose **Try it out**, upload `web/public/site-demo.png`, select `yolo26s-ppe`, CPU, PyTorch and confidence 0.25, and execute. Inspect the frame, person count and per-person reasons. The bundled Swagger UI handles the local browser session. For direct checks, open a second PowerShell terminal at the repository root.

```powershell
curl.exe -fsS http://127.0.0.1:8765/api/v1/ready
curl.exe -fsS -H "X-SafetyVision: local" -F "file=@web/public/site-demo.png" -F "device=cpu" -F "runtime=pytorch" -F "confidence_min=0.25" -F "model_id=yolo26s-ppe" http://127.0.0.1:8765/api/v1/detect
```

## Artifacts and trust

| File | Use | Bytes |
|---|---|---:|
| yolo26s-ppe.pt | Default PPE model | 20,332,165 |
| yolo26n-ppe.pt | Smaller PPE model | 5,469,829 |
| yolo26s-ppe.onnx | Optional small model graph | 37,977,009 |

The three assets total about 61 MiB. Run `python -m scripts.install_models --baseline` to also fetch the unmodified person-only YOLO26n from Ultralytics. For offline installation, copy the three release files into one directory and run `python -m scripts.install_models --from-dir PATH`. If you include `--baseline` offline, supply the original `yolo26n.pt` as well. The installer uses the standard library. It checks file length and SHA-256, writes in the destination directory and refuses to replace existing files. A second invocation verifies an existing installation. Use NTFS on Windows or a filesystem supporting hard links on Linux. Keep a trusted checkout and do not accept a replacement digest from an unknown download source. If a file differs, preserve it and install in a clean checkout.

The [catalog](../safetyvision/model_files.py) and [source license](../LICENSE) accompany the release. The installer never opens a checkpoint with PyTorch. The application checks the model before loading. Use a trusted local directory with no untrusted writers and only trusted model sources. This verification does not authenticate a compromised checkout. Do not deploy on a shared or public network. See [defensive verification](defensive-verification.md).

## Provenance and limitations

The source and the released fine-tuned models use [GNU AGPL-3.0](../LICENSE). Based on [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/) and [Ultralytics 8.4.251](https://pypi.org/project/ultralytics/8.4.251/). The [training process](fine-tuning.md) adapted both detectors in December 2026 to person, helmet, vest, no_helmet and no_vest. See the [export procedure](runtime.md) for ONNX.

The Ultralytics team supplied [Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe/), November 2026 edition, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Training used [filtered and renumbered classes, clipping and reviewed scene splits](dataset.md). No training or evaluation images are included in the model release. No endorsement is implied.

The [internal acceptance check](holdout.md) failed. In the [reserved clothing check](clothing-check.md), the current model raised 24 correct flags for 64 possible absences and two false flags on 60 visibly equipped people. One additional flag could not be matched to a reference person. Evaluable precision was 24/26 (92.31%). Recall was 37.5%, below the predeclared 70% target. The reference readings were provisional. Show these limits with demonstrations. The model is unsuitable for automatic worker decisions.
