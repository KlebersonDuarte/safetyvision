# Local image review

Use one trusted computer and one Uvicorn process. The dashboard, Swagger UI, fonts and API share a single HTTP origin on loopback. This prototype has no account system. Do not expose it to a network or use it for automatic decisions about workers.

## Start from the repository root

Use Python 3.13, Node.js 24 and Docker with Linux containers. The [installer](release.md) retrieves the trained weights and optional baseline. GPU access is optional. See the [runtime measurements](runtime.md) for tested configurations. The catalog in `safetyvision/model_files.py` pins each relative path, SHA-256 digest and capability. A fresh clone has no weights. Independently trained models can differ even with the same settings. Review their provenance, class map and results before maintaining a new catalog entry. Never load untrusted checkpoints.

Run these PowerShell commands. Remove unavailable model paths from the mount list if necessary. At least one verified model is required for inference. For CPU only, omit `--gpus all` and choose the CPU device.

```powershell
py -3.13 -m scripts.install_models --baseline
if ($LASTEXITCODE) { throw "Model installation failed" }
npm.cmd --prefix web ci --ignore-scripts --no-audit --no-fund
npm.cmd --prefix web run build
docker build --target parity -t safetyvision:live .
$ErrorActionPreference="Stop"
$mounts=@()
foreach($file in @("weights/yolo26n.pt","runs/tuning-02/pair/yolo26s/fit/weights/best.pt","runs/tuning-02/pair/yolo26n/fit/weights/best.pt","web/dist")){
 $src=(Resolve-Path $file).Path
 $mounts+=@("--mount","type=bind,source=$src,target=/app/$file,readonly")
}
$graph="runs/onnx-02/ppe.onnx"
if (Test-Path -LiteralPath $graph -PathType Leaf) {
 $src=(Resolve-Path $graph).Path
 $mounts+=@("--mount","type=bind,source=$src,target=/app/$graph,readonly")
}
docker run --rm --detach --name safetyvision-review --gpus all -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e NVIDIA_TF32_OVERRIDE=0 --read-only --tmpfs /tmp:rw,nosuid,nodev,size=768m --cap-drop ALL --security-opt no-new-privileges -p 127.0.0.1:8765:8765 @mounts safetyvision:live python -m uvicorn safetyvision.api:app --host 0.0.0.0 --port 8765 --no-access-log --no-proxy-headers
```

The optional ONNX engine requires both the verified YOLO26s PPE checkpoint and its exact local graph. A new export may have a different digest. Validate it independently before updating the catalog. For a PyTorch-only image build with `--target runtime` and skip the graph mount.

Wait for startup, then open [Image analysis](http://127.0.0.1:8765/). Only the synthetic app sample runs automatically. Select **Upload image** or drop one file. Check the preview and click **Analyze image**. The initial request for a model or device includes loading time.

- Switch between **Original** and **Annotated**. Toggle box classes using the legend. Select a person by box or keyboard-accessible list entry. Numbers follow left-to-right order in this result only.
- **Flagged only** filters the review list. **All detections** includes the per-equipment counts, raw labels, pixel coordinates and scores. Raw cues can remain unassigned. A detection of an uncovered body region needs a clear owner and adequate visibility before it can trigger a review.
- **Settings** changes the model, inference engine, device and inclusive score threshold. Applying settings after a completed review runs the same image again. **Previous** and **Latest** retain two results for this image in browser memory. Switching to a new image or clearing the preview discards them. Clearing during processing stops the browser from accepting a late result. An already running GPU call may finish before the slot becomes free.
- **Export PNG** asks the browser to download all annotated layers, independent of the current filters. The longest edge is limited to 2400 pixels. The image includes a review notice. The browser chooses the save location and handles conflicts. A download starting does not guarantee a successful disk write.

The bundled construction scene in `web/public/site-demo.png` was generated with OpenAI image generation for this UI. It contains no dataset frames. On this sample the local YOLO26s PPE checkpoint at 0.25 on CUDA returned three people, three linked helmets, two linked garments and one person to review. These counts demonstrate the workflow. They do not estimate accuracy.

## Local API

Open [Swagger UI](http://127.0.0.1:8765/docs), expand **GET /api/v1/ready**, select **Try it out** and **Execute**. Check available devices and model IDs. Expand **POST /api/v1/detect**, select **Try it out**, choose the sample file, select an available model and device, select a supported runtime and set confidence to 0.25, then select **Execute**. The page supplies browser verification headers. Swagger UI is third-party software bundled locally following [FastAPI's self-hosting guide](https://fastapi.tiangolo.com/how-to/custom-docs-ui-assets/).

Direct clients without cookies or a browser origin send the custom header shown here. Browser sessions use an HttpOnly SameSite cookie and a verification token. Neither mechanism provides user authentication. No remote paths, URLs or weights are accepted.

```powershell
curl.exe -sS http://127.0.0.1:8765/api/v1/ready
curl.exe -sS -H "X-SafetyVision: local" -F "file=@web/public/site-demo.png" -F "device=cuda" -F "runtime=pytorch" -F "confidence_min=0.25" -F "model_id=yolo26s-ppe" http://127.0.0.1:8765/api/v1/detect
```

The file must be one complete, non-animated JPEG or PNG up to 10 MiB and 20 million pixels. The multipart envelope has a separate 16 KiB allowance and the upload timeout is 30 seconds. Orientation is applied before inference, transparent pixels are composited over white and the model uses a 960 pixel input setting. The adapter checks the actual execution device. The default is the first available model in catalog order and CUDA when available. Explicit unavailable selections fail.

| Request or result | Interpretation |
| --- | --- |
| 200 with a PPE model | Inspect `config`, `provider`, `artifact_digest`, `frame.detections`, `frame.reviews`, `frame.counts` and `frame.timings`. Box coordinates are left, top, right and bottom in oriented image pixels. Evidence IDs reference the detection array. Timings exclude upload, response encoding and browser rendering. |
| 200 with empty PPE output | On the sample at confidence 1, people and item counts are zero and reviews are empty. |
| 200 with `yolo26n-coco` | Only people are evaluated. Both reviews and PPE counts are null. |
| 400, 403, 413, 415 or 422 | Correct malformed forms, origin or session, byte or pixel limit, media format or invalid image and settings. For example, a score above 1 returns `invalid_settings`. |
| 409, 500 or 503 | A second simultaneous analysis gets `analysis_busy` immediately. Retry failed inference or restore the unavailable device or model. GET readiness separately returns a catalog with reasons when unavailable. |

Detection errors include `code`, `message`, `retryable` and an opaque `request_id`. Detection confidence is a model score. Missing evidence alone cannot produce a possible absence. Inadequate visibility or competing evidence may be inconclusive. Counts are linked assessments per equipment type. One flagged person can have multiple items to review.

## Verification and boundaries

Run the [local checks](../README.md#local-checks). Browser checks use Chrome with intercepted API responses and the built app. The Python suite uses an injected synthetic detector. For real inference compare the same sample via the dashboard, Swagger UI and curl with identical settings. The Docker command mounts only approved weights and the built site read-only. Uploads are bounded in memory and no result database, image archive or remote inference service is used. Intentional downloads remain on the operator's computer.

Keep a single process to enforce exclusive file processing across images and [MP4 reviews](video-review.md). Still images remain in memory. Video files use temporary storage. [Live sources](live.md) reserve the same worker capacity until stopped. Stop the local container after the demonstration with `docker stop safetyvision-review`.
