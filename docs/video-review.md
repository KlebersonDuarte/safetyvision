# MP4 review

Follow [local setup](image-review.md) from the repository root. Use one Uvicorn process and an isolated temporary directory. The Docker example mounts a 768 MiB disposable workspace. The dashboard is only for authorized local footage and human interpretation.

## Try the workflow

With the lightweight Python environment and an installed Chrome browser, use these PowerShell commands.

```powershell
.\.venv\Scripts\python.exe scripts/video_sample.py
.\.venv\Scripts\python.exe -m pytest -q -W error tests/test_video_api.py tests/test_temporal.py
npm.cmd --prefix web run build
npm.cmd --prefix web test
```

The sample helper creates `runs/video-sample.mp4` once. It repeats the synthetic app image, numbers 96 frames at 12 FPS and includes a silent AAC track. It exercises timing, a gap and audio removal. It cannot measure tracking accuracy on moving people.

1. Open [Videos](http://127.0.0.1:8765/#video). Drop the MP4 on the page or select **Upload video**. Preview locally. Select the model, device and threshold in **Settings** before processing.
2. Click **Analyze video**. Upload progress is separate from frame progress. The measured processing rate includes decoding, inference, tracking, drawing, encoding and final verification. Model startup affects the first run. Click **Cancel analysis** to discard work. No download is available for failed or cancelled jobs. Start again with the same selection.
3. After verification, play or pause the output. Use the arrows or frame slider. The frame label is one-based. The API uses zero-based indices. Frames 41–45 in the sample hide all people. Frame 46 starts a new group of temporary numbers. Switch between **Original** and **Annotated** to compare the same time.
4. Inspect the four counts for the displayed frame. Pause to expand individual tracks and inspect raw detections. No PPE verdict is produced for a people-only model. A potential absence needs explicit evidence and human review.
5. **Export MP4** retrieves the verified H.264 result without another inference pass. Exports always omit audio. The original can contain audio. Save only to an authorized destination. The browser handles naming, cancellation and final disk writes. The UI reports download initiation only.
6. Clear or replace the video to discard the server copy. Switching to Images also clears the current video review. Intentional exports and the source on disk remain untouched.

## Timing and tracking

The service accepts one H.264 video stream in an MP4 file up to 100 MiB, 60 seconds, 1920 × 1080 or portrait, 30 FPS average and 1800 frames. Multipart overhead is limited separately to 16 KiB. A local file handle and restricted demuxing prevent URL input. PyAV decodes every frame in presentation order. The first presentation timestamp becomes zero. Invalid timestamps, unexpected dimensions, corrupt frames and mismatched frame counts fail the job. Right-angle rotation is applied before inference. An odd edge is padded by one pixel for 4:2:0 encoding.

The image and video workflows share detection and PPE association. [Local recovery](video.md) matches boxes and may restore a temporary number after an isolated short gap. No face matching, cross-video identity or unique worker total. Shot cuts are not automatically detected. Crowded scenes, occlusion and cuts can split tracks or reuse an incorrect number. An isolated nested box gets a possible-duplicate hint linking to the full-body alternative. Original counts and decisions are preserved. See [tracking limits](tracking.md).

Pillow draws the boxes directly on the RGB image used for review. The exported video is reopened and decoded to verify all timestamps, duration and silent H.264 output. The player uses [displayed media timestamps](https://developer.mozilla.org/en-US/docs/Web/API/HTMLVideoElement/requestVideoFrameCallback) and the timeline for counts, with a time-update fallback on older browsers. Detailed results load only for paused frames. Stale responses are discarded.

## Local session contract

These private dashboard routes share the browser session under `/api/v1`. Swagger UI continues to expose only readiness and image inference.

| Operation | Behavior |
| --- | --- |
| POST /videos | One multipart file with the image configuration fields. Returns 202 and Location after admission. A second analysis receives 409. If the worker refuses the submission, the API returns 503 and keeps the previous completed result. |
| GET /videos/{id} | Progress, settings, timing, terminal status and sanitized errors. |
| POST /videos/{id}/cancel | Cooperatively stops between operations. If verification already committed, completion wins. |
| GET /videos/{id}/timeline and /frames/{index} | Presentation intervals and counts, then a single detailed frame with track references. |
| GET /videos/{id}/media/{kind} | Original or annotated media with single byte ranges. Only annotated media supports the download flag. |
| DELETE /videos/{id} | Clears a terminal result. Cancel an active job first. |

The worker keeps an index and compact timeline in memory. Original, output and incremental frame records use temporary handles. Admission checks for 430 MiB free space. Output and frame data have separate 192 MiB and 128 MiB budgets. Failures and cancellations close partial files. One retained result per session expires after 15 minutes of inactivity. The UI warns after 13 minutes. Session clear and shutdown release owned files. The recommended container uses a disposable temporary filesystem. A browser session is a local isolation mechanism, not user authentication.

## Checks

CI uses deterministic detections in Python with real MP4s, plus simulated upload and cancellation in Chrome. The API tests cover variable intervals, rotation, odd edges, the 60-second boundary, corrupt and unsupported input, exclusive admission, session isolation, expiry, cancellation during inference and final verification, unavailable storage and byte ranges. Repeat the manual workflow with local weights to test actual browser playback and export. Keep source media, derived clips, logs and weights outside Git.
