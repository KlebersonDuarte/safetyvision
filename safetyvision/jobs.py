"""Session-owned video jobs with one inference slot shared with still images."""

import asyncio
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import UTC, datetime, timedelta
from shutil import disk_usage
from tempfile import TemporaryFile, gettempdir
from threading import Event, RLock
from uuid import uuid4

from fastapi import APIRouter, Request, Response
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from safetyvision import video
from safetyvision.images import Problem, read_form
from safetyvision.inference import provider, settings

TTL = 900
ACTIVE = {"running", "finalizing", "cancelling"}
MIB = 1024**2


def unavailable():
    return Problem(404, "result_unavailable", "This video is unavailable or has expired.")


def workspace():
    return Problem(503, "workspace_unavailable", "Temporary video storage is unavailable.")


class Cancelled(Exception):
    pass


class Job:
    def __init__(self, upload, info, model, config):
        self.job_id = uuid4().hex
        self.run_id = uuid4().hex
        self.info = info
        self.model = model
        self.config = config
        self.started = time.monotonic()
        self.started_at = datetime.now(UTC)
        self.finished = None
        self.touched = self.started
        self.stop = Event()
        self.state = "running"
        self.error = None
        self.index = []
        self.timeline = []
        self.lock = RLock()
        with ExitStack() as stack:
            self.original = upload.file
            self.annotated = stack.enter_context(TemporaryFile())
            self.results = stack.enter_context(TemporaryFile())
            stack.callback(self.original.close)
            self.files = stack.pop_all()

    def check(self):
        if self.stop.is_set():
            raise Cancelled()

    def append(self, frame, pts):
        raw = json.dumps(frame, separators=(",", ":"), allow_nan=False).encode()
        offset = self.results.tell()
        if offset + len(raw) > 128 * MIB or self.annotated.tell() > 192 * MIB:
            raise workspace()
        self.results.write(raw)
        stamp = frame["presentation_us"]
        with self.lock:
            if self.timeline:
                self.timeline[-1]["duration_us"] = stamp - self.timeline[-1]["presentation_us"]
            self.index.append((offset, len(raw), pts))
            self.timeline.append(
                dict(
                    frame_index=frame["frame_index"],
                    presentation_us=stamp,
                    duration_us=self.info["duration_us"] - stamp,
                    people_count=frame["people_count"],
                    counts=frame["counts"],
                )
            )

    def finalizing(self):
        with self.lock:
            self.check()
            self.state = "finalizing"
            self.results.flush()
            self.annotated.flush()
            if os.fstat(self.annotated.fileno()).st_size > 192 * MIB:
                raise workspace()

    def cancel(self):
        with self.lock:
            if self.state == "cancelled":
                return 200
            if self.state not in ACTIVE:
                raise Problem(409, "already_completed", "This video has already finished.")
            self.stop.set()
            self.state = "cancelling"
            return 202

    def snapshot(self):
        with self.lock:
            n = len(self.timeline)
            now = time.monotonic()
            elapsed = (self.finished or now) - self.started
            return dict(
                job_id=self.job_id,
                run_id=self.run_id,
                state=self.state,
                config=self.config,
                model_version=self.model["version"],
                artifact_digest=self.model["artifact_digest"],
                provider=provider(self.config),
                tracker="local-recovery-v1",
                codec="h264",
                audio_exported=False,
                started_at=self.started_at,
                processed_frames=n,
                last_presentation_us=self.timeline[-1]["presentation_us"] if n else None,
                processing_fps=round(n / max(0.001, elapsed), 2),
                error=self.error,
                expires_at=datetime.now(UTC) + timedelta(seconds=TTL + self.touched - now)
                if self.finished
                else None,
                **self.info,
            )

    def close(self):
        with self.lock:
            if self.state in ACTIVE:
                self.cancel()
            else:
                self.files.close()

    def require_output(self):
        if self.state != "completed":
            raise Problem(409, "result_not_ready", "Only completed videos can be reviewed.")


def byte_range(header, total):
    if header is None:
        return 0, total
    match = re.fullmatch(r"bytes=([0-9]{0,15})-([0-9]{0,15})", header)
    if match:
        start, end = match.groups()
        if start:
            lo = int(start)
            hi = min(total, int(end) + 1) if end else total
        else:
            lo, hi = max(0, total - int(end or 0)), total
        if lo < hi:
            return lo, hi
    return None


def media_response(job, kind, request, download):
    if kind not in ("original", "annotated") or (download and kind != "annotated"):
        raise unavailable()
    with job.lock:
        job.require_output()
        file = job.original if kind == "original" else job.annotated
        total = file.seek(0, os.SEEK_END)
    header = request.headers.get("range")
    span = byte_range(header, total)
    if not span:
        return Response(status_code=416, headers={"Content-Range": f"bytes */{total}"})
    lo, hi = span
    headers = {"Accept-Ranges": "bytes", "Content-Length": str(hi - lo)}
    if header:
        headers["Content-Range"] = f"bytes {lo}-{hi - 1}/{total}"
    if download:
        headers["Content-Disposition"] = 'attachment; filename="safetyvision-review.mp4"'

    def chunks():
        pos = lo
        while pos < hi:
            with job.lock:
                if file.closed:
                    return
                file.seek(pos)
                part = file.read(min(hi - pos, 256 * 1024))
            if not part:
                return
            pos += len(part)
            yield part

    return StreamingResponse(
        chunks(), status_code=206 if header else 200, headers=headers, media_type="video/mp4"
    )


class Videos:
    """Registry operations run on the event loop. Only rendering runs on the worker."""

    def __init__(self, engine, slot):
        self.engine = engine
        self.slot = slot
        self.jobs = {}
        self.busy = False
        self.uploading = None
        self.worker = ThreadPoolExecutor(max_workers=1)

    def clear(self, owner):
        if self.uploading == owner:
            self.uploading = None
        job = self.jobs.pop(owner, None)
        if job:
            job.close()

    def expire(self):
        now = time.monotonic()
        for owner, job in list(self.jobs.items()):
            if job.state not in ACTIVE and now - job.touched >= TTL:
                self.jobs.pop(owner).close()

    async def sweep(self):
        while True:
            await asyncio.sleep(5)
            self.expire()

    def shutdown(self):
        for owner in list(self.jobs):
            self.clear(owner)
        self.worker.shutdown(wait=True)

    def run(self, job):
        error = None
        try:
            video.render(job, self.engine)
        except Cancelled:
            pass
        except Problem as exc:
            error = exc
        except OSError:
            error = workspace()
        except Exception:
            error = Problem(500, "encoding_failed", "Video processing or verification failed.")
        finally:
            with job.lock:
                try:
                    if job.stop.is_set() or error:
                        job.files.close()
                finally:
                    if job.stop.is_set():
                        job.state = "cancelled"
                    elif error:
                        job.state = "failed"
                        job.error = dict(
                            code=error.code,
                            message=error.message,
                            retryable=error.status >= 500,
                            request_id=uuid4().hex,
                        )
                    else:
                        job.state = "completed"
                    job.finished = job.touched = time.monotonic()
                    self.busy = False
                    self.slot.release()

    def router(self, cookie, verify):
        router = APIRouter(prefix="/videos", include_in_schema=False)

        def session(request):
            owner = request.cookies.get(cookie)
            if not owner:
                raise unavailable()
            if request.method != "GET":
                verify(request)
            return owner

        def find(request, job_id):
            self.expire()
            job = self.jobs.get(session(request))
            if not job or job.job_id != job_id:
                raise unavailable()
            job.touched = time.monotonic()
            return job

        @router.post("", status_code=202)
        async def submit(request: Request, response: Response):
            owner = session(request)
            if not self.slot.acquire(blocking=False):
                raise Problem(409, "analysis_busy", "An analysis is already running.")
            self.busy = True
            self.uploading = owner
            upload = None
            handed_off = False
            try:
                self.expire()
                if disk_usage(gettempdir()).free < 430 * MIB:
                    raise workspace()
                async with asyncio.timeout(120):
                    upload, options = await read_form(request, video.MAX_BYTES)
                model, config = settings(options, await run_in_threadpool(self.engine.ready, True))
                # PyAV cannot reliably probe an in-memory spool with a null file name.
                await run_in_threadpool(upload.file.rollover)
                info = await run_in_threadpool(video.probe, upload.file, upload.content_type)
                if await request.is_disconnected() or self.uploading != owner:
                    raise Problem(400, "malformed_request", "Upload interrupted.")
                self.expire()
                job = Job(upload, info, model, config)
                try:
                    self.worker.submit(self.run, job)
                except RuntimeError:
                    job.files.close()
                    raise Problem(
                        503, "worker_unavailable", "Video processing is unavailable. Retry shortly."
                    ) from None
                handed_off = True
                previous = self.jobs.get(owner)
                self.jobs[owner] = job
                if previous:
                    previous.close()
                response.headers["Location"] = f"{request.url.path}/{job.job_id}"
                return job.snapshot()
            except TimeoutError:
                raise Problem(400, "malformed_request", "The upload timed out.") from None
            except OSError:
                raise workspace() from None
            finally:
                self.uploading = None
                if not handed_off:
                    self.busy = False
                    self.slot.release()
                    if upload:
                        await upload.close()

        @router.get("/{job_id}")
        async def status(request: Request, job_id: str):
            return find(request, job_id).snapshot()

        @router.post("/{job_id}/cancel")
        async def cancel(request: Request, response: Response, job_id: str):
            job = find(request, job_id)
            response.status_code = job.cancel()
            return job.snapshot()

        @router.delete("/{job_id}", status_code=204)
        async def discard(request: Request, job_id: str):
            job = find(request, job_id)
            if job.state in ACTIVE:
                raise Problem(409, "analysis_busy", "Cancel the video first.")
            self.clear(session(request))

        @router.get("/{job_id}/timeline")
        async def timeline(request: Request, job_id: str):
            job = find(request, job_id)
            job.require_output()
            return job.timeline

        @router.get("/{job_id}/frames/{index}")
        async def frame(request: Request, job_id: str, index: str):
            job = find(request, job_id)
            job.require_output()
            if not re.fullmatch("[0-9]{1,4}", index) or int(index) >= len(job.index):
                raise unavailable()
            offset, length, _ = job.index[int(index)]
            job.results.seek(offset)
            data = json.loads(job.results.read(length))
            data["duration_us"] = job.timeline[int(index)]["duration_us"]
            return data

        @router.get("/{job_id}/media/{kind}")
        async def media(request: Request, job_id: str, kind: str, download: bool = False):
            return media_response(find(request, job_id), kind, request, download)

        return router
