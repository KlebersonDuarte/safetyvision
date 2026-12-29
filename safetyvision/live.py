"""Bounded per-source admission and a single fair inference worker."""

import asyncio
import math
import time
from collections import deque
from dataclasses import dataclass, field
from uuid import uuid4

from fastapi import APIRouter, Request
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect

from safetyvision.images import MAX_BYTES, Problem, decode
from safetyvision.inference import ONNX_DIGEST, assessment, provider, settings

LEASE = 30
DEADLINE = 0.008


@dataclass(frozen=True)
class Profile:
    capacity: int = 1
    batch: int = 1
    fps: int = 5
    onnx_capacity: int = 1

    @property
    def slots(self):
        return max(self.capacity, self.onnx_capacity)


def measured_profile(status):
    tested = any(
        model["available"]
        and model["model_id"] == "yolo26s-ppe"
        and model["version"] == "a603ef53c398"
        and "cuda" in model["devices"]
        for model in status["models"]
    )
    if tested and status["gpu"] == "NVIDIA GeForce RTX 3060":
        eligible = any(
            model["model_id"] == "yolo26s-ppe"
            and model["runtime_digests"].get("onnx") == ONNX_DIGEST
            and "cuda" in model["runtime_devices"].get("onnx", [])
            for model in status["models"]
        )
        return Profile(capacity=4, batch=4, fps=5, onnx_capacity=4 if eligible else 1)
    return Profile()


@dataclass
class Source:
    owner: str
    model: dict
    config: dict
    fps: int
    uid: str = field(default_factory=lambda: uuid4().hex)
    touched: float = field(default_factory=time.monotonic)
    sequence: int = -1
    stamp: int = -1
    busy: bool = False
    stopped: bool = False
    completed: deque = field(default_factory=deque)


@dataclass
class Work:
    feed: Source
    data: bytes
    seq: int
    stamp: int
    config: dict
    start: float
    future: asyncio.Future
    queued_at: float = field(default_factory=time.monotonic)


def gone():
    return Problem(404, "source_unavailable", "Camera stopped or expired. Start it again.")


def conflict():
    return Problem(409, "analysis_busy", "Another analysis is in progress.")


def invalid():
    return Problem(422, "invalid_settings", "Check the live frame, settings and target rate.")


def integer(value):
    if not value or len(value) > 15 or not value.isascii() or not value.isdecimal():
        raise invalid()
    return int(value)


def parameters(request, allowed):
    params = request.query_params
    if len(params.multi_items()) != len(params) or set(params) - allowed:
        raise invalid()
    return dict(params)


async def jpeg(request):
    if request.headers.get("content-type") != "image/jpeg":
        raise Problem(415, "unsupported_format", "Live analysis requires a JPEG frame.")
    size = request.headers.get("content-length")
    data = bytearray()
    if size and integer(size) > MAX_BYTES:
        raise Problem(413, "byte_limit", "Frame exceeds 10 MiB.")
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_BYTES:
            raise Problem(413, "byte_limit", "Frame exceeds 10 MiB.")
        data.extend(chunk)
    return bytes(data)


class Live:
    def __init__(self, engine, slot, profile):
        self.engine = engine
        self.slot = slot
        self.feeds = {}
        self.configure(profile)
        self.closed = False

    def configure(self, profile):
        self.profile = profile
        self.queue = asyncio.Queue(maxsize=profile.slots)

    def expire(self):
        now = time.monotonic()
        for feed in list(self.feeds.values()):
            if not feed.busy and now - feed.touched >= LEASE:
                self.stop(feed)

    def stop(self, feed):
        feed.stopped = True
        if not feed.busy and self.feeds.pop(feed.uid, None) and not self.feeds:
            self.slot.release()

    def clear(self, owner):
        for feed in list(self.feeds.values()):
            if feed.owner == owner:
                self.stop(feed)

    def release(self, feed):
        feed.busy = False
        feed.touched = time.monotonic()
        if feed.stopped:
            self.stop(feed)

    def describe(self, status):
        self.expire()
        if self.feeds:
            status["busy_mode"] = "live"
        maximum = self.capacity(status["defaults"])
        if self.feeds:
            maximum = self.capacity(next(iter(self.feeds.values())).config)
        status["max_live_sources"] = maximum
        status["available_live_slots"] = (
            maximum - len(self.feeds)
            if status["ready"] and (self.feeds or not self.slot.locked())
            else 0
        )
        status["limits"].update(
            live_target_fps=self.profile.fps,
            live_pytorch_sources=self.profile.capacity,
            live_onnx_sources=self.profile.onnx_capacity,
            live_batch=self.profile.batch,
            live_lease_seconds=LEASE,
        )

    def capacity(self, config):
        if config["device"] == "cuda" and config["model_id"] == "yolo26s-ppe":
            return (
                self.profile.onnx_capacity if config["runtime"] == "onnx" else self.profile.capacity
            )
        return 1

    def admit(self, owner, options):
        self.expire()
        fps = integer(options.pop("target_fps", str(self.profile.fps)))
        if not 1 <= fps <= self.profile.fps:
            raise invalid()
        model, config = settings(options, self.engine.ready(True))
        if self.closed:
            raise conflict()
        if self.feeds:
            other = next(iter(self.feeds.values())).config
            if any(config[k] != other[k] for k in ("model_id", "device", "runtime")):
                raise Problem(
                    409, "incompatible_profile", "Use the active model, runtime and device."
                )
            if len(self.feeds) >= self.capacity(config):
                raise Problem(409, "source_limit", "No camera slots available.")
        elif not self.slot.acquire(blocking=False):
            raise conflict()
        feed = Source(owner, model, config, fps)
        self.feeds[feed.uid] = feed
        return dict(
            live_id=feed.uid,
            config=config,
            target_fps=fps,
            lease_seconds=LEASE,
            model_version=model["version"],
            artifact_digest=model["artifact_digest"],
            provider=provider(config),
            max_live_sources=self.capacity(config),
        )

    def process(self, batch):
        decoding = time.monotonic()
        images = []
        valid = []
        results = {}
        for work in batch:
            try:
                image, _ = decode(work.data, "image/jpeg")
                if self.capacity(work.config) > 1 and (image.width > 960 or image.height > 640):
                    raise Problem(413, "pixel_limit", "Use a live frame up to 960 × 640.")
                images.append(image)
                valid.append(work)
            except Problem as error:
                results[work.feed.uid] = error
        if valid:
            prepared = time.monotonic()
            predictions = self.engine.predict_many(images, [w.config for w in valid])
            inferred = time.monotonic()
            for work, image, boxes in zip(valid, images, predictions, strict=True):
                feed = work.feed
                results[feed.uid] = dict(
                    live_id=feed.uid,
                    sequence=work.seq,
                    capture_us=work.stamp,
                    config=work.config,
                    batch_size=len(valid),
                    queue_ms=(decoding - work.queued_at) * 1000,
                    batch_decode_ms=(prepared - decoding) * 1000,
                    frame=assessment(
                        image,
                        boxes,
                        feed.model,
                        work.config,
                        feed.uid,
                        work.start,
                        prepared,
                        inferred,
                        work.seq,
                        work.stamp,
                    ),
                )
        return results

    def finish(self, work, result):
        feed = work.feed
        now = time.monotonic()
        if feed.stopped:
            result = gone()
        if not isinstance(result, Problem):
            feed.sequence = work.seq
            feed.stamp = work.stamp
            feed.config = work.config
            feed.completed.append(now)
            while len(feed.completed) > 1 and now - feed.completed[0] > 3:
                feed.completed.popleft()
            result["processed_fps"] = (
                (len(feed.completed) - 1) / (now - feed.completed[0])
                if len(feed.completed) > 1
                else 0
            )
            result["service_ms"] = (now - work.start) * 1000
        self.release(feed)
        if not work.future.done():
            work.future.set_result(result)

    async def serve(self):
        # One outstanding request per feed makes FIFO a rotation among ready sources.
        while True:
            try:
                first = await asyncio.wait_for(self.queue.get(), timeout=1)
            except TimeoutError:
                self.expire()
                if self.closed and not self.feeds:
                    return
                continue
            batch = [first]
            until = time.monotonic() + DEADLINE
            while len(batch) < min(self.profile.batch, len(self.feeds)):
                try:
                    batch.append(await asyncio.wait_for(self.queue.get(), until - time.monotonic()))
                except TimeoutError:
                    break
            active = [w for w in batch if not w.feed.stopped]
            try:
                results = await run_in_threadpool(self.process, active) if active else {}
            except Problem as error:
                results = {w.feed.uid: error for w in active}
            except Exception:
                results = {
                    w.feed.uid: Problem(500, "inference_failed", "Live inference failed.")
                    for w in active
                }
            for work in batch:
                self.finish(work, results.get(work.feed.uid, gone()))
                self.queue.task_done()
            self.expire()
            if self.closed and not self.feeds:
                return
            del first, work, active, batch, results

    async def submit(self, feed, request):
        if feed.busy:
            raise conflict()
        params = parameters(request, {"sequence", "capture_us", "revision", "confidence_min"})
        seq = integer(params.get("sequence"))
        stamp = integer(params.get("capture_us"))
        config = feed.config
        if (
            integer(params.get("revision")) != config["revision"]
            or seq <= feed.sequence
            or stamp <= feed.stamp
        ):
            raise Problem(
                409, "stale_revision", "Discard this frame and check the source revision."
            )
        if "confidence_min" in params:
            try:
                score = float(params["confidence_min"])
            except ValueError:
                raise invalid() from None
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise invalid()
            if score != config["confidence_min"]:
                config = dict(config, confidence_min=score, revision=config["revision"] + 1)
        feed.busy = True
        queued = False
        start = time.monotonic()
        try:
            async with asyncio.timeout(5):
                data = await jpeg(request)
            if feed.stopped:
                raise gone()
            future = asyncio.get_running_loop().create_future()
            self.queue.put_nowait(Work(feed, data, seq, stamp, config, start, future))
            queued = True
            result = await asyncio.shield(future)
            if isinstance(result, Problem):
                raise result
            return result
        except ClientDisconnect:
            raise Problem(400, "malformed_request", "Frame transfer interrupted.") from None
        except TimeoutError:
            raise Problem(400, "malformed_request", "Frame transfer timed out.") from None
        finally:
            if not queued:
                self.release(feed)

    def router(self, cookie, verify):
        router = APIRouter(prefix="/live", include_in_schema=False)

        def owner(request):
            verify(request)
            if not request.cookies.get(cookie):
                raise gone()
            return request.cookies[cookie]

        @router.post("", status_code=201)
        async def start(request: Request):
            return self.admit(
                owner(request),
                parameters(
                    request, {"target_fps", "device", "model_id", "runtime", "confidence_min"}
                ),
            )

        @router.post("/{uid}/frames")
        async def frame(request: Request, uid: str):
            self.expire()
            user = owner(request)
            feed = self.feeds.get(uid)
            if not feed or feed.owner != user or feed.stopped:
                raise gone()
            try:
                return await self.submit(feed, request)
            except Problem as error:
                raise_with_revision = Problem(error.status, error.code, error.message)
                raise_with_revision.revision = feed.config["revision"]
                raise raise_with_revision from None

        @router.delete("/{uid}", status_code=204)
        async def stop(request: Request, uid: str):
            user = owner(request)
            feed = self.feeds.get(uid)
            if feed and feed.owner == user:
                self.stop(feed)

        return router
