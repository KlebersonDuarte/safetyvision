import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event

import pytest
from fastapi.testclient import TestClient
from starlette.requests import ClientDisconnect, Request
from test_api import DETECT, LOCAL, ORIGIN, READY, SESSION, Fixture, file, picture

from safetyvision import live
from safetyvision.api import PREFIX, create_app
from safetyvision.live import Profile

LIVE = PREFIX + "/live"


class Detector(Fixture):
    def start(self):
        self.devices = ["cuda", "cpu"]
        self.batches = []

    def predict_many(self, images, configs):
        self.batches.append(len(images))
        return [self.predict(im, c) for im, c in zip(images, configs, strict=True)]


def login(client):
    client.headers["X-Request-Token"] = client.post(SESSION).json()["token"]


@pytest.fixture
def lab(tmp_path):
    engine = Detector()
    app = create_app(engine, tmp_path, Profile(2, 2, 5))
    with TestClient(app, base_url=ORIGIN, headers=LOCAL) as client:
        login(client)
        yield client, engine


def start(client, **params):
    response = client.post(LIVE, params=params)
    assert response.status_code == 201, response.text
    return LIVE + "/" + response.json()["live_id"]


def frame(client, path, seq=0, rev=1, data=None, **options):
    return client.post(
        path + "/frames",
        params=dict(sequence=seq, capture_us=seq * 200000, revision=rev, **options),
        content=picture(kind="JPEG") if data is None else data,
        headers={"content-type": "image/jpeg"},
    )


def test_exclusive_admission_and_limits(lab):
    client, _ = lab
    a = start(client)
    assert client.get(READY).json()["available_live_slots"] == 1
    assert client.post(DETECT, files=file()).status_code == 409
    assert client.post(PREFIX + "/videos").status_code == 409
    assert client.post(LIVE, params={"device": "cpu"}).json()["code"] == "incompatible_profile"
    b = start(client)
    assert client.post(LIVE).json()["code"] == "source_limit"
    assert client.get(READY).json()["busy_mode"] == "live"
    assert client.delete(a).status_code == client.delete(a).status_code == 204
    assert frame(client, a).status_code == 404
    assert frame(client, b).status_code == 200
    assert client.delete(SESSION).status_code == 204
    login(client)
    assert client.post(DETECT, files=file()).status_code == 200
    assert client.get(READY).json()["available_live_slots"] == 2


def test_revision_and_stale_frame(lab):
    client, _ = lab
    path = start(client)
    invalid = frame(client, path, confidence_min="nan")
    assert invalid.status_code == 422 and invalid.json()["revision"] == 1
    first = frame(client, path, confidence_min=0.95).json()
    assert first["config"]["revision"] == first["frame"]["config_revision"] == 2
    assert first["frame"]["people_count"] == 0
    assert frame(client, path, 1).status_code == 409
    assert frame(client, path, 0, 2).status_code == 409
    next_frame = frame(client, path, 5, 2, confidence_min=0.2).json()
    assert next_frame["frame"]["frame_index"] == next_frame["sequence"] == 5
    assert next_frame["capture_us"] == next_frame["frame"]["presentation_us"] == 1000000
    assert next_frame["frame"]["people_count"] == 1
    assert next_frame["config"]["revision"] == 3


def test_session_boundary(lab):
    client, _ = lab
    a = start(client)
    client.cookies.clear()
    login(client)
    assert frame(client, a).status_code == 404
    assert client.delete(a).status_code == 204
    assert client.get(READY).json()["available_live_slots"] == 1
    assert client.post(LIVE, headers={"X-Request-Token": ""}).status_code == 403
    assert client.post(LIVE, params={"url": "example"}).status_code == 422


@pytest.mark.parametrize("fps", ["0", "6", "1.2", "-1"])
def test_target(lab, fps):
    client, _ = lab
    assert client.post(LIVE, params={"target_fps": fps}).status_code == 422


def test_batch_ownership_and_isolated_invalid_source(lab, monkeypatch):
    client, engine = lab
    monkeypatch.setattr(live, "DEADLINE", 0.2)
    a, b = start(client), start(client, confidence_min=1)
    barrier = Barrier(2)

    def submit(path):
        barrier.wait(3)
        return frame(client, path).json()

    with ThreadPoolExecutor(2) as pool:
        first, second = pool.map(submit, [a, b])
    assert engine.batches == [2]
    assert first["frame"]["people_count"] == 1 and second["frame"]["people_count"] == 0
    for path, row in [(a, first), (b, second)]:
        assert path.endswith(row["live_id"]) and row["frame"]["run_id"] == row["live_id"]
    monkeypatch.setattr(live, "DEADLINE", 0.003)
    assert frame(client, b, 1, data=picture()).status_code == 415
    assert frame(client, b, 1, data=picture((961, 640), "JPEG")).status_code == 413
    for i in range(1, 5):
        assert frame(client, a, i).status_code == 200
    assert frame(client, b, 1).status_code == 200


def test_stop_when_busy_and_rapid_producer(lab):
    client, engine = lab
    started, finish = Event(), Event()
    original = engine.predict_many

    def slow(*args):
        started.set()
        finish.wait(4)
        return original(*args)

    engine.predict_many = slow
    a = start(client)
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(frame, client, a)
        try:
            assert started.wait(3)
            assert frame(client, a, 1).status_code == 409
            assert client.delete(a).status_code == 204
            assert client.post(DETECT, files=file()).status_code == 409
        finally:
            finish.set()
        assert pending.result().status_code == 404
    assert frame(client, start(client)).status_code == 200


def test_idle_feed_expires_while_other_stays_active(lab, monkeypatch):
    client, _ = lab
    clock = live.time.monotonic()

    class Clock:
        @staticmethod
        def monotonic():
            return clock

    a, b = start(client), start(client)
    monkeypatch.setattr(live, "time", Clock)
    clock += 22
    assert frame(client, b).status_code == 200
    clock += 10
    assert frame(client, a).status_code == 404
    assert frame(client, b, 1).status_code == 200
    assert start(client) != a


def test_profile_is_limited_to_measured_gpu_and_weights():
    engine = Detector()
    engine.start()
    status = engine.ready(False)
    assert live.measured_profile(status).capacity == 1
    status["gpu"] = "NVIDIA GeForce RTX 3060"
    assert live.measured_profile(status).capacity == 4
    status["models"][0]["version"] = "other"
    assert live.measured_profile(status).capacity == 1


def test_inference_error_releases_source(lab):
    client, engine = lab
    path = start(client)
    predict = engine.predict_many

    def fail(*args):
        raise RuntimeError("private data")

    engine.predict_many = fail
    error = frame(client, path)
    assert error.status_code == 500 and "private data" not in error.text
    engine.predict_many = predict
    assert frame(client, path, 1).status_code == 200


def test_onnx_admission_and_batch_isolation(lab, monkeypatch):
    client, engine = lab
    engine.onnx_devices = ["cuda"]
    monkeypatch.setattr(engine, "_verified", lambda *_: True)
    path = start(client, runtime="onnx")
    assert client.post(LIVE, params={"runtime": "pytorch"}).json()["code"] == "incompatible_profile"
    assert client.post(LIVE, params={"runtime": "onnx"}).json()["code"] == "source_limit"
    result = frame(client, path).json()
    assert result["config"]["runtime"] == "onnx"
    assert result["queue_ms"] >= 0 and result["batch_decode_ms"] >= 0
    assert client.delete(path).status_code == 204
    assert start(client, runtime="pytorch") != path


def test_onnx_capacity_requires_measured_catalog(monkeypatch):
    engine = Detector()
    engine.start()
    engine.onnx_devices = ["cpu", "cuda"]
    monkeypatch.setattr(engine, "_verified", lambda *_: True)
    status = engine.ready(False)
    status["gpu"] = "NVIDIA GeForce RTX 3060"
    assert live.measured_profile(status).onnx_capacity == 4
    status["models"][0]["runtime_digests"]["onnx"] = "unverified"
    assert live.measured_profile(status).onnx_capacity == 1


def test_interrupted_frame_keeps_sequence_and_revision(lab, monkeypatch):
    client, engine = lab
    path = start(client)

    async def disconnect(self):
        yield b"partial"
        raise ClientDisconnect()

    with monkeypatch.context() as patch:
        patch.setattr(Request, "stream", disconnect)
        response = frame(client, path, confidence_min=0.9)
    assert response.status_code == 400 and response.json()["revision"] == 1
    assert engine.batches == []
    retry = frame(client, path)
    assert retry.status_code == 200 and retry.json()["config"]["revision"] == 1


def test_stalled_transfer_does_not_block_other_source(lab, monkeypatch):
    client, _ = lab
    slow, healthy = start(client), start(client)
    entered, release = Event(), Event()
    original = Request.stream

    async def pause(self):
        if self.url.path == slow + "/frames":
            entered.set()
            assert await asyncio.to_thread(release.wait, 4)
        async for chunk in original(self):
            yield chunk

    monkeypatch.setattr(Request, "stream", pause)
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(frame, client, slow)
        try:
            assert entered.wait(3)
            for seq in range(3):
                result = frame(client, healthy, seq).json()
                assert healthy.endswith(result["live_id"]) and result["sequence"] == seq
            assert not pending.done()
            assert client.delete(slow).status_code == 204
        finally:
            release.set()
        assert pending.result().status_code == 404
    replacement = start(client)
    assert replacement != slow and frame(client, replacement).status_code == 200
    assert frame(client, healthy, 3).status_code == 200
