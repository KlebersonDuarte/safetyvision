import multiprocessing
import os
import tempfile
import time
from fractions import Fraction
from io import BytesIO
from threading import Event

import av
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from starlette.requests import ClientDisconnect, Request
from test_api import DETECT, LOCAL, ORIGIN, READY, SESSION, Fixture, file

from safetyvision import jobs, video
from safetyvision.api import COOKIE, PREFIX, create_app

VIDEOS = PREFIX + "/videos"


def clip(times=(0, 40, 100, 140), rate=25, size=(320, 300), rotation=0, codec="libx264"):
    buf = BytesIO()
    with av.open(buf, "w", format="mp4") as output:
        stream = output.add_stream(codec, rate=rate)
        stream.cctx.width, stream.cctx.height = size
        stream.cctx.pix_fmt = "yuv420p" if not any(n % 2 for n in size) else "yuv444p"
        stream.cctx.time_base = Fraction(1, 1000)
        stream.cctx.max_b_frames = 0
        if rotation:
            stream.set_display_rotation(rotation)
        for i, t in enumerate(times):
            frame = av.VideoFrame.from_image(Image.new("RGB", size, (30 + i * 30, 90, 100)))
            frame.pts = t
            frame.time_base = stream.cctx.time_base
            output.mux(stream.encode(frame))
        output.mux(stream.encode())
    return buf.getvalue()


@pytest.fixture
def app(tmp_path):
    engine = Fixture()
    with TestClient(create_app(engine, tmp_path), base_url=ORIGIN, headers=LOCAL) as client:
        session = client.post(SESSION, headers={"origin": ORIGIN})
        client.headers["X-Request-Token"] = session.json()["token"]
        yield client, engine


def send(client, data=None, **options):
    return client.post(
        VIDEOS,
        files={"file": ("private.mp4", clip() if data is None else data, "video/mp4")},
        data=options,
    )


def start(client, data=None, **options):
    r = send(client, data, **options)
    assert r.status_code == 202, r.text
    assert "private" not in r.text
    return r.headers["location"]


def wait(client, url, state="completed"):
    for _ in range(200):
        value = client.get(url).json()
        if value["state"] not in jobs.ACTIVE:
            assert value["state"] == state, value
            return value
        time.sleep(0.02)
    pytest.fail("Video processing timed out")


def test_review_irregular_clip_and_ranges(app):
    client, engine = app
    original = clip()
    url = start(client, original)
    job = wait(client, url)
    assert job["processed_frames"] == engine.calls == 4
    assert job["duration_us"] == 180000
    assert job["processing_fps"] > 0 and job["expires_at"]
    timeline = client.get(url + "/timeline").json()
    assert [row["duration_us"] for row in timeline] == [40000, 60000, 40000, 40000]
    for i, row in enumerate(timeline):
        frame = client.get(f"{url}/frames/{i}").json()
        assert frame["presentation_us"] == row["presentation_us"]
        assert frame["tracks"][0]["track"] == 1
        assert frame["counts"] == row["counts"]
        for stage in ("decode_ms", "overlay_ms", "encode_ms"):
            assert frame["timings"][stage] >= 0
        assert frame["run_id"] == job["run_id"]
    assert client.get(url + "/frames/4").status_code == 404
    assert client.post(url + "/cancel").status_code == 409
    media = url + "/media/annotated"
    export = client.get(media + "?download=true")
    assert "attachment" in export.headers["content-disposition"]
    assert export.headers["cache-control"] == "no-store"
    with av.open(BytesIO(export.content)) as verified:
        assert not verified.streams.audio
        assert [round(f.pts * f.time_base * 1000) for f in verified.decode(video=0)] == [
            0,
            40,
            100,
            140,
        ]
    for header, part in [
        ("bytes=2-10", export.content[2:11]),
        ("bytes=-8", export.content[-8:]),
        ("bytes=40-", export.content[40:]),
    ]:
        response = client.get(media, headers={"range": header})
        assert response.status_code == 206 and response.content == part
    assert client.get(media, headers={"range": "bytes=4-2"}).status_code == 416
    assert client.get(url + "/media/original").content == original
    assert client.get(url + "/media/original?download=true").status_code == 404
    assert client.delete(url).status_code == 204
    assert client.get(media).status_code == 404


def test_cancel_during_inference_and_reuse(app):
    client, engine = app
    entered, release = Event(), Event()
    predict = engine.predict

    def slow(*args):
        entered.set()
        release.wait(5)
        return predict(*args)

    engine.predict = slow
    url = start(client)
    try:
        assert entered.wait(3)
        assert client.get(READY).json()["busy_mode"] == "video"
        assert client.post(DETECT, files=file()).status_code == 409
        assert send(client).status_code == 409
        assert client.delete(url).status_code == 409
        assert client.post(url + "/cancel").status_code == 202
        assert client.get(url + "/media/annotated").status_code == 409
    finally:
        release.set()
    wait(client, url, "cancelled")
    assert client.post(url + "/cancel").status_code == 200
    assert client.post(DETECT, files=file()).status_code == 200
    new = start(client, model_id="yolo26n-coco")
    wait(client, new)
    assert client.get(url).status_code == 404
    data = client.get(new + "/frames/0").json()
    assert data["counts"] is None and data["tracks"][0]["track"] == 1


def test_invalid_admission_and_recovery(app):
    client, engine = app
    for data, status in [
        (b"bad", 415),
        (clip()[:35], 422),
        (clip(codec="mpeg4"), 415),
        (clip(times=(0, 25, 50), rate=40), 422),
        (clip(times=(0, 60000)), 422),
        (clip(size=(1922, 100)), 422),
    ]:
        assert send(client, data).status_code == status
    assert send(client, device="cuda").status_code == 503
    assert engine.calls == 0
    wait(client, start(client))


def test_session_isolation_and_logout(app):
    client, _ = app
    url = start(client)
    wait(client, url)
    cookie = client.cookies.get("sv_session")
    client.cookies.clear()
    assert client.get(url).status_code == 404
    assert send(client).status_code == 404
    client.post(SESSION)
    assert client.get(url + "/timeline").status_code == 404
    assert client.get(url + "/media/annotated").status_code == 404
    assert client.post(url + "/cancel").status_code == 403
    client.cookies.clear()
    client.cookies.set("sv_session", cookie)
    assert client.delete(SESSION).status_code == 204
    assert client.get(url).status_code == 404


def test_failure_is_terminal_and_expires(app, monkeypatch):
    client, engine = app

    def fail(*args):
        raise RuntimeError("private detail")

    engine.predict = fail
    url = start(client)
    result = wait(client, url, "failed")
    assert "private" not in str(result) and result["error"]["code"]
    assert client.get(url + "/media/annotated").status_code == 409
    monkeypatch.setattr(jobs, "TTL", 0)
    assert client.get(url).status_code == 404


def test_rotation_and_odd_edges(app):
    client, _ = app
    url = start(client, clip(size=(321, 301), rotation=90))
    wait(client, url)
    frame = client.get(url + "/frames/0").json()
    assert (frame["width_px"], frame["height_px"]) == (301, 321)
    with av.open(BytesIO(client.get(url + "/media/annotated").content)) as verified:
        first = next(verified.decode(video=0))
        assert (first.width, first.height) == (302, 322)


def test_cancel_before_commit(app, monkeypatch):
    client, _ = app
    entered, release = Event(), Event()
    render = video.render

    def paused(*args):
        render(*args)
        entered.set()
        release.wait(4)

    monkeypatch.setattr(video, "render", paused)
    url = start(client)
    try:
        assert entered.wait(3)
        assert client.get(url).json()["state"] == "finalizing"
        assert client.post(url + "/cancel").status_code == 202
    finally:
        release.set()
    wait(client, url, "cancelled")
    assert client.get(url + "/timeline").status_code == 409


def test_expiry_and_space_check(app, monkeypatch):
    client, _ = app
    url = start(client)
    wait(client, url)
    monkeypatch.setattr(jobs, "TTL", 0)
    assert client.get(url + "/media/annotated").status_code == 404
    monkeypatch.setattr(jobs, "disk_usage", lambda path: type("Space", (), {"free": 0}))
    assert send(client).status_code == 503
    assert client.post(DETECT, files=file()).status_code == 200


def test_video_byte_limit_and_bad_input(app, monkeypatch):
    client, engine = app
    data = clip()
    monkeypatch.setattr(video, "MAX_BYTES", len(data))
    assert send(client, data + b"x").status_code == 413
    assert send(client, data, confidence_min="nan").status_code == 422
    assert engine.calls == 0
    wait(client, start(client, data))


def test_verified_one_minute_clip_and_portrait_boundary(app):
    client, _ = app
    job = wait(client, start(client, clip(times=(0, 59960), size=(1080, 1920))))
    assert job["duration_us"] == 60_000_000


def test_truncation_never_yields_partial_media(app, monkeypatch):
    client, _ = app
    probe = video.probe

    def overstate(*args):
        info = probe(*args)
        info["expected_frames"] += 1
        return info

    monkeypatch.setattr(video, "probe", overstate)
    url = start(client)
    assert wait(client, url, "failed")["error"]["code"] == "invalid_media"
    assert client.get(url + "/media/annotated").status_code == 409


def test_nested_track_keeps_original_evidence():
    frame = {
        "tracks": [{"track": 9, "person_detection_id": 0}, {"track": 5, "person_detection_id": 1}],
        "detections": [{"box": (10, 0, 90, 100)}, {"box": (0, 0, 100, 300)}],
        "people_count": 2,
    }
    video.flag_overlaps(frame)
    assert frame["tracks"][0]["possible_duplicate_of"] == 5
    assert "possible_duplicate_of" not in frame["tracks"][1]
    assert frame["people_count"] == len(frame["detections"]) == 2


@pytest.mark.parametrize("path", [DETECT, VIDEOS])
def test_interrupted_file_upload(app, path, monkeypatch):
    client, engine = app

    async def disconnect(self):
        yield b"--test\r\n"
        raise ClientDisconnect()

    with monkeypatch.context() as patch:
        patch.setattr(Request, "stream", disconnect)
        response = client.post(
            path, headers={"content-type": "multipart/form-data; boundary=test"}, content=b""
        )
    assert response.status_code == 400
    assert response.json()["code"] == "malformed_request"
    assert engine.calls == 0
    assert client.post(DETECT, files=file()).status_code == 200


def test_rejected_worker_preserves_previous_result(app, monkeypatch, caplog):
    client, _ = app
    previous = start(client)
    wait(client, previous)
    rejected = []
    submit = jobs.ThreadPoolExecutor.submit

    def refuse(self, fn, *args, **kwargs):
        if isinstance(getattr(fn, "__self__", None), jobs.Videos):
            rejected.append(args[0])
            raise RuntimeError("synthetic worker detail")
        return submit(self, fn, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(jobs.ThreadPoolExecutor, "submit", refuse)
        response = send(client)
    assert response.status_code == 503 and response.json()["retryable"]
    assert "synthetic worker detail" not in response.text + caplog.text
    assert "private.mp4" not in response.text + caplog.text
    (job,) = rejected
    assert job.original.closed and job.annotated.closed and job.results.closed
    assert client.get(previous + "/media/annotated").status_code == 200
    assert client.get(READY).json()["busy_mode"] is None
    wait(client, start(client))
    assert client.get(previous).status_code == 404


def test_storage_failure_releases_partial_files(app, monkeypatch, caplog):
    client, _ = app
    failed = []

    def fail(job, engine):
        failed.append(job)
        job.annotated.write(b"partial")
        raise OSError("synthetic storage detail")

    with monkeypatch.context() as patch:
        patch.setattr(video, "render", fail)
        url = start(client)
        status = wait(client, url, "failed")
    assert status["error"]["code"] == "workspace_unavailable"
    assert "synthetic storage detail" not in str(status) + caplog.text
    (job,) = failed
    assert job.original.closed and job.annotated.closed and job.results.closed
    assert client.get(url + "/media/annotated").status_code == 409
    wait(client, start(client))


def test_session_clear_during_video(app, monkeypatch):
    client, _ = app
    entered, release = Event(), Event()
    active = []

    def pause(job, engine):
        active.append(job)
        entered.set()
        release.wait(5)
        job.check()

    with monkeypatch.context() as patch:
        patch.setattr(video, "render", pause)
        url = start(client)
        try:
            assert entered.wait(3)
            assert client.delete(SESSION).status_code == 204
            assert client.get(url).status_code == 404
            assert active[0].stop.is_set()
            assert client.get(READY).json()["busy_mode"] == "video"
        finally:
            release.set()
    for _ in range(100):
        if not client.get(READY).json()["busy_mode"]:
            break
        time.sleep(0.02)
    (job,) = active
    assert job.original.closed and job.annotated.closed and job.results.closed
    client.headers["X-Request-Token"] = client.post(SESSION).json()["token"]
    wait(client, start(client))


def crash_during_review(workspace, pipe):
    # Only the spawned test process exits without running the application shutdown hooks.
    tempfile.tempdir = str(workspace)
    engine = Fixture()
    entered = Event()
    hold = Event()
    predict = engine.predict

    def pause(*args):
        if engine.calls == 2:
            entered.set()
            hold.wait(10)
        return predict(*args)

    engine.predict = pause
    with TestClient(create_app(engine, workspace), base_url=ORIGIN, headers=LOCAL) as client:
        token = client.post(SESSION).json()["token"]
        client.headers["X-Request-Token"] = token
        url = start(client)
        assert entered.wait(5)
        assert client.get(url).json()["processed_frames"] == 2
        pipe.send((url, client.cookies.get(COOKIE), token))
        pipe.close()
        os._exit(73)


def test_process_restart_discards_interrupted_review(tmp_path):
    context = multiprocessing.get_context("spawn")
    reader, writer = context.Pipe(duplex=False)
    with reader, writer:
        child = context.Process(target=crash_during_review, args=(tmp_path, writer))
        child.start()
        writer.close()
        child.join(30)
        assert child.exitcode == 73
        url, cookie, token = reader.recv()
        child.close()
    assert not list(tmp_path.iterdir())
    with TestClient(create_app(Fixture(), tmp_path), base_url=ORIGIN, headers=LOCAL) as client:
        client.cookies.set(COOKIE, cookie, domain="127.0.0.1", path=PREFIX)
        client.headers["X-Request-Token"] = token
        assert client.get(READY).json()["busy_mode"] is None
        assert client.get(url).status_code == 404
        assert client.get(url + "/media/annotated").status_code == 404
        assert send(client).status_code == 403
        client.headers["X-Request-Token"] = client.post(SESSION).json()["token"]
        wait(client, start(client))


def test_video_expiry_is_independent_per_session(app, monkeypatch):
    client, _ = app
    # Use an exactly representable origin so two advances reach the TTL boundary.
    clock = 1000.0

    class Clock:
        @staticmethod
        def monotonic():
            return clock

    monkeypatch.setattr(jobs, "time", Clock)
    first = start(client)
    wait(client, first)
    owner = client.cookies.get(COOKIE)
    clock += jobs.TTL - 10
    client.cookies.clear()
    client.headers["X-Request-Token"] = client.post(SESSION).json()["token"]
    second = start(client)
    wait(client, second)
    other = client.cookies.get(COOKIE)
    clock += 10
    client.cookies.clear()
    client.cookies.set(COOKIE, owner)
    assert client.get(first).status_code == 404
    assert client.get(first + "/media/original").status_code == 404
    client.cookies.clear()
    client.cookies.set(COOKIE, other)
    assert client.get(second + "/media/annotated").status_code == 200
    assert client.delete(SESSION).status_code == 204
