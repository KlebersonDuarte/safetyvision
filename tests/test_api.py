from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from threading import Event

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from safetyvision.api import PREFIX, create_app
from safetyvision.association import Detection
from safetyvision.images import MAX_BYTES, MAX_PIXELS, Problem, decode
from safetyvision.inference import CATALOG, Engine

LOCAL = {"X-SafetyVision": "local"}
DETECT = PREFIX + "/detect"
READY = PREFIX + "/ready"
SESSION = PREFIX + "/session"
ORIGIN = "http://127.0.0.1:8765"


def picture(size=(200, 300), kind="PNG", **kwargs):
    buf = BytesIO()
    Image.new("RGB", size, "white").save(buf, kind, **kwargs)
    return buf.getvalue()


def file(data=None):
    return {"file": ("private.png", picture() if data is None else data, "image/png")}


class Fixture(Engine):
    available = True
    calls = 0

    def start(self):
        self.devices = ["cpu"]

    def valid(self, key):
        return self.available

    def predict(self, image, config):
        self.calls += 1
        boxes = [
            Detection("person", 0.90, (20, 20, 130, 270)),
            Detection("helmet", 0.25, (50, 21, 90, 60)),
        ]
        if config["model_id"].endswith("coco"):
            boxes = boxes[:1]
        return [d for d in boxes if d.score >= config["confidence_min"]]


@pytest.fixture
def service(tmp_path):
    engine = Fixture()
    with TestClient(create_app(engine, tmp_path), base_url=ORIGIN, headers=LOCAL) as client:
        yield client, engine


def test_schema_and_ready_recovery(service):
    client, engine = service
    assert set(client.get("/openapi.json").json()["paths"]) == {DETECT, READY}
    assert "/swagger/swagger-ui-bundle.js" in client.get("/docs").text
    engine.available = False
    assert client.get(READY).status_code == 503
    assert client.post(DETECT, files=file()).status_code == 503
    engine.available = True
    assert client.get(READY).json()["defaults"]["device"] == "cpu"
    assert client.post(DETECT, files=file()).status_code == 200


def test_threshold_person_only_and_privacy(service):
    client, _ = service

    def run(**settings):
        r = client.post(DETECT, files=file(), data=settings)
        assert r.status_code == 200, r.text
        assert r.headers["cache-control"] == "no-store" and "private.png" not in r.text
        return r.json()["frame"]

    a = run(confidence_min=0.25)
    assert [d["score"] for d in a["detections"]] == [0.9, 0.25]
    assert a["people_count"] == 1 and a["counts"]["flagged_people"] == 0
    assert len(run(confidence_min=0.250001)["detections"]) == 1
    assert run(confidence_min=1)["counts"]["possible_missing_items"] == 0
    b = run(model_id="yolo26n-coco")
    assert b["capability"] == "person_only" and b["reviews"] is b["counts"] is None
    assert a["run_id"] != b["run_id"]


def test_browser_safeguards(service):
    client, engine = service
    for extra in (
        {"Origin": "http://outside.example"},
        {"Host": "outside.example"},
        {"X-SafetyVision": ""},
        {"Origin": ORIGIN},
    ):
        assert client.post(DETECT, headers=extra, files=file()).status_code == 403
    assert client.options(DETECT).status_code == 403
    assert engine.calls == 0
    r = client.post(SESSION, headers={"origin": ORIGIN})
    assert "HttpOnly" in r.headers["set-cookie"]
    assert client.post(DETECT, files=file()).status_code == 403
    headers = {"Origin": ORIGIN, "X-Request-Token": r.json()["token"]}
    assert client.post(DETECT, headers=headers, files=file()).status_code == 200
    assert client.delete(SESSION, headers=headers).status_code == 204
    assert client.delete(SESSION, headers=headers).status_code == 204


@pytest.mark.parametrize(
    ("options", "status"),
    [
        ({"model_id": "https://example.org/model.pt"}, 422),
        ({"runtime": "unknown"}, 422),
        ({"device": "cuda"}, 503),
        ({"confidence_min": "nan"}, 422),
        ({"confidence_min": "inf"}, 422),
        ({"confidence_min": "-0.01"}, 422),
        ({"confidence_min": "1.01"}, 422),
        ({"url": "example"}, 400),
    ],
)
def test_settings(service, options, status):
    client, engine = service
    response = client.post(DETECT, files=file(), data=options)
    assert response.status_code == status and engine.calls == 0


def test_upload_failures(service):
    client, engine = service
    for files, status in [
        (file(b""), 422),
        (file(b"not an image"), 415),
        (file(picture()[:37]), 422),
        (file(picture(kind="JPEG")), 415),
        ([("file", ("a", b"a")), ("file", ("b", b"b"))], 400),
        ({"extra": ("a", b"a")}, 400),
        (file(b"x" * (MAX_BYTES + 1)), 413),
    ]:
        assert client.post(DETECT, files=files).status_code == status
    assert client.post(DETECT, content=b"abc").status_code == 415
    assert (
        client.post(
            DETECT, content=b"x", headers={"content-type": "multipart/form-data"}
        ).status_code
        == 400
    )
    assert engine.calls == 0


def test_limits_and_orientation(service):
    client, _ = service
    jpeg = picture(kind="JPEG")
    padded = jpeg[:-2] + b"\xff" * (MAX_BYTES - len(jpeg)) + jpeg[-2:]
    assert client.post(DETECT, files={"file": ("a.jpg", padded, "image/jpeg")}).status_code == 200
    exif = Image.Exif()
    exif[274] = 6
    oriented, _ = decode(picture(kind="JPEG", exif=exif), "image/jpeg")
    assert oriented.size == (300, 200) and not oriented.info
    assert decode(picture((5000, 4000)), "image/png")[0].width == 5000
    with pytest.raises(Problem) as error:
        decode(picture((MAX_PIXELS + 1, 1)), "image/png")
    assert error.value.status == 413


def test_busy_failure_and_recovery(service):
    client, engine = service
    start, finish = Event(), Event()
    predict = engine.predict

    def fail(*args):
        start.set()
        finish.wait(timeout=5)
        raise RuntimeError("private detail")

    engine.predict = fail
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(client.post, DETECT, files=file())
        assert start.wait(timeout=3)
        assert client.get(READY).json()["busy_mode"] == "image"
        assert client.post(DETECT, files=file()).status_code == 409
        finish.set()
        response = pending.result()
    assert response.status_code == 500 and "private detail" not in response.text
    engine.predict = predict
    assert client.post(DETECT, files=file()).status_code == 200


def test_chunked_upload_and_truncated_file(service):
    client, engine = service
    header = {"content-type": "multipart/form-data; boundary=chunk"}
    start = (
        b'--chunk\r\nContent-Disposition: form-data; name="file"; filename="image"\r\n'
        b"Content-Type: image/png\r\n\r\n"
    )
    end = b"\r\n--chunk--\r\n"
    for chunks, status in [
        ([start, picture()], 400),
        ([start, b"x" * MAX_BYTES, b"y" * 16384, end], 413),
        ([start, picture(), end], 200),
    ]:
        assert client.post(DETECT, headers=header, content=iter(chunks)).status_code == status
    assert engine.calls == 1


def test_animated_png_is_rejected_before_inference(service):
    client, engine = service
    data = picture(save_all=True, append_images=[Image.new("RGB", (200, 300), "black")])
    assert client.post(DETECT, files=file(data)).status_code == 422
    assert engine.calls == 0


def test_changed_model_is_unavailable(tmp_path):
    engine = Engine(tmp_path)
    engine.devices = ["cpu"]
    path = tmp_path / CATALOG["yolo26s-ppe"][0]
    path.parent.mkdir(parents=True)
    path.write_bytes(b"invalid")
    assert not engine.ready(False)["ready"]
