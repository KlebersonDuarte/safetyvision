import hashlib
import io
import os

import pytest

from safetyvision.images import Problem
from safetyvision.inference import CATALOG, Engine
from scripts import install_models as installer

DATA = b"synthetic model"
MODEL = (
    "sample.pt",
    "models/example.pt",
    hashlib.sha256(DATA).hexdigest(),
    len(DATA),
    "https://example.invalid",
)


def test_offline_install_preserves_existing_files(tmp_path, monkeypatch):
    monkeypatch.setattr(installer, "download", lambda url: pytest.fail("Unexpected network"))
    source = tmp_path / MODEL[0]
    target = tmp_path / MODEL[1]
    source.write_bytes(DATA)
    assert installer.install(tmp_path, MODEL, tmp_path) == "Installed"
    assert target.read_bytes() == DATA
    assert installer.install(tmp_path, MODEL) == "Verified"
    target.write_bytes(b"different")
    with pytest.raises(ValueError):
        installer.install(tmp_path, MODEL, tmp_path)
    assert target.read_bytes() == b"different"


@pytest.mark.parametrize("data", [DATA[:-1], DATA * 3, b"X" * len(DATA)])
def test_bad_download_leaves_no_model_or_temp_file(tmp_path, monkeypatch, data):
    monkeypatch.setattr(installer, "download", lambda url: io.BytesIO(data))
    with pytest.raises(ValueError):
        installer.install(tmp_path, MODEL)
    assert not list((tmp_path / "models").iterdir())


def test_interrupted_transfer_is_discarded(tmp_path, monkeypatch):
    class Disconnect(io.BytesIO):
        def read(self, n):
            if self.tell():
                raise OSError("Disconnected")
            return super().read(3)

    monkeypatch.setattr(installer, "download", lambda url: Disconnect(DATA))
    with pytest.raises(OSError, match="Disconnected"):
        installer.install(tmp_path, MODEL)
    assert not list((tmp_path / "models").iterdir())


def test_offline_installer_rejects_outside_path(tmp_path):
    with pytest.raises(ValueError, match="link"):
        installer.install(tmp_path, ("x", "../x", "invalid", 1, "https://example.invalid"))


def test_insecure_redirect_is_rejected(monkeypatch):
    response = io.BytesIO(DATA)
    response.url = "http://example.invalid/model"
    monkeypatch.setattr(installer, "urlopen", lambda *a, **k: response)
    with pytest.raises(ValueError, match="Insecure"):
        installer.download("https://example.invalid/model")
    assert response.closed


def test_load_rechecks_bytes_even_if_readiness_metadata_is_unchanged(tmp_path, monkeypatch):
    key = "yolo26s-ppe"
    monkeypatch.setitem(CATALOG, key, ("local.pt", MODEL[2], "ppe"))
    model = tmp_path / "local.pt"
    model.write_bytes(DATA)
    stamp = model.stat()
    engine = Engine(tmp_path)
    engine.factory = lambda _: pytest.fail("Must not deserialize changed bytes")
    assert engine.valid(key)
    model.write_bytes(b"X" * len(DATA))
    os.utime(model, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    with pytest.raises(Problem):
        engine.predict(None, dict(model_id=key, runtime="pytorch", device="cpu"))
