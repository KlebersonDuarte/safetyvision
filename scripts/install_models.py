"""Install the published SafetyVision models with the Python standard library."""

import argparse
import hashlib
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from safetyvision.model_files import CATALOG, ONNX_DIGEST, ONNX_PATH

RELEASE = "https://github.com/KlebersonDuarte/safetyvision/releases/download/v1.0.0"
BASELINE = "https://github.com/ultralytics/assets/releases/download/v8.4.0"
# Public file name, destination, SHA-256, exact byte count, source.
MODELS = (
    ("yolo26s-ppe.pt", *CATALOG["yolo26s-ppe"][:2], 20_332_165, RELEASE),
    ("yolo26n-ppe.pt", *CATALOG["yolo26n-ppe"][:2], 5_469_829, RELEASE),
    ("yolo26s-ppe.onnx", ONNX_PATH, ONNX_DIGEST, 37_977_009, RELEASE),
    ("yolo26n.pt", *CATALOG["yolo26n-coco"][:2], 5_544_453, BASELINE),
)


def verify(path, size, digest):
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"Unexpected size for {path.name}")
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected checksum for {path.name}")


def download(url):
    request = Request(url, headers={"User-Agent": "SafetyVision-model-installer/1"})
    response = urlopen(request, timeout=90)
    if not response.url.startswith("https://"):
        response.close()
        raise ValueError("Insecure model source")
    return response


def install(root, model, source=None):
    name, relative, digest, size, base = model
    target = root / relative
    if (
        Path(relative).is_absolute()
        or ".." in Path(relative).parts
        or target.resolve() != root.resolve() / relative
        or target.is_symlink()
    ):
        raise ValueError("Unexpected link in model destination")
    if target.exists():
        verify(target, size, digest)
        return "Verified"
    target.parent.mkdir(exist_ok=True, parents=True)
    stream = NamedTemporaryFile(dir=target.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            with (source / name).open("rb") if source else download(f"{base}/{name}") as incoming:
                remaining = size + 1
                while remaining:
                    chunk = incoming.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    stream.write(chunk)
                    remaining -= len(chunk)
        verify(temp, size, digest)
        # Publish atomically without replacing a concurrent download or a user's weights.
        temp.chmod(0o644)  # Public artifacts must be readable by the unprivileged container.
        if os.name == "nt":
            temp.rename(target)  # Windows rename fails if the destination already exists.
        else:
            os.link(temp, target)
    finally:
        temp.unlink(missing_ok=True)
    return "Installed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", action="store_true", help="Also fetch COCO from Ultralytics")
    parser.add_argument("--from-dir", type=Path, help="Use local release files without network")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    for model in MODELS if args.baseline else MODELS[:-1]:
        try:
            print(install(root, model, args.from_dir), model[0])
        except HTTPError as exc:
            sys.exit(f"{model[0]}: HTTP {exc.code}. Check the release or use --from-dir.")
        except (OSError, ValueError) as exc:
            sys.exit(f"{model[0]}: {exc}. Existing files were preserved.")


if __name__ == "__main__":
    main()
