"""Bounded multipart parsing and orientation-aware still image decoding."""

from io import BytesIO

from PIL import Image, ImageOps
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

MAX_BYTES = 10 * 1024**2
MAX_PIXELS = 20_000_000
OVERHEAD = 16 * 1024
FIELDS = {"model_id", "device", "runtime", "confidence_min"}


class Problem(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


class ImageForm(MultiPartParser):
    spool_max_size = MAX_BYTES + OVERHEAD
    complete = False

    def on_end(self):
        self.complete = True

    async def parse(self):
        form = await super().parse()
        if not self.complete:
            # An unfinished file may have no entry in the returned FormData.
            for file in self._files_to_close_on_error:
                file.close()
            raise MultiPartException("Incomplete upload.")
        return form

    def on_header_field(self, data, start, end):
        if len(self._current_partial_header_name) + end - start > OVERHEAD:
            raise MultiPartException("Invalid header.")
        super().on_header_field(data, start, end)

    def on_header_value(self, data, start, end):
        if len(self._current_partial_header_value) + end - start > OVERHEAD:
            raise MultiPartException("Invalid header.")
        super().on_header_value(data, start, end)


async def upload(request):
    if request.headers.get("content-type", "").split(";")[0].lower() != "multipart/form-data":
        raise Problem(415, "unsupported_format", "Send a multipart image upload.")
    too_large = Problem(413, "byte_limit", "Limit the image to 10 MiB and form overhead to 16 KiB.")
    invalid = Problem(400, "malformed_request", "Send one file and unique, supported form fields.")
    size = 0
    length = request.headers.get("content-length")
    if length and (len(length) > 12 or not length.isdecimal()):
        raise invalid
    if length and int(length) > MAX_BYTES + OVERHEAD:
        raise too_large

    async def bounded():
        nonlocal size
        async for part in request.stream():
            size += len(part)
            if size > MAX_BYTES + OVERHEAD:
                raise too_large
            yield part

    parser = ImageForm(
        request.headers, bounded(), max_files=1, max_fields=len(FIELDS), max_part_size=128
    )
    try:
        form = await parser.parse()
    except MultiPartException as error:
        if "Too many files" in str(error):
            raise Problem(400, "multiple_files", "Upload one image at a time.") from None
        raise invalid from None
    except (ValueError, KeyError, IndexError):
        raise invalid from None
    try:
        file = form.get("file")
        if (
            not isinstance(file, UploadFile)
            or len(form.multi_items()) != len(form)
            or set(form) - FIELDS - {"file"}
        ):
            raise invalid
        if file.size > MAX_BYTES or size - file.size > OVERHEAD:
            raise too_large
        return await file.read(), file.content_type, {k: v for k, v in form.items() if k != "file"}
    finally:
        await form.close()


def decode(data, mime):
    invalid = Problem(422, "invalid_media", "Use a complete, non-animated JPEG or PNG image.")
    if not data:
        raise invalid
    if len(data) > MAX_BYTES:
        raise Problem(413, "byte_limit", "The maximum file size is 10 MiB.")
    kind = (
        "JPEG"
        if data.startswith(b"\xff\xd8\xff")
        else ("PNG" if data.startswith(b"\x89PNG\r\n\x1a\n") else None)
    )
    if not kind or mime not in (None, "application/octet-stream", f"image/{kind.lower()}"):
        raise Problem(415, "unsupported_format", "Choose a JPEG or PNG with matching content.")
    too_large = Problem(413, "pixel_limit", "The image exceeds 20 million pixels.")
    try:
        with Image.open(BytesIO(data), formats=[kind]) as source:
            if source.width * source.height > MAX_PIXELS:
                raise too_large
            if getattr(source, "is_animated", False):
                raise invalid
            if kind == "PNG":
                source.verify()
        with Image.open(BytesIO(data), formats=[kind]) as source:
            image = ImageOps.exif_transpose(source)
            if image.width * image.height > MAX_PIXELS:
                raise too_large
            if image.has_transparency_data:
                rgba = image.convert("RGBA")
                image = Image.new("RGB", rgba.size, "white")
                image.paste(rgba, mask=rgba.getchannel("A"))
            image = image.convert("RGB")
            image.info.clear()
            return image, kind.lower()
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise too_large from None
    except (OSError, ValueError, SyntaxError, IndexError, TypeError):
        raise invalid from None
