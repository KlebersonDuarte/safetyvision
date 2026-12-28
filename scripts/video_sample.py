"""Build a numbered H.264 fixture with a five-frame gap and a silent AAC track."""

from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def sample(destination):
    with Image.open("web/public/site-demo.png") as image:
        scene = image.convert("RGB").resize((960, 640))
    font = ImageFont.load_default(size=16)
    with destination.open("xb") as file, av.open(file, "w", format="mp4") as target:
        video = target.add_stream("libx264", rate=12)
        video.cctx.width, video.cctx.height = scene.size
        video.cctx.pix_fmt = "yuv420p"
        audio = target.add_stream("aac", rate=48000)
        audio.cctx.layout = "mono"
        for i in range(96):
            picture = Image.new("RGB", scene.size, "#182438") if 40 <= i < 45 else scene.copy()
            draw = ImageDraw.Draw(picture)
            draw.rectangle((12, 12, 235, 42), fill="#161d34")
            draw.text((23, 18), f"SYNTHETIC   /   FRAME {i + 1:03}", font=font, fill="white")
            frame = av.VideoFrame.from_image(picture)
            frame.pts = i
            target.mux(video.encode(frame))
            silence = av.AudioFrame.from_ndarray(
                np.zeros((1, 4000), dtype=np.float32), format="fltp", layout="mono"
            )
            silence.pts = i * 4000
            silence.sample_rate = 48000
            target.mux(audio.encode(silence))
        target.mux(video.encode())
        target.mux(audio.encode())


if __name__ == "__main__":
    output = Path("runs/video-sample.mp4")
    output.parent.mkdir(exist_ok=True)
    if output.exists():
        raise SystemExit("Sample already exists. Choose the existing file in the dashboard.")
    sample(output)
    print(output)
