"""Run independent JPEG producers over real loopback HTTP inside the offline GPU lab."""

import argparse
import json
import socket
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from io import BytesIO
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import psutil
import torch
import uvicorn
from PIL import Image, ImageDraw

from safetyvision.api import create_app
from safetyvision.inference import Engine
from safetyvision.live import Profile
from safetyvision.video import annotate

now = time.monotonic


def request(client, method, path, headers, body=None):
    client.request(method, "/api/v1/" + path, body, headers)
    response = client.getresponse()
    data = response.read()
    if response.status >= 400:
        raise RuntimeError(response.status, json.loads(data)["code"])
    if path == "session":
        headers["Cookie"] = response.getheader("set-cookie").split(";")[0]
        headers["X-Request-Token"] = json.loads(data)["token"]
    return json.loads(data) if data else None


def sample(client, headers, uid, source, image, sequence, stamp):
    start = now()
    photo = image.copy()
    ImageDraw.Draw(photo).text((10, 8), f"Feed {source + 1}  /  {sequence}", fill="white")
    buf = BytesIO()
    photo.save(buf, "JPEG", quality=85)
    params = urlencode(dict(sequence=sequence, capture_us=stamp, revision=1))
    sent = now()
    data = request(client, "POST", f"live/{uid}/frames?{params}", headers, buf.getvalue())
    received = now()
    frame = data["frame"]
    if (data["live_id"], data["sequence"], data["capture_us"], frame["run_id"]) != (
        uid,
        sequence,
        stamp,
        uid,
    ):
        raise ValueError("Mismatched result")
    frame["tracks"] = []
    annotate(photo, frame)
    end = now()
    timings = frame["timings"]
    return (
        (end - start) * 1000,
        data["batch_size"],
        timings["inference_ms"],
        (sent - start) * 1000,
        data["queue_ms"],
        data["batch_decode_ms"],
        timings["postprocess_ms"],
        (end - received) * 1000,
        (received - sent) * 1000 - data["service_ms"],
    )


def producer(port, image, index, fps, duration, barrier, runtime):
    client = HTTPConnection("127.0.0.1", port, timeout=60)
    headers = {"X-SafetyVision": "local", "Content-Type": "image/jpeg"}
    request(client, "POST", "session", headers)
    uid = request(
        client,
        "POST",
        f"live?device=cuda&model_id=yolo26s-ppe&target_fps={fps}&runtime={runtime}",
        headers,
    )["live_id"]
    try:
        barrier.wait(60)
        for j in range(5):
            sample(client, headers, uid, index, image, j, j)
        barrier.wait(60)
        origin = now() + 0.08 + index * 0.001
        samples = []
        tick = 0
        while tick < duration * fps:
            time.sleep(max(0, origin + tick / fps - now()))
            tick = max(tick, int((now() - origin) * fps))
            if tick >= duration * fps:
                break
            elapsed, *stages = sample(
                client, headers, uid, index, image, 5 + tick, 100 + round(tick * 1e6 / fps)
            )
            age = now() - origin - tick / fps
            samples.append((elapsed, age * 1000, *stages))
            tick += 1
        elapsed = max(duration, now() - origin)
        return dict(samples=samples, seconds=elapsed, missed=duration * fps - len(samples))
    finally:
        request(client, "DELETE", "live/" + uid, headers)
        client.close()


def percentile(values, p):
    return round(float(np.percentile(values, p)), 2)


def summarize(rows, n, fps, duration, batch):
    samples = np.array([s for row in rows for s in row["samples"]])
    wall = max(row["seconds"] for row in rows)
    per = []
    for row in rows:
        x = np.array(row["samples"])
        per.append(
            dict(
                fps=round(len(x) / row["seconds"], 2),
                frames=len(x),
                replaced=row["missed"],
                deadlines=int(sum(x[:, 1] > 1000 / fps)),
                p50=percentile(x[:, 0], 50),
                p95=percentile(x[:, 0], 95),
                age95=percentile(x[:, 1], 95),
            )
        )
    return dict(
        sources=n,
        target=fps,
        batch=batch,
        seconds=duration,
        frames=len(samples),
        throughput=round(len(samples) / wall, 2),
        worst_fps=min(s["fps"] for s in per),
        p50=percentile(samples[:, 0], 50),
        p95=percentile(samples[:, 0], 95),
        age95=percentile(samples[:, 1], 95),
        inference95=percentile(samples[:, 3], 95),
        stage_ms={
            name: dict(p50=percentile(samples[:, i], 50), p95=percentile(samples[:, i], 95))
            for i, name in enumerate(
                (
                    "inference",
                    "capture_jpeg",
                    "queue",
                    "batch_decode",
                    "assessment",
                    "overlay",
                    "http_overhead",
                ),
                start=3,
            )
        },
        mean_batch=round(float(samples[:, 2].mean()), 2),
        replaced=sum(s["replaced"] for s in per),
        deadlines=sum(s["deadlines"] for s in per),
        passed=all(s["frames"] >= 0.95 * fps * duration and s["age95"] <= 250 for s in per),
        feeds=per,
    )


def measure(port, images, n, fps, duration, batch, runtime):
    process = psutil.Process()
    readings = []
    start = threading.Event()

    def ready():
        if not start.is_set():
            start.set()
        else:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            process.cpu_percent()
            readings.append((now(), process.memory_info().rss, 0))

    barrier = threading.Barrier(n, action=ready)
    with ThreadPoolExecutor(n) as pool:
        workers = [
            pool.submit(producer, port, images[i], i, fps, duration, barrier, runtime)
            for i in range(n)
        ]
        while not all(f.done() for f in workers):
            time.sleep(0.25)
            if readings:
                readings.append((now(), process.memory_info().rss, process.cpu_percent()))
        rows = [f.result() for f in workers]
    result = summarize(rows, n, fps, duration, batch)
    samples = [x for x in gpu if readings[0][0] <= x[0] <= readings[-1][0]]
    result.update(
        allocated=round(torch.cuda.max_memory_allocated() / 2**20, 1),
        reserved=round(torch.cuda.max_memory_reserved() / 2**20, 1),
        vram=max((x[1] for x in samples), default=None),
        gpu=round(sum(x[2] for x in samples) / len(samples), 1) if samples else None,
        rss=round(max(x[1] for x in readings) / 2**20, 1),
        rss_change=round((readings[-1][1] - readings[0][1]) / 2**20, 1),
        cpu_cores=round(sum(x[2] for x in readings) / max(1, len(readings) - 1) / 100, 2),
    )
    return result


gpu = []


def monitor(pipe):
    for line in pipe:
        try:
            memory, util = map(int, line.split(","))
            gpu.append((now(), memory, util))
        except ValueError:
            continue


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, default=12)
    parser.add_argument("--sources", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--rates", type=int, nargs="+", default=[5])
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--onnx", type=Path, help="Directory with the local verified export")
    parser.add_argument(
        "--runtime", choices=["pytorch", "onnx"], help="Use the application catalog"
    )
    args = parser.parse_args()
    if args.runtime and args.onnx:
        parser.error("Select a catalog runtime or a separate export folder")
    if args.seconds < 1 or not all(1 <= n <= 8 for n in args.sources + args.batches):
        parser.error("Choose a positive duration and one to eight sources or batch entries.")
    if not all(1 <= fps <= 30 for fps in args.rates):
        parser.error("Choose a target between 1 and 30 FPS.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    with Image.open("web/public/site-demo.png") as original:
        images = [
            original.crop((i * 10, 0, 1536 - i * 10, 1024)).convert("RGB").resize((960, 640))
            for i in range(8)
        ]
    engine = Engine()
    log = dict(gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__), rows=[])
    if args.onnx:
        from scripts.runtime_lab import OnnxEngine

        engine = OnnxEngine(args.onnx, "cuda")
    log["runtime"] = "onnx" if args.onnx else (args.runtime or "pytorch")
    with subprocess.Popen(
        [
            "nvidia-smi",
            "--query-gpu=memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
            "-lms",
            "250",
        ],
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        monitor_thread = threading.Thread(target=monitor, args=(proc.stdout,), daemon=True)
        monitor_thread.start()
        try:
            for batch in args.batches:
                app = create_app(
                    engine, live_profile=Profile(8, batch, max(args.rates), onnx_capacity=8)
                )
                with socket.socket() as sock:
                    sock.bind(("127.0.0.1", 0))
                    port = sock.getsockname()[1]
                    server = uvicorn.Server(
                        uvicorn.Config(
                            app, log_level="error", access_log=False, proxy_headers=False
                        )
                    )
                    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]})
                    thread.start()
                    try:
                        while not server.started:
                            if not thread.is_alive():
                                raise RuntimeError("Server failed")
                            time.sleep(0.05)
                        for fps in args.rates:
                            for n in args.sources:
                                torch.cuda.empty_cache()
                                row = measure(
                                    port, images, n, fps, args.seconds, batch, log["runtime"]
                                )
                                if log["runtime"] == "onnx":
                                    # The PyTorch allocator cannot measure ORT allocations.
                                    row["allocated"] = row["reserved"] = None
                                    descriptor = engine.ready(True)["models"][0]
                                    log.update(
                                        provider="CUDAExecutionProvider",
                                        sha256=descriptor["runtime_digests"]["onnx"],
                                    )
                                log["rows"].append(row)
                                args.output.write_text(json.dumps(log, indent=2))
                                print({k: v for k, v in row.items() if k != "feeds"}, flush=True)
                    finally:
                        server.should_exit = True
                        thread.join()
        finally:
            proc.terminate()
            monitor_thread.join(3)


if __name__ == "__main__":
    main()
