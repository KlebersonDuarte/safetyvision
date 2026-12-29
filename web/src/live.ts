import { colors, layer, pct, sessionHeaders, type Result, type Settings } from "./review"

export type Feed = { key: number; device?: string; fps: number; config: Settings; demo: boolean }
export type Status = {
  message: string
  fps: number
  dropped: number
  late: number
  age: number
  latency: number
  frame?: Result["frame"]
  revision: number
  sequence: number
  stopped: boolean
}
type Reply = {
  live_id: string
  sequence: number
  capture_us: number
  config: Settings & { revision: number }
  frame: Result["frame"]
}
type Sample = { canvas: HTMLCanvasElement; at: number; sequence: number }
export const empty: Status = {
  message: "Connecting",
  fps: 0,
  dropped: 0,
  late: 0,
  age: 0,
  latency: 0,
  revision: 1,
  sequence: 0,
  stopped: false,
}
const endpoint = "/api/v1/live"
let opening: ReturnType<typeof sessionHeaders> | undefined
function ensureSession() {
  opening ??= sessionHeaders().finally(() => {
    opening = undefined
  })
  return opening
}
const now = () => performance.now()

function capture(input: HTMLVideoElement | HTMLImageElement, sequence: number, source: number): Sample {
  const at = now()
  const canvas = document.createElement("canvas")
  const demo = input instanceof HTMLImageElement
  const w = demo ? input.naturalWidth : input.videoWidth
  const h = demo ? input.naturalHeight : input.videoHeight
  const scale = Math.min(960 / w, 640 / h, 1)
  canvas.width = 960
  canvas.height = 640
  const ctx = canvas.getContext("2d")!
  const crop = demo ? (source % 8) * 10 : 0
  ctx.fillStyle = "#161d34"
  ctx.fillRect(0, 0, 960, 640)
  ctx.drawImage(
    input,
    crop,
    0,
    w - 2 * crop,
    h,
    (960 - w * scale) / 2,
    (640 - h * scale) / 2,
    w * scale,
    h * scale,
  )
  return { canvas, at, sequence }
}

function overlay(target: HTMLCanvasElement, input: HTMLCanvasElement, frame: Result["frame"]) {
  target.width = input.width
  target.height = input.height
  const ctx = target.getContext("2d")!
  ctx.drawImage(input, 0, 0)
  const unit = Math.max(0.5, target.width / 650)
  ctx.lineWidth = 2 * unit
  ctx.font = "600 " + 13 * unit + "px Inter,sans-serif"
  for (const d of frame.detections) {
    const [x, y, r, b] = d.box
    ctx.strokeStyle = colors[layer(d.label)]
    ctx.strokeRect(x, y, r - x, b - y)
    if (d.label === "person") {
      const label = "Person  " + pct(d.score)
      ctx.fillStyle = colors.person
      const top = Math.max(0, y - unit * 21)
      ctx.fillRect(x - unit, top, ctx.measureText(label).width + 12 * unit, 21 * unit)
      ctx.fillStyle = "white"
      ctx.fillText(label, x + 4 * unit, top + 15 * unit)
    }
  }
}

export function startFeed(
  feed: Feed,
  target: HTMLCanvasElement,
  update: (state: Status) => void,
  devices: (items: MediaDeviceInfo[]) => void,
) {
  const abort = new AbortController()
  const video = document.createElement("video")
  const image = new Image()
  let stream: MediaStream | undefined
  let headers: Record<string, string> = {}
  let path = ""
  let timer: number | undefined
  let pending: Sample | undefined
  let busy = false
  let origin = 0,
    last = 0,
    next = 0,
    seq = 0,
    dropped = 0,
    late = 0,
    lastVideo = -1
  let wanted = feed.config.confidence_min
  let applied = wanted
  let state = { ...empty }
  const period = 1000 / feed.fps
  const completed: number[] = []
  function release() {
    if (!path) return
    void fetch(path, { method: "DELETE", headers, keepalive: true }).catch(() => {})
    path = ""
  }
  function stop(message = "Stopped") {
    if (abort.signal.aborted) return
    abort.abort()
    window.clearInterval(timer)
    pending = undefined
    stream?.getTracks().forEach((t) => t.stop())
    video.srcObject = null
    target.width = target.width
    release()
    update({ ...state, stopped: true, frame: undefined, message, fps: 0 })
  }
  function failed(error: unknown) {
    if (abort.signal.aborted) return
    if (error instanceof DOMException) {
      if (error.name === "NotAllowedError") return stop("Camera permission denied")
      if (error.name === "NotFoundError") return stop("No camera found")
      if (error.name === "NotReadableError") return stop("Camera busy or unavailable")
    }
    stop(error instanceof Error ? error.message : "Camera unavailable")
  }
  async function send(sample: Sample) {
    busy = true
    try {
      const capture_us = Math.round((sample.at - origin) * 1000)
      const params = new URLSearchParams({
        sequence: String(sample.sequence),
        capture_us: String(capture_us),
        revision: String(state.revision),
      })
      const change = wanted !== applied
      if (change) params.set("confidence_min", String(wanted))
      const jpeg = await new Promise<Blob>((resolve, reject) =>
        sample.canvas.toBlob(
          (b) => (b ? resolve(b) : reject(new Error("Frame encoding failed"))),
          "image/jpeg",
          0.85,
        ),
      )
      if (abort.signal.aborted) return
      const response = await fetch(path + "/frames?" + params, {
        method: "POST",
        headers: { ...headers, "Content-Type": "image/jpeg" },
        body: jpeg,
        signal: abort.signal,
      })
      const data = await response.json()
      if (!response.ok) throw new Error(data.message ?? "Frame rejected")
      if (abort.signal.aborted) return
      const result: Reply = data
      if (
        path !== endpoint + "/" + result.live_id ||
        result.config.runtime !== feed.config.runtime ||
        result.config.device !== feed.config.device ||
        result.config.model_id !== feed.config.model_id ||
        result.sequence !== sample.sequence ||
        result.capture_us !== capture_us ||
        result.config.revision !== state.revision + Number(change) ||
        result.frame.frame_index !== sample.sequence
      )
        throw new Error("Mismatched frame. Restart this source.")
      applied = result.config.confidence_min
      last = sample.at
      const elapsed = now() - last
      if (elapsed > period) late++
      if (elapsed <= Math.max(1000, period * 2)) overlay(target, sample.canvas, result.frame)
      else target.width = target.width
      const end = now()
      completed.push(end)
      while (completed.length > 1 && completed[0] < end - 3000) completed.shift()
      state = {
        ...state,
        frame: result.frame,
        latency: end - last,
        revision: result.config.revision,
        sequence: sample.sequence,
      }
      report()
    } catch (e) {
      failed(e)
    } finally {
      busy = false
      if (pending && !abort.signal.aborted) {
        const latest = pending
        pending = undefined
        if (now() - latest.at < period) void send(latest)
        else dropped++
      }
    }
  }
  function report() {
    const age = now() - (last || origin)
    const stale = age > Math.max(1000, period * 2)
    const fps =
      completed.length >= 2
        ? ((completed.length - 1) * 1000) / (completed[completed.length - 1] - completed[0])
        : 0
    const message = stale
      ? "Delayed"
      : !last
        ? "Warming up"
        : wanted !== applied
          ? "Updating"
          : state.latency > period || (completed.length > 3 && fps < feed.fps * 0.95)
            ? "Degraded"
            : "Live"
    if (stale) target.width = target.width
    update({
      ...state,
      age,
      dropped,
      late,
      fps: stale ? 0 : fps,
      message,
      frame: stale ? undefined : state.frame,
    })
  }
  function tick() {
    if (abort.signal.aborted) return
    try {
      const t = now()
      if (t - (last || origin) > 25000) return stop("Source timed out")
      if (t >= next) {
        const skipped = Math.floor((t - next) / period)
        dropped += skipped
        seq += 1 + skipped
        next += period * (skipped + 1)
        if (
          !feed.demo &&
          (video.readyState < 2 ||
            video.currentTime === lastVideo ||
            !video.videoWidth ||
            stream?.getVideoTracks()[0]?.muted)
        ) {
          dropped++
        } else {
          lastVideo = video.currentTime
          const frame = capture(feed.demo ? image : video, seq, feed.key)
          if (busy) {
            if (pending) dropped++
            pending = frame
          } else void send(frame)
        }
      }
      report()
    } catch (e) {
      failed(e)
    }
  }
  async function open() {
    if (feed.demo) {
      image.src = "/site-demo.png"
      await image.decode()
    } else {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error("Camera access unavailable")
      stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          deviceId: feed.device ? { exact: feed.device } : undefined,
          width: { ideal: 960 },
          height: { ideal: 640 },
        },
      })
      if (abort.signal.aborted) {
        stream.getTracks().forEach((t) => t.stop())
        return
      }
      const track = stream.getVideoTracks()[0]
      track.onended = () => stop("Camera disconnected")
      video.srcObject = stream
      video.muted = true
      video.playsInline = true
      await video.play()
      const inputs = await navigator.mediaDevices.enumerateDevices()
      if (!abort.signal.aborted) devices(inputs.filter((d) => d.kind === "videoinput"))
    }
    if (abort.signal.aborted) return
    headers = await ensureSession()
    if (abort.signal.aborted) return
    const params = new URLSearchParams({
      model_id: feed.config.model_id,
      device: feed.config.device,
      runtime: feed.config.runtime,
      confidence_min: String(applied),
      target_fps: String(feed.fps),
    })
    const start = await fetch(endpoint + "?" + params, { method: "POST", headers })
    const entry = await start.json()
    if (!start.ok) throw new Error(entry.message ?? "Camera admission failed")
    path = endpoint + "/" + entry.live_id
    if (abort.signal.aborted) {
      release()
      return
    }
    origin = next = now()
    timer = window.setInterval(tick, 50)
    tick()
  }
  void open().catch(failed)
  return {
    stop,
    confidence: (value: number) => {
      wanted = value
    },
  }
}
