import { useEffect, useRef, useState } from "react"
import { ChevronLeft, ChevronRight, Download, Film, Info, TimerReset, Pause, Play } from "lucide-react"
import { List, Metrics, ReviewPanel } from "./ReviewPanel"
import { type Result } from "./review"
import { clock, describe, read, videoPath, type VideoJob, type Moment } from "./video"

export function VideoPlayer({ job, expired }: { job: VideoJob; expired: () => void }) {
  const path = videoPath(job)
  const player = useRef<HTMLVideoElement>(null)
  const [timeline, setTimeline] = useState<Moment[]>([])
  const [current, setCurrent] = useState<number | null>(null)
  const [frame, setFrame] = useState<Result>()
  const [paused, setPaused] = useState(true)
  const [original, setOriginal] = useState(false)
  const [error, setError] = useState("")
  const [selected, select] = useState<number | null>(null)
  const [download, setDownload] = useState("")
  const [warning, warn] = useState(false)
  const activity = useRef(Date.now())
  const restore = useRef(0)
  const moment = current === null ? undefined : timeline[current]

  useEffect(() => {
    const task = new AbortController()
    read<Moment[]>(path + "/timeline", task.signal)
      .then((rows) => {
        if (!task.signal.aborted) setTimeline(rows)
      })
      .catch((e) => {
        if (!task.signal.aborted) setError(describe(e))
      })
    return () => task.abort()
  }, [path])

  useEffect(() => {
    const timer = setInterval(() => {
      const elapsed = Date.now() - activity.current
      warn(elapsed >= 13 * 60_000)
      if (elapsed >= 15 * 60_000) expired()
    }, 1000)
    return () => clearInterval(timer)
  }, [expired])

  useEffect(() => {
    const element = player.current
    if (!element || !timeline.length) return
    function locate(seconds: number) {
      const us = Math.round(seconds * 1e6)
      const index = timeline.findLastIndex((row) => row.presentation_us <= us)
      setCurrent(index >= 0 ? index : null)
    }
    let id = 0
    const next = (_: number, meta: VideoFrameCallbackMetadata) => {
      if (!element.seeking) locate(meta.mediaTime)
      id = element.requestVideoFrameCallback(next)
    }
    const sync = () => {
      if (!element.seeking) locate(element.currentTime)
    }
    const seeking = () => setCurrent(null)
    element.addEventListener("seeking", seeking)
    element.addEventListener("seeked", sync)
    element.addEventListener("loadeddata", sync)
    if (element.requestVideoFrameCallback) id = element.requestVideoFrameCallback(next)
    else element.addEventListener("timeupdate", sync)
    if (element.readyState >= 2) sync()
    return () => {
      if (id) element.cancelVideoFrameCallback(id)
      element.removeEventListener("timeupdate", sync)
      element.removeEventListener("seeking", seeking)
      element.removeEventListener("seeked", sync)
      element.removeEventListener("loadeddata", sync)
    }
  }, [timeline, original])

  useEffect(() => {
    setFrame(undefined)
    select(null)
    if (!paused || current === null) return
    const task = new AbortController()
    read<Result["frame"]>(path + "/frames/" + current, task.signal)
      .then((data) => {
        if (!task.signal.aborted) {
          activity.current = Date.now()
          setFrame({
            frame: data,
            run_id: job.run_id,
            model_version: job.model_version,
            config: job.config,
          })
        }
      })
      .catch((e) => {
        if (!task.signal.aborted) setError(describe(e))
      })
    return () => task.abort()
  }, [path, current, paused, job])

  function seek(i: number) {
    const row = timeline[i]
    const v = player.current
    if (!v || !row) return
    v.pause()
    v.currentTime = (row.presentation_us + row.duration_us * 0.4) / 1e6
  }
  function switchVideo(next: boolean) {
    if (next === original) return
    restore.current = player.current?.currentTime ?? 0
    setCurrent(null)
    setOriginal(next)
    setPaused(true)
    setError("")
  }
  async function extend() {
    try {
      await read(path)
      activity.current = Date.now()
      warn(false)
    } catch (e) {
      setError(describe(e))
    }
  }
  async function exportVideo() {
    setDownload("Preparing download…")
    try {
      const r = await fetch(path + "/media/annotated?download=true")
      if (!r.ok) throw new Error("Export is unavailable.")
      const blob = await r.blob()
      if (!blob.size || blob.size !== Number(r.headers.get("Content-Length")))
        throw new Error("Incomplete export.")
      const link = document.createElement("a")
      link.href = URL.createObjectURL(blob)
      link.download = "safetyvision-review.mp4"
      link.click()
      setTimeout(() => URL.revokeObjectURL(link.href), 30000)
      setDownload("Download started")
      activity.current = Date.now()
    } catch (e) {
      setDownload(describe(e))
    }
  }
  const result = paused && frame?.frame.frame_index === current ? frame : undefined
  return (
    <>
      {error && (
        <div role="alert" className="error">
          {error}
        </div>
      )}
      {warning && (
        <div className="error" role="alert">
          This review expires soon.<button onClick={extend}>Keep reviewing</button>
        </div>
      )}
      <Metrics moment={moment} />
      <div className="workspace">
        <section className="panel video-viewer">
          <div className="panel-heading">
            <h2>
              <Film />
              Video review
            </h2>
            <div className="switch">
              {["Original", "Annotated"].map((label, i) => (
                <button
                  key={label}
                  aria-pressed={original === (i === 0)}
                  onClick={() => switchVideo(!i)}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>
          <video
            key={String(original)}
            ref={player}
            controls
            controlsList="nodownload"
            playsInline
            muted
            preload="auto"
            aria-label="Review video"
            src={path + "/media/" + (original ? "original" : "annotated")}
            onLoadedMetadata={(e) => {
              if (restore.current) e.currentTarget.currentTime = restore.current
            }}
            onError={() => setError("Playback unavailable. Check the review or browser H.264 support.")}
            onPlay={() => setPaused(false)}
            onPause={() => setPaused(true)}
            onEnded={() => setPaused(true)}
          />
          <div className="frame-control">
            <div className="row">
              <div className="actions">
                <button
                  className="icon"
                  aria-label="Previous frame"
                  disabled={!moment || moment.frame_index === 0}
                  onClick={() => seek((current ?? 0) - 1)}
                >
                  <ChevronLeft />
                </button>
                <button
                  className="toggle-play"
                  aria-label={paused ? "Play video" : "Pause video"}
                  onClick={() => {
                    if (paused) player.current?.play().catch(() => setError("Could not start playback."))
                    else player.current?.pause()
                  }}
                >
                  {paused ? <Play /> : <Pause />}
                </button>
                <button
                  className="icon"
                  aria-label="Next frame"
                  disabled={!moment || moment.frame_index >= timeline.length - 1}
                  onClick={() => seek((current ?? 0) + 1)}
                >
                  <ChevronRight />
                </button>
              </div>
              <strong>
                Frame {moment ? moment.frame_index + 1 : "—"} / {job.processed_frames}
              </strong>
              <span>
                {moment ? clock(moment.presentation_us) : "—"} / {clock(job.duration_us)}
              </span>
            </div>
            <input
              type="range"
              aria-label="Inspect frame"
              min={1}
              max={job.processed_frames}
              value={(current ?? 0) + 1}
              onChange={(e) => seek(Number(e.target.value) - 1)}
            />
          </div>
          <div className="filebar">
            <span>
              <TimerReset /> {job.processing_fps.toFixed(1)} FPS processed · Silent export
            </span>
            <div className="actions">
              <span role="status">{download}</span>
              <button
                className="flat"
                disabled={download === "Preparing download…"}
                onClick={exportVideo}
              >
                <Download />
                Export MP4
              </button>
            </div>
          </div>
        </section>
        {result ? (
          <ReviewPanel key={current} result={result} selected={selected} select={select} />
        ) : (
          <section className="panel playing">
            <Film />
            <h2>{paused ? "Loading frame…" : "Playing video"}</h2>
            <p>Pause to inspect tracks and equipment at the displayed frame.</p>
          </section>
        )}
      </div>
      <div className="track-note">
        <Info />
        Track numbers are temporary. A person can receive a new number after a gap. Counts apply to one
        frame only.
      </div>
      {result && <List result={result} />}
    </>
  )
}
