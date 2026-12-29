import { useCallback, useEffect, useRef, useState } from "react"
import {
  CheckCircle2,
  Cpu,
  FileVideo,
  Info,
  ScanLine,
  Settings2,
  SlidersHorizontal,
  Trash2,
  Upload,
  X,
} from "lucide-react"
import { modelName, runtimeName, pct, type Settings } from "./review"
import { VideoPlayer } from "./VideoPlayer"
import {
  active,
  change,
  clock,
  describe,
  ExpiredReview,
  read,
  upload,
  videoPath,
  type VideoJob,
} from "./video"
import "./video.css"

function Preview({ file }: { file: File }) {
  const [url, setURL] = useState("")
  useEffect(() => {
    const src = URL.createObjectURL(file)
    setURL(src)
    return () => URL.revokeObjectURL(src)
  }, [file])
  return url ? (
    <video
      src={url}
      controls
      controlsList="nodownload"
      playsInline
      muted
      preload="metadata"
      aria-label="Selected video"
    />
  ) : null
}

export function VideoReview({
  config,
  online,
  setBusy,
  settings,
  connectionError,
  reconnect,
}: {
  config?: Settings
  online: boolean
  setBusy: (value: boolean) => void
  settings: () => void
  connectionError: string
  reconnect: () => void
}) {
  const [file, setFile] = useState<File>()
  const [job, setJob] = useState<VideoJob>()
  const [percent, setPercent] = useState<number>()
  const [error, setError] = useState("")
  const [stopping, stop] = useState(false)
  const [clearing, setClearing] = useState(false)
  const input = useRef<HTMLInputElement>(null)
  const requested = useRef(false)
  const transport = useRef<AbortController | null>(null)
  const latest = useRef<VideoJob | undefined>(undefined)
  const busy = active(job) || percent !== undefined || clearing
  const done = job?.state === "completed"
  const actual = done || active(job) ? job?.config : config

  function display(next?: VideoJob) {
    latest.current = next
    setJob(next)
  }
  useEffect(() => {
    setBusy(busy)
  }, [busy, setBusy])
  useEffect(
    () => () => {
      const current = latest.current
      if (current && !active(current)) void change(current).catch(() => {})
    },
    [],
  )

  useEffect(() => {
    if (!job || !active(job)) return
    const task = new AbortController()
    let timer: number
    async function poll(path: string) {
      try {
        const status = await read<VideoJob>(path, task.signal)
        if (!task.signal.aborted) {
          display(status)
          setError("")
          if (!active(status)) stop(false)
        }
      } catch (e) {
        if (task.signal.aborted) return
        setError(describe(e))
        if (e instanceof ExpiredReview) {
          display()
          stop(false)
        } else timer = window.setTimeout(() => poll(path), 1500)
      }
    }
    timer = window.setTimeout(() => poll(videoPath(job)), 300)
    return () => {
      task.abort()
      clearTimeout(timer)
    }
  }, [job])

  async function clear() {
    setClearing(true)
    try {
      if (job) await change(job)
      display()
      setFile(undefined)
      setError("")
      stop(false)
      return true
    } catch (e) {
      setError(describe(e))
      return false
    } finally {
      setClearing(false)
    }
  }
  const expire = useCallback(() => {
    const last = latest.current
    if (last) void change(last).catch(() => {})
    display()
    setFile(undefined)
    setError("Review expired. Select the MP4 again.")
  }, [])
  async function choose(next: File) {
    if (busy) return
    if (!next.size || next.size > 100 * 1024 ** 2) {
      setError("Choose a non-empty video up to 100 MiB.")
      return
    }
    const bytes = new Uint8Array(await next.slice(4, 8).arrayBuffer())
    if (String.fromCharCode(...bytes) !== "ftyp") {
      setError("Choose an H.264 MP4 file.")
      return
    }
    if (await clear()) setFile(next)
  }
  async function cancel(current?: VideoJob) {
    requested.current = true
    stop(true)
    if (!current) {
      transport.current?.abort()
      return
    }
    try {
      await change(current, true)
    } catch (e) {
      stop(false)
      setError(describe(e))
    }
  }
  async function analyze() {
    if (!file || !config || busy) return
    requested.current = false
    setError("")
    display()
    stop(false)
    setPercent(0)
    const task = (transport.current = new AbortController())
    try {
      const current = await upload(file, config, setPercent, task.signal)
      display(current)
      if (requested.current && active(current)) await cancel(current)
      else stop(false)
    } catch (e) {
      stop(false)
      setError(task.signal.aborted ? "Upload cancelled." : describe(e))
    } finally {
      transport.current = null
      setPercent(undefined)
    }
  }
  const fraction = job?.expected_frames
    ? job.processed_frames / job.expected_frames
    : job
      ? (job.last_presentation_us ?? 0) / job.duration_us
      : 0
  const value = percent ?? Math.min(99, Math.floor(fraction * 100))
  return (
    <div
      className="video-page"
      onDragOver={(e) => e.preventDefault()}
      onDrop={(e) => {
        e.preventDefault()
        e.stopPropagation()
        if (e.dataTransfer.files.length === 1) void choose(e.dataTransfer.files[0])
        else setError("Drop a single MP4 file.")
      }}
    >
      <div className="row title">
        <div>
          <h1>Video analysis</h1>
          <p>Track people and review equipment frame by frame.</p>
        </div>
        <div className="actions">
          <input
            hidden
            ref={input}
            type="file"
            accept="video/mp4,.mp4"
            onChange={(e) => {
              const next = e.target.files?.[0]
              e.target.value = ""
              if (next) void choose(next)
            }}
          />
          {!done && (
            <button className="secondary" disabled={busy || !online} onClick={settings}>
              <SlidersHorizontal />
              Settings
            </button>
          )}
          <button
            className={file && !done ? "secondary" : "primary"}
            disabled={busy}
            onClick={() => input.current?.click()}
          >
            <Upload />
            {file ? "Replace video" : "Upload video"}
          </button>
          {file && !busy && !done && (
            <button className="primary" disabled={!online} onClick={analyze}>
              <ScanLine />
              Analyze video
            </button>
          )}
          {file && !busy && (
            <button className="icon" title="Clear video" aria-label="Clear video" onClick={clear}>
              <Trash2 />
            </button>
          )}
        </div>
      </div>
      {(connectionError || error || job?.error) && (
        <div role="alert" className="error">
          {error || connectionError || job?.error?.message}
          {connectionError && <button onClick={reconnect}>Reconnect</button>}
        </div>
      )}
      {done ? (
        <VideoPlayer job={job} expired={expire} />
      ) : (
        <div className="workspace">
          <section className="panel video-viewer">
            <div className="panel-heading">
              <h2>
                <FileVideo />
                Video preview
              </h2>
              {file && <span className="clip-size">MP4 · {(file.size / 1024 ** 2).toFixed(2)} MiB</span>}
            </div>
            {file ? (
              <Preview file={file} />
            ) : (
              <button className="video-drop" onClick={() => input.current?.click()}>
                <span>
                  <Upload />
                </span>
                <strong>Drop an MP4 here or browse files</strong>
                H.264 · Up to 100 MiB and 60 seconds
              </button>
            )}
            <div className="track-note">
              <Info />
              Audio is omitted from the annotated MP4. Only upload footage you have permission to use.
            </div>
          </section>
          <aside className="panel process">
            <div className="panel-heading">
              <h2>
                <ScanLine />
                Processing
              </h2>
            </div>
            {active(job) || percent !== undefined ? (
              <div className="work-status">
                <div className="row" role="status">
                  <strong>
                    {stopping || job?.state === "cancelling"
                      ? "Cancelling…"
                      : percent !== undefined
                        ? "Uploading video"
                        : job?.state === "finalizing"
                          ? "Verifying export"
                          : "Analyzing frames"}
                  </strong>
                  <b>{value}%</b>
                </div>
                <progress max="100" value={value} />
                {job && (
                  <>
                    <p>
                      {job.processed_frames} / {job.expected_frames ?? "—"} frames ·{" "}
                      {job.processing_fps.toFixed(1)} FPS
                    </p>
                    <p>
                      {clock(job.last_presentation_us ?? 0)} / {clock(job.duration_us)}
                    </p>
                  </>
                )}
                <button className="secondary" disabled={stopping} onClick={() => cancel(job)}>
                  <X />
                  Cancel analysis
                </button>
              </div>
            ) : (
              <div className="work-status">
                <strong role="status">
                  {job?.state === "cancelled"
                    ? "Analysis cancelled"
                    : job?.state === "failed"
                      ? "Analysis failed"
                      : file
                        ? "Ready to analyze"
                        : "Waiting for a video"}
                </strong>
                <p>
                  {job?.state === "cancelled"
                    ? "Partial results were discarded. You can analyze this video again."
                    : "Every decoded frame is checked. Playback and export become available after verification."}
                </p>
                <ul>
                  {[
                    "MP4 with H.264 video",
                    "Up to 1920 × 1080 or portrait",
                    "Up to 30 frames per second",
                  ].map((s) => (
                    <li key={s}>
                      <CheckCircle2 />
                      {s}
                    </li>
                  ))}
                </ul>
              </div>
            )}
            <div className="notice">
              <Info />
              For human review only. Results expire after 15 minutes of inactivity.
            </div>
          </aside>
        </div>
      )}
      {actual && (
        <div className="runbar">
          <div>
            <ScanLine />
            {modelName(actual.model_id)}
          </div>
          <div>
            <Cpu />
            {actual.device.toUpperCase()} · {runtimeName(actual.runtime)}
          </div>
          <div>
            <Settings2 />
            {pct(actual.confidence_min)} confidence
          </div>
          {done && (
            <div>
              <CheckCircle2 />
              Verified · {job.processed_frames} frames · No audio
            </div>
          )}
        </div>
      )}
    </div>
  )
}
