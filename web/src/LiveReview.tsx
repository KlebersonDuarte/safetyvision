import { useRef, useEffect, useState } from "react"
import { Camera, MonitorPlay, Square, Play, SlidersHorizontal, Info, X, Activity } from "lucide-react"
import { modelName, runtimeName, sourceLimit, pct, persons, states, type Ready, type Settings } from "./review"
import { empty, startFeed, type Feed } from "./live"
import "./live.css"

function CameraTile({
  feed,
  remove,
  devices,
}: {
  feed: Feed
  remove: () => void
  devices: (d: MediaDeviceInfo[]) => void
}) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const controller = useRef<ReturnType<typeof startFeed> | null>(null)
  const [state, set] = useState(empty)
  const [confidence, adjust] = useState(feed.config.confidence_min)
  useEffect(() => {
    const instance = startFeed(feed, canvas.current!, set, devices)
    controller.current = instance
    const hide = () => {
      if (document.hidden) instance.stop("Stopped while hidden")
    }
    const stop = () => instance.stop()
    window.addEventListener("pagehide", stop)
    document.addEventListener("visibilitychange", hide)
    return () => {
      window.removeEventListener("pagehide", stop)
      document.removeEventListener("visibilitychange", hide)
      instance.stop()
    }
  }, [feed, devices])
  const frame = state.frame
  const rows = frame ? persons({ frame, config: feed.config, run_id: "", model_version: "" }) : []
  return (
    <section className="panel feed">
      <div className="panel-heading">
        <h2>
          {feed.demo ? <MonitorPlay /> : <Camera />}
          {feed.demo ? "Simulation" : "Camera"} {String(feed.key).padStart(2, "0")}
        </h2>
        <div className="actions">
          <span role="status" className={"feed-state " + (state.message === "Live" ? "healthy" : "")}>
            {state.message}
          </span>
          <button
            className="flat"
            onClick={() => {
              controller.current?.stop()
              remove()
            }}
          >
            {state.stopped ? <X /> : <Square />}
            {state.stopped ? "Remove" : "Stop"}
          </button>
        </div>
      </div>
      <div className="live-picture">
        <canvas
          ref={canvas}
          width={960}
          height={640}
          role="img"
          aria-label={"Annotated sample from feed " + feed.key}
        />
        {!frame && (
          <div>
            <Activity />
            {state.stopped
              ? "No capture"
              : state.message === "Delayed"
                ? "Awaiting a fresh frame"
                : "Waiting for a frame"}
          </div>
        )}
      </div>
      <div className="readings">
        <div>
          Rate<strong data-rate>{state.fps.toFixed(1)} FPS</strong>
        </div>
        <div>
          Latency<strong data-lag>{frame ? Math.round(state.latency) + " ms" : "—"}</strong>
        </div>
        <div>
          Frame age<strong>{frame ? Math.round(state.age) + " ms" : "—"}</strong>
        </div>
        <div>
          Dropped<strong>{state.dropped}</strong>
        </div>
        <div>
          Late<strong>{state.late}</strong>
        </div>
      </div>
      <details>
        <summary>
          People · {frame?.people_count ?? "—"}　 To review · {frame?.counts?.flagged_people ?? "—"}
        </summary>
        <div className="live-details">
          {frame && !rows.length && <p>No people detected in this frame.</p>}
          {rows.map((p) => (
            <p key={p.name}>
              <b>{p.name}</b> ·{" "}
              {p.review
                ? "Helmet " +
                  states[p.review.helmet.state] +
                  " · Clothing " +
                  states[p.review.high_visibility_clothing.state]
                : "People only"}
            </p>
          ))}
          <label>
            Confidence · {pct(confidence)} · Revision {state.revision}
            <input
              type="range"
              min="0"
              max="100"
              value={Math.round(confidence * 100)}
              disabled={state.stopped}
              onChange={(e) => {
                const value = Number(e.target.value) / 100
                adjust(value)
                controller.current?.confidence(value)
              }}
            />
          </label>
        </div>
      </details>
    </section>
  )
}

export function LiveReview({
  config,
  ready,
  settings,
  error,
  reconnect,
}: {
  config?: Settings
  ready?: Ready
  settings: () => void
  error: string
  reconnect: () => void
}) {
  const [feeds, show] = useState<Feed[]>([])
  const [inputs, devices] = useState<MediaDeviceInfo[]>([])
  const [device, select] = useState("")
  const [fps, setFps] = useState(ready?.limits?.live_target_fps ?? 5)
  const ids = useRef(0)
  const max = sourceLimit(ready, config)
  const full = !ready?.ready || feeds.length >= max
  function add(demo: boolean) {
    if (full || !config) return
    show([...feeds, { key: ++ids.current, demo, fps, config, device }])
  }
  return (
    <div className="live-page">
      <div className="row title">
        <div>
          <h1>Live cameras</h1>
          <p>Review the latest analyzed frame from each local source.</p>
        </div>
        <div className="actions">
          <button className="secondary" disabled={!ready?.ready || !!feeds.length} onClick={settings}>
            <SlidersHorizontal />
            Settings
          </button>
          {!!feeds.length && (
            <button className="secondary" onClick={() => show([])}>
              <Square />
              Stop all
            </button>
          )}
        </div>
      </div>
      {error && (
        <div className="error" role="alert">
          {error}
          <button onClick={reconnect}>Reconnect</button>
        </div>
      )}
      <section className="panel controls">
        <div>
          <b>
            {feeds.length} / {max} sources
          </b>
          <small>
            {config
              ? [modelName(config.model_id), runtimeName(config.runtime), config.device.toUpperCase()].join(" · ")
              : "Connecting"}
          </small>
        </div>
        <label>
          Target FPS
          <select value={fps} onChange={(e) => setFps(+e.target.value)}>
            {Array.from({ length: ready?.limits?.live_target_fps ?? 5 }, (_, i) => (
              <option key={i}>{i + 1}</option>
            ))}
          </select>
        </label>
        <label>
          Video input
          <select value={device} onChange={(e) => select(e.target.value)}>
            <option value="">Default camera</option>
            {inputs.map((d, i) => (
              <option value={d.deviceId} key={d.deviceId}>
                Camera {i + 1}
              </option>
            ))}
          </select>
        </label>
        <div className="actions">
          <button disabled={full} className="secondary" onClick={() => add(true)}>
            <MonitorPlay />
            Add simulation
          </button>
          <button disabled={full} className="primary" onClick={() => add(false)}>
            <Play />
            Start camera
          </button>
        </div>
      </section>
      <div className="track-note">
        <Info />
        Local processing only. No audio or recording. Leaving this tab stops capture. A missed detection
        does not prove absence.
      </div>
      {feeds.length ? (
        <div className="feed-grid">
          {feeds.map((feed) => (
            <CameraTile
              feed={feed}
              devices={devices}
              key={feed.key}
              remove={() => show((current) => current.filter((row) => row !== feed))}
            />
          ))}
        </div>
      ) : (
        <section className="panel live-empty">
          <Camera />
          <h2>No cameras running</h2>
          <p>
            Add a synthetic simulation to explore the dashboard without camera access. Start camera
            requests permission for a local device.
          </p>
          <button className="flat" disabled={full} onClick={() => add(true)}>
            Try a simulation
          </button>
        </section>
      )}
      <div className="track-note">
        {config?.device === "cpu" && "On CPU, try 1 FPS first and check the actual rate. "}
        The target applies to the next source. Late frames exceeded one sampling period. Dropped samples
        were skipped or replaced. Results are for human review only.
      </div>
    </div>
  )
}
