import { useEffect, useRef, useState } from "react"
import { createRoot } from "react-dom/client"
import {
  ArrowUpRight,
  BookOpen,
  Clock3,
  Cpu,
  ImagePlus,
  RotateCcw,
  SlidersHorizontal,
  Upload,
  X,
  ScanLine,
  Settings2,
  Image as ImageIcon,
  Video,
  Camera,
} from "lucide-react"
import {
  detect,
  modelName,
  runtimeName,
  sourceLimit,
  pct,
  preview,
  readiness,
  type Ready,
  type Result,
  type Settings,
} from "./review"
import { Metrics, ReviewPanel, List } from "./ReviewPanel"
import { Viewer, type Source } from "./Viewer"
import { VideoReview } from "./VideoReview"
import "./style.css"
import { LiveReview } from "./LiveReview"

function SettingsDialog({
  ready,
  initial,
  close,
  apply,
}: {
  ready: Ready
  initial: Settings
  close: () => void
  apply: (next: Settings) => void
}) {
  const dialog = useRef<HTMLDialogElement>(null)
  const [form, set] = useState(initial)
  const selected = ready.models.find((m) => m.model_id === form.model_id)!
  const devices = selected.runtime_devices[form.runtime]
  const limit = sourceLimit(ready, form)

  function choose(modelId: string, runtime: string) {
    const model = ready.models.find((m) => m.model_id === modelId)!
    if (!model.supported_runtimes.includes(runtime)) runtime = model.supported_runtimes[0]
    const supported = model.runtime_devices[runtime]
    const device = supported.includes(form.device) ? form.device : ""
    set({ ...form, model_id: modelId, runtime, device })
  }
  useEffect(() => {
    dialog.current?.showModal()
  }, [])
  return (
    <dialog aria-labelledby="settings" ref={dialog} onCancel={close}>
      <form
        onSubmit={(e) => {
          e.preventDefault()
          apply(form)
        }}
      >
        <div className="row">
          <h2 id="settings">
            <SlidersHorizontal />
            Analysis settings
          </h2>
          <button type="button" className="icon" aria-label="Close settings" onClick={close}>
            <X />
          </button>
        </div>
        <label>
          Detection model
          <select value={form.model_id} onChange={(e) => choose(e.target.value, form.runtime)}>
            {ready.models.map((m) => (
              <option disabled={!m.available} key={m.model_id} value={m.model_id}>
                {modelName(m.model_id)}
                {!m.available && " (unavailable)"}
              </option>
            ))}
          </select>
        </label>
        {ready.models
          .filter((m) => m.reason)
          .map((m) => (
            <small key={m.model_id}>
              {modelName(m.model_id)} — {m.reason}
            </small>
          ))}
        <fieldset className="runtime">
          <legend>Inference engine</legend>
          <div>
            {["pytorch", "onnx"].map((engine) => (
              <button
                type="button"
                key={engine}
                aria-pressed={form.runtime === engine}
                disabled={!selected.supported_runtimes.includes(engine)}
                onClick={() => choose(form.model_id, engine)}
              >
                {runtimeName(engine)}
              </button>
            ))}
          </div>
          {!selected.supported_runtimes.includes("onnx") && (
            <small>
              {selected.model_id === "yolo26s-ppe"
                ? "ONNX requires a verified export and a compatible runtime."
                : "ONNX is available only for the YOLO26s PPE model."}
            </small>
          )}
        </fieldset>
        <label>
          Processing device
          <select required value={form.device} onChange={(e) => set({ ...form, device: e.target.value })}>
            {!form.device && <option value="">Choose an available device</option>}
            {devices.map((device) => (
              <option key={device} value={device}>
                {device === "cuda" ? ready.gpu + " · CUDA" : "CPU"}
              </option>
            ))}
          </select>
        </label>
        {form.device && (
          <div className="capacity-note">
            <Cpu /> Profile limit · {limit} live {limit === 1 ? "source" : "sources"}
          </div>
        )}
        <label>
          <span className="row">
            Minimum confidence <b>{pct(form.confidence_min)}</b>
          </span>
          <input
            type="range"
            min={0}
            max={100}
            value={Math.round(form.confidence_min * 100)}
            onChange={(e) => set({ ...form, confidence_min: Number(e.target.value) / 100 })}
          />
        </label>
        <p>Lower thresholds show more detections and may include more false positives.</p>
        <div className="row">
          <button type="button" className="flat" onClick={() => set(ready.defaults)}>
            <RotateCcw />
            Reset
          </button>
          <button className="primary" disabled={!form.device}>Apply settings</button>
        </div>
      </form>
    </dialog>
  )
}

function Dashboard() {
  const [section, setSection] = useState(
    location.hash === "#live" ? "live" : location.hash === "#video" ? "video" : "image",
  )
  const video = section === "video"
  const live = section === "live"
  const [videoBusy, setVideoBusy] = useState(false)
  const mode = useRef(section)
  const [ready, setReady] = useState<Ready>()
  const [config, setConfig] = useState<Settings>()
  const [source, setSource] = useState<Source>()
  const [runs, setRuns] = useState<Result[]>([])
  const [active, setActive] = useState(0)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState("")
  const [selected, select] = useState<number | null>(null)
  const [settings, openSettings] = useState(false)
  const [drag, dragging] = useState(false)
  const input = useRef<HTMLInputElement>(null)
  const job = useRef<AbortController | null>(null)
  const result = runs[active]

  function reset() {
    job.current?.abort()
    setSource(undefined)
    setRuns([])
    setActive(0)
    select(null)
    setBusy(false)
    setError("")
  }
  useEffect(
    () => () => {
      if (source) URL.revokeObjectURL(source.image.src)
    },
    [source],
  )
  async function analyze(src: Source, next: Settings) {
    job.current?.abort()
    const task = (job.current = new AbortController())
    setBusy(true)
    setError("")
    setActive(-1)
    select(null)
    try {
      const response = await detect(src.file, next, task.signal)
      if (task.signal.aborted) return
      if (
        src.image.naturalWidth !== response.frame.width_px ||
        src.image.naturalHeight !== response.frame.height_px
      )
        throw new Error("This image orientation differs from the preview. Try another image.")
      setRuns((previous) => [response, ...previous].slice(0, 2))
      setActive(0)
    } catch (e) {
      if (!task.signal.aborted) setError(e instanceof Error ? e.message : "Please retry analysis.")
    } finally {
      if (!task.signal.aborted) setBusy(false)
    }
  }
  async function choose(file?: File, sampleConfig?: Settings) {
    reset()
    const task = (job.current = new AbortController())
    try {
      if (!file) {
        const response = await fetch("/site-demo.png", { signal: task.signal })
        if (!response.ok) throw new Error("Sample unavailable.")
        file = new File([await response.blob()], "sample.png", { type: "image/png" })
      }
      const image = await preview(file)
      if (task.signal.aborted) {
        URL.revokeObjectURL(image.src)
        return
      }
      const src = { file, image, sample: !!sampleConfig }
      setSource(src)
      if (sampleConfig) await analyze(src, sampleConfig)
    } catch (e) {
      if (!task.signal.aborted) setError(e instanceof Error ? e.message : "Image unavailable.")
    }
  }
  async function connect() {
    try {
      const info = await readiness()
      setReady(info)
      setConfig(info.defaults)
      if (!info.ready) {
        setError(info.models[0].reason ?? "No models available.")
        return
      }
      setError("")
      if (!job.current && mode.current === "image") await choose(undefined, info.defaults)
    } catch {
      setError("Could not connect to the local API. Check the service and retry.")
    }
  }
  useEffect(() => {
    void connect()
    document.title = sectionTitle(mode.current)
    return () => job.current?.abort()
  }, [])
  function apply(next: Settings) {
    setConfig(next)
    openSettings(false)
    if (!video && source && runs.length > 0) void analyze(source, next)
  }

  function sectionTitle(name: string) {
    return (
      (name === "live" ? "Live cameras" : name === "video" ? "Video analysis" : "Image analysis") +
      " · SafetyVision"
    )
  }
  function changeMode(next: string) {
    if (next === section || videoBusy || busy) return
    reset()
    mode.current = next
    setSection(next)
    history.replaceState(null, "", "#" + next)
    document.title = sectionTitle(next)
  }

  return (
    <div
      className="app"
      onDragOver={(e) => {
        e.preventDefault()
        if (section === "image") dragging(true)
      }}
      onDragLeave={(e) => {
        if (!e.relatedTarget) dragging(false)
      }}
      onDrop={(e) => {
        e.preventDefault()
        dragging(false)
        if (section !== "image") return
        if (e.dataTransfer.files.length === 1) void choose(e.dataTransfer.files[0])
        else setError("Drop a single JPEG or PNG file.")
      }}
    >
      <header>
        <div className="wrap row">
          <div className="brand">
            <img src="/mark.svg" alt="" />
            SafetyVision
          </div>
          <nav className="switch modes" aria-label="Analysis mode">
            <button
              aria-pressed={section === "image"}
              disabled={videoBusy}
              onClick={() => changeMode("image")}
            >
              <ImageIcon />
              Images
            </button>
            <button aria-pressed={video} disabled={busy} onClick={() => changeMode("video")}>
              <Video />
              Videos
            </button>
            <button aria-pressed={live} disabled={busy || videoBusy} onClick={() => changeMode("live")}>
              <Camera />
              Live
            </button>
          </nav>
          <div className="toplinks">
            <span className={"status " + (ready?.ready ? "online" : "")}>
              <i />
              {ready?.ready ? "System online" : ready ? "Unavailable" : "Connecting"}
            </span>
            <a href="/docs" target="_blank" rel="noreferrer">
              <BookOpen /> API docs <ArrowUpRight />
            </a>
          </div>
        </div>
      </header>
      <main className="wrap">
        {live ? (
          <LiveReview
            config={config}
            ready={ready}
            settings={() => openSettings(true)}
            error={error}
            reconnect={connect}
          />
        ) : video ? (
          <VideoReview
            config={config}
            online={!!ready?.ready}
            setBusy={setVideoBusy}
            settings={() => openSettings(true)}
            connectionError={error}
            reconnect={connect}
          />
        ) : (
          <>
            <div className="row title">
              <div>
                <h1>Image analysis</h1>
                <p>Detect people and review personal protective equipment.</p>
              </div>
              <div className="actions">
                <input
                  ref={input}
                  hidden
                  type="file"
                  accept="image/jpeg,image/png"
                  onChange={(e) => {
                    const file = e.target.files?.[0]
                    e.target.value = ""
                    if (file) void choose(file)
                  }}
                />
                <button
                  className="secondary"
                  disabled={!ready?.ready || busy}
                  onClick={() => openSettings(true)}
                >
                  <SlidersHorizontal />
                  Settings
                </button>
                <button
                  className={source && !result && !busy ? "secondary" : "primary"}
                  onClick={() => input.current?.click()}
                >
                  <Upload />
                  Upload image
                </button>
                {source && !result && !busy && config && ready?.ready && (
                  <button className="primary" onClick={() => void analyze(source, config)}>
                    <ScanLine />
                    Analyze image
                  </button>
                )}
              </div>
            </div>
            {error && (
              <div className="error" role="alert">
                {error}
                <button onClick={() => void connect()}>Reconnect</button>
              </div>
            )}
            <Metrics result={result} />
            <div className="workspace">
              {source ? (
                <Viewer
                  key={source.image.src + (result?.run_id ?? "")}
                  source={source}
                  result={result}
                  selected={selected}
                  select={select}
                  busy={busy}
                  clear={reset}
                />
              ) : (
                <section className="panel empty">
                  <button onClick={() => input.current?.click()}>
                    <ImagePlus />
                    <strong>Drop an image here or browse files</strong>
                    <span>JPEG or PNG · Up to 10 MiB and 20 megapixels</span>
                  </button>
                  {ready?.ready && (
                    <button className="flat" onClick={() => void choose(undefined, config)}>
                      Try the synthetic sample
                    </button>
                  )}
                </section>
              )}
              <ReviewPanel
                key={result?.run_id ?? "empty"}
                result={result}
                image={source?.image}
                selected={selected}
                select={select}
              />
            </div>
            {config && (
              <div className="runbar">
                <div>
                  <ScanLine />
                  {modelName((result?.config ?? config).model_id)}
                </div>
                <div>
                  <Cpu />
                  {(result?.config ?? config).device === "cuda" ? "CUDA" : "CPU"} · {runtimeName((result?.config ?? config).runtime)}
                </div>
                <div>
                  <Settings2 />
                  {pct((result?.config ?? config).confidence_min)} confidence
                </div>
                {result && (
                  <div>
                    <Clock3 />
                    {Math.round(result.frame.timings.total_ms)} ms total
                  </div>
                )}
                {(runs.length === 2 || (!busy && active === -1 && runs.length > 0)) && (
                  <div className="switch">
                    {runs.map((r, i) => (
                      <button
                        key={r.run_id}
                        disabled={busy}
                        aria-pressed={i === active}
                        onClick={() => {
                          setActive(i)
                          select(null)
                          setError("")
                          setConfig(r.config)
                        }}
                      >
                        {i ? "Previous" : "Latest"}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            )}
            {result && <List result={result} />}
          </>
        )}
      </main>
      {settings && ready && config && (
        <SettingsDialog ready={ready} initial={config} apply={apply} close={() => openSettings(false)} />
      )}
      {drag && <div className="drop">Drop one image to preview</div>}
    </div>
  )
}
createRoot(document.getElementById("root")!).render(<Dashboard />)
